// ============================================================================
// MEGAKERNEL CONTROLLER - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// The controller warp is the "brain" of the megakernel. It orchestrates
// instruction execution by:
//   1. Fetching instructions from global memory
//   2. Allocating shared memory pages for data
//   3. Initializing operation-specific semaphores
//   4. Signaling workers when instructions are ready
//   5. Collecting and storing timing data
//
// CONTROLLER ARCHITECTURE:
//
//   ┌─────────────────────────────────────────────────────────────┐
//   │ Controller Main Loop (controller.cuh)                       │
//   │  For each instruction:                                      │
//   │    1. Wait for previous instruction to finish (pipeline)    │
//   │    2. Load instruction → load_instructions()                │
//   │    3. Allocate pages → page allocator                       │
//   │    4. Initialize semaphores → semaphore constructor         │
//   │    5. Signal instruction_arrived                            │
//   │    6. (Workers execute in parallel)                         │
//   │    7. Store timings when instruction completes              │
//   └─────────────────────────────────────────────────────────────┘
//
// FILE STRUCTURE:
//   - controller.cuh: Main control loop integrating all components
//   - instruction_fetch.cuh: Load instructions from global memory
//   - page_allocator.cuh: Manage physical-to-logical page mappings
//   - semaphore_constructor.cuh: Initialize operation semaphores
//   - timings_store.cuh: Write profiling data to global memory
//
// ============================================================================

#pragma once

#include "kittens.cuh"
#include "../util.cuh"

namespace megakernel {
namespace controller {

// ============================================================================
// INSTRUCTION FETCHING (instruction_fetch.cuh)
// ============================================================================
// The controller loads instructions from a global memory array. Each
// instruction tells the megakernel what operation to execute and on what data.

// ----------------------------------------------------------------------------
// load_instructions: Fetch one instruction from global memory
// ----------------------------------------------------------------------------
// Loads instruction data from global memory into shared memory for the
// current pipeline stage.
//
// Template parameters:
//   config: Megakernel configuration
//   globals: Global memory layout (includes instruction array)
//
// Parameters:
//   instruction: Destination pointer in shared memory (instruction_state.instructions)
//   instruction_index: Which instruction to fetch (0, 1, 2, ...)
//   g: Global memory pointers and layouts
//
// Implementation:
//   - Each thread in the warp loads one element (parallelized across INSTRUCTION_WIDTH)
//   - Uses worker_id to support multi-worker scenarios (currently just blockIdx or SM ID)
//   - Instruction format: g.instructions[worker_id, instruction_index, 0:INSTRUCTION_WIDTH]

template <typename config, typename globals>
__device__ void inline load_instructions(int *instruction,
                                         int instruction_index,
                                         const globals &g) {
    auto laneid = ::kittens::laneid();

    // Calculate source pointer in global memory
    // coord<>{worker, row, col} creates a 3D coordinate for the global layout
    auto src_ptr = &g.instructions[kittens::coord<>{(int)(get_worker_id()),
                                                    instruction_index, 0}];

    // Safety check: ensure src_ptr is int* (matches instruction_t)
    static_assert(std::is_same<decltype(src_ptr), int *>::value,
                  "src_ptr is not an int*");

    // Ensure INSTRUCTION_WIDTH fits in a warp (32 threads)
    static_assert(config::INSTRUCTION_WIDTH <= 32);

    // Parallel load: each thread loads one instruction element
    if (laneid < config::INSTRUCTION_WIDTH) {
        instruction[laneid] = src_ptr[laneid];
    }

    // Note: No explicit synchronization needed here - warp execution is implicit SIMD
}

// ============================================================================
// PAGE ALLOCATION (page_allocator.cuh)
// ============================================================================
// The page allocator manages the mapping between logical pages (what operations
// see) and physical pages (actual shared memory locations).
//
// WHY PAGE ALLOCATION?
//   - Shared memory is limited (~230KB on H100)
//   - Divided into 13 fixed-size pages (16KB each)
//   - Operations request logical pages (e.g., "lid 0 = input, lid 1 = output")
//   - Page allocator reuses physical pages when data is no longer needed
//   - This maximizes memory utilization and enables larger models

// ----------------------------------------------------------------------------
// page_allocator_op_dispatcher: Routes to operation's release_lid method
// ----------------------------------------------------------------------------
// Each operation defines a controller::release_lid() method that determines
// which pages can be freed. This dispatcher calls the appropriate method.

template <typename config, typename globals>
struct page_allocator_op_dispatcher {
    template <typename op> struct dispatcher {
        __device__ static inline int
        run(const globals &g, typename config::instruction_t &instruction,
            int &query) {
            // Call operation's page release policy
            // Returns: logical ID to release, or -1 to keep allocated
            return op::controller::release_lid(g, instruction, query);
        }
    };
};

// ============================================================================
// SEMAPHORE INITIALIZATION (semaphore_constructor.cuh)
// ============================================================================
// Operations can request custom semaphores for complex synchronization patterns
// (e.g., partial reductions, multi-stage pipelines within an operation).

// ----------------------------------------------------------------------------
// semaphore_constructor_op_dispatcher: Routes to operation's init_semaphores
// ----------------------------------------------------------------------------

template <typename config, typename globals>
struct semaphore_constructor_op_dispatcher {
    template <typename op> struct dispatcher {
        __device__ static inline int
        run(const globals &g, ::megakernel::state<config> &kvms) {
            // Call operation's semaphore initialization
            auto out = op::controller::init_semaphores(g, kvms);

            // Memory fence: ensure semaphore writes are visible to other threads
            // - proxy.async: affects asynchronous operations
            // - shared::cta: scoped to this thread block
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            // Return number of semaphores initialized
            return out;
        }
    };
};

// ============================================================================
// TIMING STORAGE (timings_store.cuh)
// ============================================================================
// After each instruction completes, the controller writes timing data to
// global memory for performance analysis.

// ----------------------------------------------------------------------------
// store_timings: Write timing array to global memory
// ----------------------------------------------------------------------------
// Uses bulk async copy to efficiently transfer timing data.
//
// Parameters:
//   timings: Source pointer in shared memory (instruction_state.timings)
//   instruction_index: Which instruction these timings are for
//   g: Global memory layout (includes timings array)
//
// Implementation:
//   - Converts shared memory pointer to address
//   - Uses cp.async.bulk for efficient transfer (no CPU involvement)
//   - Timing format: g.timings[worker_id, instruction_index, 0:TIMING_WIDTH]

template <typename config, typename globals>
__device__ void inline store_timings(int *timings, int instruction_index,
                                     const globals &g) {
    constexpr int bytes = config::TIMING_WIDTH * sizeof(int);

    // Convert shared memory pointer to address
    uint32_t src_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(timings));

    // Calculate destination in global memory
    uint64_t dst_ptr = (uint64_t)(&g.timings[kittens::coord<>{
        (int)(get_worker_id()), instruction_index, 0}]);

    // Ensure all timing writes are visible before copy
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

    // Bulk async copy: shared → global
    // - bulk_group: grouped for efficiency
    // - async: doesn't block, must wait later
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
                 :
                 : "l"(dst_ptr), "r"(src_ptr), "n"(bytes)
                 : "memory");

    // Commit the copy operation
    kittens::tma::store_commit_group();
}

// ----------------------------------------------------------------------------
// store_timings_and_reset: Store timings and zero buffer for reuse
// ----------------------------------------------------------------------------
// After storing timing data, reset the buffer for the next iteration.
//
// Blackwell optimization:
//   - Uses st.bulk.weak to zero memory in one instruction
// Hopper fallback:
//   - Manually zeros memory using warp threads

template <typename config, typename globals>
__device__ void inline store_timings_and_reset(int *timings,
                                               int instruction_index,
                                               const globals &g) {
    if (kittens::laneid() == 0) {  // Only lane 0 issues the store
        // Store timing data to global memory
        store_timings<config, globals>(timings, instruction_index, g);

        // Wait for store to complete before reusing shared memory
        kittens::tma::store_async_read_wait();

#ifdef KITTENS_BLACKWELL
        // Blackwell: Zero memory efficiently using bulk store
        uint32_t src_ptr =
            static_cast<uint32_t>(__cvta_generic_to_shared(timings));
        // st.bulk.weak: Write zeros without reading first (weak ordering)
        asm volatile("st.bulk.weak [%0], %1, 0;\n" ::"r"(src_ptr),
                     "n"(config::TIMING_WIDTH *
                         sizeof(int))); // Reinitialize timing memory as zeros.
#endif
    }

#ifndef KITTENS_BLACKWELL
    // Hopper: Manually zero memory using all threads in warp
    __syncwarp();  // Ensure store completed
    for (int i = kittens::laneid(); i < config::TIMING_WIDTH; i += kittens::WARP_THREADS) {
        timings[i] = 0;
    }
#endif
}

// ============================================================================
// CONTROLLER MAIN LOOP (controller.cuh)
// ============================================================================
// The main loop integrates all controller components to prepare and manage
// instruction execution.

template <typename config, typename globals, typename... ops>
__device__ void main_loop(const globals &g, ::megakernel::state<config> &kvms) {
    auto laneid = ::kittens::laneid();
    int num_iters = g.instructions.rows();  // Total number of instructions

    // Track how many semaphores each pipeline stage uses
    int num_semaphores[config::INSTRUCTION_PIPELINE_STAGES];

    // Static assertions for sanity checks
    static_assert(config::DYNAMIC_SEMAPHORES <= 32);  // Must fit in warp
    static_assert(config::NUM_PAGES <= 32);          // Must fit in warp

    // ========================================================================
    // MAIN INSTRUCTION LOOP
    // ========================================================================
    for (kvms.instruction_index = 0, kvms.instruction_ring = 0;
         kvms.instruction_index < num_iters;
         kvms.instruction_index++,
        kvms.instruction_ring =
             ring_advance<config::INSTRUCTION_PIPELINE_STAGES>(
                 kvms.instruction_ring)) {

        // ====================================================================
        // STEP 0: WAIT FOR PIPELINE SLOT TO BE AVAILABLE
        // ====================================================================
        // If pipeline is full, wait for previous instruction in this slot
        // to complete before reusing it.
        if (kvms.instruction_index >= config::INSTRUCTION_PIPELINE_STAGES) {
            auto last_slot_instruction_index =
                kvms.instruction_index - config::INSTRUCTION_PIPELINE_STAGES;

            // Calculate phase bit for alternating semaphore states
            int phasebit = (last_slot_instruction_index /
                            config::INSTRUCTION_PIPELINE_STAGES) &
                           1;

            // Wait for previous instruction in this slot to finish
            kittens::wait(kvms.instruction_finished[kvms.instruction_ring], phasebit);

            // Invalidate semaphores from previous instruction
            // - Makes semaphores available for reinitialization
            // - Prevents accidental reuse of stale synchronization state
            if (laneid < num_semaphores[kvms.instruction_ring]) {
                invalidate_semaphore(
                    kvms.all_instructions[kvms.instruction_ring]
                        .semaphores[laneid]);
            }

            // Synchronize warp (probably not strictly needed, but safe)
            kittens::warp::sync();

            // Store timing data from completed instruction
            if (laneid == 0) {
                if constexpr (config::TIMING_RECORD_ENABLED) {
                    kvms.record(TEVENT_CONTROLLER_END);
                    store_timings_and_reset<config, globals>(
                        &kvms.all_instructions[kvms.instruction_ring]
                             .timings[0],
                        last_slot_instruction_index, g);
                }
            }
        }

        // Record controller start time for this instruction
        if (laneid == 0) {
            kvms.record(TEVENT_CONTROLLER_START);
        }

        // ====================================================================
        // STEP 1: LOAD INSTRUCTION
        // ====================================================================
        // Fetch instruction data from global memory into shared memory
        load_instructions<config, globals>(&kvms.instruction()[0],
                                           kvms.instruction_index, g);

        if (laneid == 0) {
            kvms.record(TEVENT_IFETCH_DONE);
        }

        // ====================================================================
        // STEP 2: ESTABLISH PHYSICAL PAGE ORDER
        // ====================================================================
        // Determine which physical pages should hold which logical pages
        // for this instruction.

        // Get the previous instruction's ring slot
        int last_instruction_ring =
            (kvms.instruction_ring + config::INSTRUCTION_PIPELINE_STAGES - 1) %
            config::INSTRUCTION_PIPELINE_STAGES;

        if (kvms.instruction_index == 0) {
            // First instruction: identity mapping (lid i → pid i)
            if (laneid < config::NUM_PAGES) {
                kvms.pid_order()[laneid] = laneid;
            }
        } else {
            // Subsequent instructions: ask previous operation which pages to release
            auto last_opcode =
                kvms.all_instructions[last_instruction_ring].instructions[0];

            if (laneid < config::NUM_PAGES) {
                // Call previous operation's release_lid method
                // - laneid is the query (which physical page to check)
                // - Returns logical ID to release, or identity mapping to keep
                int lid = dispatch_op<
                    page_allocator_op_dispatcher<config, globals>::dispatcher,
                    ops...>::template run<int, config, globals,
                                          config::instruction_t, int>(
                    last_opcode, g,
                    kvms.all_instructions[last_instruction_ring].instructions,
                    laneid);

                // Update pid_order: physical page laneid now holds logical page lid
                kvms.pid_order()[laneid] =
                    kvms.all_instructions[last_instruction_ring].pid_order[lid];
            }
        }

        if (laneid == 0) {
            kvms.record(TEVENT_PAGE_ALLOC_DONE);
        }

        // ====================================================================
        // STEP 3: CONSTRUCT SEMAPHORES
        // ====================================================================
        // Initialize operation-specific semaphores for synchronization
        int opcode = kvms.instruction()[0];

        if (opcode == 0) {
            // NoOp: no semaphores needed
            num_semaphores[kvms.instruction_ring] = 0;
        } else {
            // Call operation's init_semaphores method (only lane 0)
            if (laneid == 0) {
                num_semaphores[kvms.instruction_ring] = dispatch_op<
                    semaphore_constructor_op_dispatcher<config,
                                                        globals>::dispatcher,
                    ops...>::template run<int, config, globals,
                                          ::megakernel::state<config>>(opcode,
                                                                       g, kvms);
            }

            // Broadcast result to all lanes in warp
            auto shfl_val = __shfl_sync(
                0xffffffff, num_semaphores[kvms.instruction_ring], 0);
            num_semaphores[kvms.instruction_ring] = shfl_val;
        }

        if (laneid == 0) {
            kvms.record(TEVENT_SEMS_SETUP);

            // ================================================================
            // STEP 4: SIGNAL INSTRUCTION READY
            // ================================================================
            // Signal to all workers that instruction is ready to execute
            arrive(kvms.instruction_arrived[kvms.instruction_ring], 1);
        }

        // At this point, workers start executing asynchronously
        // Controller continues to prepare next instruction while they work
    }

    // ========================================================================
    // CLEANUP: HANDLE REMAINING INSTRUCTIONS IN PIPELINE
    // ========================================================================
    // After main loop, there may still be instructions in flight.
    // Wait for each to complete and store its timing data.
    for (int i = 0; i < config::INSTRUCTION_PIPELINE_STAGES; i++) {
        auto instruction_index =
            num_iters - config::INSTRUCTION_PIPELINE_STAGES + i;

        // Skip if this slot wasn't used
        if (instruction_index < 0) {
            continue;
        }

        auto instruction_ring =
            instruction_index % config::INSTRUCTION_PIPELINE_STAGES;

        // Calculate phase bit
        auto phasebit =
            (instruction_index / config::INSTRUCTION_PIPELINE_STAGES) & 1;

        // Wait for instruction to finish
        kittens::wait(kvms.instruction_finished[instruction_ring], phasebit);

        // Invalidate semaphores
        if (laneid < num_semaphores[instruction_ring]) {
            invalidate_semaphore(
                kvms.all_instructions[instruction_ring].semaphores[laneid]);
        }

        // Set state for timing recording
        kvms.instruction_index = instruction_index;
        kvms.instruction_ring = instruction_ring;

        // Record end time
        if (laneid == 0)
            kvms.record(TEVENT_CONTROLLER_END);

        // Store timing data (don't need to reset since kernel is ending)
        store_timings_and_reset<config, globals>(
            &kvms.all_instructions[instruction_ring].timings[0],
            instruction_index, g);
    }
}

// ============================================================================
// EXECUTION FLOW SUMMARY
// ============================================================================
//
// Controller Timeline for 2-stage pipeline:
//
//   Instruction 0:
//     - Load instruction 0 to slot 0
//     - Allocate pages, init semaphores
//     - Signal instruction_arrived[0]
//     - Workers start executing instruction 0
//
//   Instruction 1:
//     - Load instruction 1 to slot 1
//     - Allocate pages (reuse freed pages from instruction 0)
//     - Init semaphores
//     - Signal instruction_arrived[1]
//     - Workers start executing instruction 1 (parallel with instruction 0)
//
//   Instruction 2:
//     - Wait for instruction 0 to complete (need to reuse slot 0)
//     - Invalidate semaphores from instruction 0
//     - Store timing data from instruction 0
//     - Load instruction 2 to slot 0
//     - Allocate pages, init semaphores
//     - Signal instruction_arrived[0]
//     - Workers start executing instruction 2 (parallel with instruction 1)
//
//   ... and so on ...
//
// Key points:
//   - Controller always works ahead of slowest worker
//   - Page allocation enables memory reuse without fragmentation
//   - Semaphore lifecycle: init → use → invalidate → reinit
//   - Timing data stored only when pipeline slot is freed
//
// ============================================================================
// PAGE ALLOCATION EXAMPLE
// ============================================================================
//
// Suppose we have 4 physical pages and the following instruction sequence:
//
//   Instruction 0: Load tensor A
//     - Request: lid 0 = A
//     - Allocation: lid 0 → pid 0
//     - release_lid: keep lid 0 (return -1 for pid 0)
//
//   Instruction 1: Compute B = ReLU(A)
//     - Request: lid 0 = A (input), lid 1 = B (output)
//     - Allocation: lid 0 → pid 0, lid 1 → pid 1
//     - release_lid: keep lid 0, keep lid 1
//
//   Instruction 2: Compute C = B * 2
//     - Request: lid 0 = B (input), lid 1 = C (output)
//     - Previous instruction releases: A (lid 0 from instruction 1)
//     - Allocation: lid 0 → pid 1 (B), lid 1 → pid 0 (C, reusing A's page)
//     - release_lid: free previous lid 0 (A), keep lid 1 (B)
//
//   Instruction 3: Store C
//     - Request: lid 0 = C
//     - Allocation: lid 0 → pid 0
//     - release_lid: free all pages
//
// This allows unlimited logical pages using only 4 physical pages through
// intelligent reuse based on data dependencies.
//
// ============================================================================

} // namespace controller
} // namespace megakernel

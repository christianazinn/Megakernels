// ============================================================================
// MEGAKERNEL MAIN KERNEL - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file contains the entry point for the megakernel virtual machine.
// It orchestrates the initialization and execution of all worker warps in a
// producer-consumer parallelism pattern.
//
// ARCHITECTURE OVERVIEW:
//
//   Block Structure (640 threads = 20 warps):
//   ┌──────────────────────────────────────────────────────┐
//   │ Consumer Warps (0-15): Execute operations            │
//   │   - High register count (104/thread)                 │
//   │   - Perform actual computation (MMA, element-wise)   │
//   ├──────────────────────────────────────────────────────┤
//   │ Loader Warp (16): Load data HBM → Shared Memory      │
//   │   - Low register count (64/thread)                   │
//   │   - Issues TMA/async loads                           │
//   ├──────────────────────────────────────────────────────┤
//   │ Storer Warp (17): Store data Shared Memory → HBM     │
//   │   - Low register count (64/thread)                   │
//   │   - Issues TMA/async stores                          │
//   ├──────────────────────────────────────────────────────┤
//   │ Launcher Warp (18): Coordinate tensor core ops       │
//   │   - Low register count (64/thread)                   │
//   │   - Manages MMA operation launching                  │
//   ├──────────────────────────────────────────────────────┤
//   │ Controller Warp (19): Fetch & prepare instructions   │
//   │   - Low register count (64/thread)                   │
//   │   - Manages instruction pipeline                     │
//   └──────────────────────────────────────────────────────┘
//
// EXECUTION FLOW:
//   1. Initialize shared memory: instruction states, semaphores, pages
//   2. Initialize synchronization primitives (semaphores, barriers)
//   3. Split into worker types based on warp ID
//   4. Each worker executes its main_loop() function
//   5. Synchronize all workers before kernel exit
//
// KEY CONCEPTS:
// - Persistent workers: Each warp loops over all instructions
// - Asynchronous execution: Workers operate in parallel via semaphores
// - Pipeline stages: Multiple instructions in flight simultaneously
// ============================================================================

#pragma once

#include "kittens.cuh"       // ThunderKittens library
#include "config.cuh"        // Configuration (memory, warps, pipeline)
#include "util.cuh"          // State management, dispatch, utilities
#include "controller/controller.cuh"  // Controller warp implementation
#include "launcher.cuh"      // Launcher warp implementation
#include "storer.cuh"        // Storer warp implementation
#include "loader.cuh"        // Loader warp implementation
#include "consumer.cuh"      // Consumer warp implementation
#include "noop.cuh"          // No-op operation for testing

namespace megakernel {

// ============================================================================
// MEGAKERNEL INTERNAL IMPLEMENTATION
// ============================================================================
// This is the actual kernel implementation. It's wrapped by mk() for proper
// CUDA kernel attributes.
//
// Template parameters:
//   config: Configuration struct (default_config or custom)
//   globals: Struct containing global memory pointers (weights, activations, etc.)
//   ops...: Variadic list of operation types (e.g., Attention, MLP, etc.)
//
// The globals parameter is passed by const reference and contains:
//   - Input/output tensors in global memory
//   - Instruction array (tells the VM what operations to execute)
//   - Timing output array (for profiling)
//   - Model weights, KV cache, etc.

template <typename config, typename globals, typename... ops>
__device__ inline void mk_internal(const globals &g) {
    // Record kernel start time for timing measurements
    uint64_t start_time = (uint64_t)clock64();

#ifdef MK_DEBUG
    // Debug: Print kernel launch confirmation
    if (threadIdx.x == 0)
        printf("Thread %d: Kernel launched\n", threadIdx.x);
    group<config::NUM_WARPS>::sync(15);  // Sync all warps for clean debug output
#endif

    // ========================================================================
    // SHARED MEMORY ALLOCATION - Instruction Pipeline Infrastructure
    // ========================================================================
    // Each pipeline stage needs its own instruction state (aligned for performance)
    __shared__ alignas(128) instruction_state_t<config>
        instruction_state[config::INSTRUCTION_PIPELINE_STAGES];

    // ========================================================================
    // SHARED MEMORY ALLOCATION - Page Synchronization Semaphores
    // ========================================================================
    // page_finished: Signals when a page is done being used by an instruction
    //   - Dimensions: [NUM_PAGES][PIPELINE_STAGES_BITS]
    //   - Multiple bits allow for multi-stage synchronization patterns
    __shared__ kittens::semaphore
        page_finished[config::NUM_PAGES]
                     [config::INSTRUCTION_PIPELINE_STAGES_BITS],

        // Instruction lifecycle semaphores (one per pipeline stage)
        instruction_arrived[config::INSTRUCTION_PIPELINE_STAGES],   // Controller signals ready
        instruction_finished[config::INSTRUCTION_PIPELINE_STAGES],  // Workers signal done

#ifdef KITTENS_BLACKWELL
        // Blackwell-specific: tensor memory synchronization
        tensor_finished,
#endif

        // Signals that operation semaphores are initialized
        semaphores_ready;

    // ========================================================================
    // DYNAMIC SHARED MEMORY ALLOCATION - Page Array
    // ========================================================================
    // extern __shared__ allocates memory specified at kernel launch
    // This is used for the page array (bulk of shared memory)
    extern __shared__ int __shm[];

    // Align page array to 1024-byte boundary for optimal memory performance
    // - (1023 + addr) & ~1023 rounds up to next 1KB boundary
    void *aligned_shm_addr =
        (void *)((1023 + (uint64_t)&__shm[0]) & ~(uint64_t)1023);

    // Reinterpret aligned memory as array of pages
    typename state<config>::page_array_t &pages =
        *reinterpret_cast<typename state<config>::page_array_t *>(
            aligned_shm_addr);

#ifdef KITTENS_BLACKWELL
    // Blackwell-specific: tensor allocator for distributed tensor memory
    typename state<config>::tensor_allocator_t tensor_alloc{};
#endif

#ifdef MK_DEBUG
    if (threadIdx.x == 0)
        printf("Thread %d: Pre-MKS creation\n", threadIdx.x);
    group<config::NUM_WARPS>::sync(15);
#endif

    // ========================================================================
    // MEGAKERNEL STATE INITIALIZATION
    // ========================================================================
    // Create the main state object that all workers will reference
    // This aggregates all the shared memory structures into a single object
    state<config> mks{
        instruction_state,       // Instruction pipeline state array
        instruction_arrived,     // Controller → workers sync
        instruction_finished,    // Workers → controller sync
        0,                       // instruction_index = 0 (start at first instruction)
        0,                       // instruction_ring = 0 (start at first pipeline slot)
        {/* reg_pid_order initialized to zeros */},  // Register cache for page order
        pages,                   // Page array for data staging
        page_finished,           // Page lifecycle semaphores
#ifdef KITTENS_BLACKWELL
        tensor_finished,         // Tensor memory sync (Blackwell)
#endif
        semaphores_ready,        // Operation semaphore readiness
        start_time               // Kernel start clock for timing
#ifdef KITTENS_BLACKWELL
        ,
        tensor_alloc             // Tensor allocator (Blackwell)
#endif
    }; // megakernel state

#ifdef MK_DEBUG
    if (threadIdx.x == 0)
        printf("Thread %d: Created MKS\n", threadIdx.x);
    group<config::NUM_WARPS>::sync(15);
#endif

    // ========================================================================
    // TIMING MEMORY INITIALIZATION
    // ========================================================================
    // Zero out timing arrays for all pipeline stages
    // Each thread handles one element (parallelized across TIMING_WIDTH threads)
    if (threadIdx.x < config::TIMING_WIDTH) {
#pragma unroll
        for (int i = 0; i < config::INSTRUCTION_PIPELINE_STAGES; i++) {
            instruction_state[i].timings[threadIdx.x] = 0;
        }
    }

    // ========================================================================
    // SEMAPHORE INITIALIZATION - Instruction Lifecycle
    // ========================================================================
    // Initialize semaphores that coordinate instruction pipeline
    if (threadIdx.x < config::INSTRUCTION_PIPELINE_STAGES) {
        // instruction_arrived: Starts at 1 (controller hasn't prepared first instruction yet)
        init_semaphore(instruction_arrived[threadIdx.x], 1);

        // instruction_finished: Starts at NUM_WARPS-1 (all workers must finish)
        // -1 because controller doesn't need to finish (it just prepares)
        init_semaphore(instruction_finished[threadIdx.x],
                       config::NUM_WARPS - 1);
    }

    // ========================================================================
    // SEMAPHORE INITIALIZATION - Page Lifecycle
    // ========================================================================
    // Initialize page semaphores for all pages and all pipeline stages
    if (threadIdx.x < config::NUM_PAGES) {
        for (int i = 0; i < config::INSTRUCTION_PIPELINE_STAGES_BITS; i++) {
            // Each semaphore expects arrivals from all consumer warps
            // Count is scaled by (1 << i) for multi-bit synchronization
            auto count = config::NUM_CONSUMER_WARPS * (1 << i);
            init_semaphore(page_finished[threadIdx.x][i], count);

            // Immediately arrive to flip to state 0 (pages start as available)
            // This primes the semaphores so wait() on phase 0 won't block initially
            arrive(page_finished[threadIdx.x][i], count);
        }
    }

    // ========================================================================
    // SEMAPHORE INITIALIZATION - Miscellaneous
    // ========================================================================
    if (threadIdx.x == 0) {
#ifdef KITTENS_BLACKWELL
        // Blackwell: Initialize tensor memory semaphore
        init_semaphore(tensor_finished, config::NUM_CONSUMER_WARPS);
        arrive(tensor_finished,
               config::NUM_CONSUMER_WARPS); // Flip to state 0, to mark that it
                                            // starts as available.
#endif
        // Initialize semaphore indicating operation semaphores are ready
        init_semaphore(semaphores_ready, 1);
    }

    // ========================================================================
    // SYNCHRONIZATION - Make Semaphore Initialization Visible
    // ========================================================================
    // Ensure all semaphore writes are visible before workers start
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();  // Block-level barrier

    // Additional synchronization based on cluster configuration
    if (config::CLUSTER_BLOCKS == 1)
        kittens::everyone::sync(15); // all warps must arrive here, confirming semaphore
                            // initialization is visible to all threads.
    else
        kittens::everyone::tma::cluster::sync();  // Cluster-level sync for multi-block

#ifdef MK_DEBUG
    // Debug: Print state for verification
    if (blockIdx.x == 0 && threadIdx.x == 0)
        mks.print();
#endif

    // ========================================================================
    // WORKER DISPATCH - Branch to Appropriate Worker Code
    // ========================================================================
    // Each warp executes different code based on its warp ID
    // Warps 0-15: Consumers, Warps 16-19: Loader, Storer, Launcher, Controller

    if (kittens::warpid() < config::NUM_CONSUMER_WARPS) {
        // ====================================================================
        // CONSUMER WARPS (Warps 0-15)
        // ====================================================================
        // Increase register allocation for compute-heavy work
        kittens::warpgroup::increase_registers<config::CONSUMER_REGISTERS>();

        // Execute consumer main loop (compute operations)
        ::megakernel::consumer::main_loop<config, globals, ops...>(g, mks);
    } else {
        // ====================================================================
        // SPECIAL-PURPOSE WARPS (Warps 16-19)
        // ====================================================================
        // Decrease register allocation to leave more for consumers
        kittens::warpgroup::decrease_registers<config::NON_CONSUMER_REGISTERS>();

        // Dispatch based on warpgroup ID within the special-purpose warps
        switch (kittens::warpgroup::warpid()) {
        case 0:
            // Loader warp: Fetch data from global memory to shared memory
            ::megakernel::loader::main_loop<config, globals, ops...>(g, mks);
            break;
        case 1:
            // Storer warp: Write results from shared memory to global memory
            ::megakernel::storer::main_loop<config, globals, ops...>(g, mks);
            break;
        case 2:
            // Launcher warp: Coordinate MMA operations (tensor cores)
            ::megakernel::launcher::main_loop<config, globals, ops...>(g, mks);
            break;
        case 3:
            // Controller warp: Fetch instructions, allocate pages, initialize semaphores
            ::megakernel::controller::main_loop<config, globals, ops...>(g,
                                                                         mks);
            break;
        default:
            // Should never reach here - invalid warp ID
            asm volatile("trap;");  // Trigger error
        }
    }

#ifdef MK_DEBUG
    printf("Thread %d arriving at final barrier\n", threadIdx.x);
#endif

    // ========================================================================
    // FINAL SYNCHRONIZATION - Ensure All Workers Complete
    // ========================================================================
    // Wait for all workers to finish before kernel exit
    if (config::CLUSTER_BLOCKS > 1)
        kittens::everyone::tma::cluster::sync();  // Cluster-level sync
    else
        kittens::everyone::sync(15);  // Block-level sync

#ifdef MK_DEBUG
    // Debug: Report total execution time
    uint64_t end_time = (uint64_t)clock64();
    if (threadIdx.x == 0)
        printf("Overall VM execution time: %lu\n", end_time - start_time);
#endif
}

// ============================================================================
// MEGAKERNEL WRAPPER
// ============================================================================
// This wrapper automatically prepends a NoOp operation to the operation list.
// The NoOp (opcode 0) is used for:
//   - Testing that the VM infrastructure works
//   - Handling edge cases where opcode might be zero
//   - Providing a default "do nothing" instruction

template <typename config, typename globals, typename... ops>
struct megakernel_wrapper {
    __device__ inline static void run(const globals &g) {
        // Prepend NoOp<config> to the ops... pack
        mk_internal<config, globals, NoOp<config>, ops...>(g);
    }
};

// ============================================================================
// MEGAKERNEL ENTRY POINT
// ============================================================================
// This is the actual CUDA kernel that gets launched from the host.
//
// CUDA Attributes:
//   __launch_bounds__(NUM_THREADS, 1):
//     - Sets expected thread count (640) and min blocks per SM (1)
//     - Helps compiler optimize register allocation
//   __cluster_dims__(CLUSTER_BLOCKS):
//     - Sets thread block cluster dimensions (Hopper+ feature)
//     - Enables cross-block synchronization when > 1
//   __grid_constant__:
//     - Marks 'g' as grid-scoped constant (optimization hint)
//     - Tells compiler this data doesn't change across blocks
//
// Template parameters:
//   config: Configuration struct
//   globals: Global memory layout struct
//   ops...: List of operation types
//
// Parameter:
//   g: Global memory pointers and instruction array

template <typename config, typename globals, typename... ops>
__launch_bounds__(config::NUM_THREADS, 1)
    __cluster_dims__(config::CLUSTER_BLOCKS) __global__
    void mk(const __grid_constant__ globals g) {
    megakernel_wrapper<config, globals, ops...>::run(g);
}

} // namespace megakernel

// ============================================================================
// NOOP OPERATION - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file defines the NoOp (No Operation) operation, which serves as:
//   1. A template/reference for how to implement new operations
//   2. A testing operation to verify the megakernel infrastructure works
//   3. A default operation (opcode 0) that does nothing safely
//
// KEY CONCEPTS:
// - Every operation must implement all 5 components: controller (2 methods),
//   loader, launcher, consumer, storer
// - Even if a component does nothing, it must provide an empty implementation
// - The NoOp shows the minimal implementation for each component
//
// OPERATION STRUCTURE:
//   An operation is a template struct with:
//     - static constexpr int opcode: Unique identifier
//     - struct controller: Page allocation and semaphore initialization
//     - struct loader: Data loading logic
//     - struct launcher: Tensor core coordination
//     - struct consumer: Computation logic
//     - struct storer: Data storing logic
//
// ============================================================================

#pragma once

#include "util.cuh"

namespace megakernel {

// ============================================================================
// NOOP OPERATION DEFINITION
// ============================================================================
// The NoOp operation does minimal work - just manages resource lifecycle
// without performing actual computation or data movement.

template <typename config> struct NoOp {
    // ========================================================================
    // OPCODE DEFINITION
    // ========================================================================
    // Every operation must have a unique opcode
    // - Opcode 0 is reserved for NoOp by convention
    // - Instructions with opcode 0 are essentially "do nothing" placeholders
    // - Useful for padding instruction streams or testing infrastructure
    static constexpr int opcode = 0;

    // ========================================================================
    // CONTROLLER METHODS
    // ========================================================================
    // The controller warp calls these methods to prepare each instruction.
    // Unlike other worker types, controller methods are called directly
    // (not through MAKE_WORKER macro).

    struct controller {
        // ====================================================================
        // PAGE RELEASE POLICY
        // ====================================================================
        // Called by page allocator to determine which logical pages can be
        // freed after the previous instruction completes.
        //
        // Parameters:
        //   g: Global memory pointers (not used in NoOp)
        //   instruction: The instruction array (not used in NoOp)
        //   query: Physical page ID being queried
        //
        // Returns: Logical page ID to release
        //   - For NoOp: Just return the query (identity mapping)
        //   - For real ops: Return -1 if page should not be released, or
        //     the logical ID if it can be freed
        //
        // Example for a real operation:
        //   - If query=5 and page 5 holds input that's no longer needed,
        //     return the logical ID it was mapped to (e.g., 0)
        //   - If query=5 and page 5 holds output needed by next op,
        //     return -1 to keep it allocated
        template <typename globals>
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            // NoOp: all pages can be released immediately (identity mapping)
            return query;
        }

        // ====================================================================
        // SEMAPHORE INITIALIZATION
        // ====================================================================
        // Called by controller to set up operation-specific semaphores.
        //
        // Parameters:
        //   g: Global memory pointers (not used in NoOp)
        //   s: Megakernel state (provides access to s.semaphores())
        //
        // Returns: Number of semaphores initialized
        //   - For NoOp: 0 (no semaphores needed)
        //   - For real ops: Number of semaphores set up (0 to DYNAMIC_SEMAPHORES)
        //
        // Example for a real operation (e.g., attention with partial reductions):
        //   if (laneid() == 0) {
        //       for (int i = 0; i < NUM_REDUCTION_SEMAPHORES; i++)
        //           init_semaphore(s.semaphores()[i], expected_arrivals);
        //   }
        //   return NUM_REDUCTION_SEMAPHORES;
        template <typename globals>
        static __device__ int init_semaphores(const globals &g,
                                              state<config> &s) {
            // NoOp: no semaphores needed
            return 0;
        }
    };

    // ========================================================================
    // LOADER WORKER METHOD
    // ========================================================================
    // Called by loader warp's main_loop when it encounters this opcode.
    // Responsible for loading data from global memory to shared memory pages.

    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, state<config> &s) {
            // NoOp loader: No data to load, but still need to release pages
            // so the megakernel doesn't deadlock waiting for them.

            // Only first NUM_PAGES threads participate (one per page)
            if (kittens::laneid() < config::NUM_PAGES) {
                // Get physical page ID for this thread
                auto pid = s.pid(kittens::laneid());

                // Wait for page to be ready (in case previous op is still using it)
                s.wait_page_ready(pid);

                // Immediately release page for consumer warps to "use"
                // (even though there's no actual data)
                s.finish_page(pid, config::NUM_CONSUMER_WARPS);
            }

            // Real operation example:
            //   auto input_lid = s.instruction()[1];  // Get input logical ID
            //   auto input_pid = s.pid(input_lid);     // Map to physical page
            //   s.wait_page_ready(input_pid);
            //   // ... TMA load from g.input_tensor to s.pages[input_pid] ...
            //   s.finish_page(input_pid, NUM_CONSUMER_WARPS);
        }
    };

    // ========================================================================
    // LAUNCHER WORKER METHOD
    // ========================================================================
    // Called by launcher warp's main_loop when it encounters this opcode.
    // Responsible for preparing tensor cores (mainly Blackwell architecture).

    struct launcher {
        template <typename globals>
        static __device__ void run(const globals &g, state<config> &s) {
#ifdef KITTENS_BLACKWELL
            // On Blackwell: Manage tensor memory lifecycle
            // Even though NoOp doesn't use tensor cores, we still need to
            // release the tensor memory so the megakernel doesn't deadlock

            // Wait for tensor memory to be available
            s.wait_tensor_ready();

            // Immediately release it (no tensor ops needed for NoOp)
            if (kittens::laneid() == 0)
                arrive(s.tensor_finished, config::NUM_CONSUMER_WARPS);
#endif

            // Real operation example (with MMA):
            //   s.wait_tensor_ready();
            //   // ... allocate tensor memory using s.tensor_alloc ...
            //   // ... set up MMA descriptors ...
            //   if (laneid() == 0)
            //       arrive(s.tensor_finished, NUM_CONSUMER_WARPS);
        }
    };

    // ========================================================================
    // CONSUMER WORKER METHOD
    // ========================================================================
    // Called by each consumer warp's main_loop when it encounters this opcode.
    // Responsible for performing the actual computation.

    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, state<config> &s) {
            // NoOp consumer: No computation to perform
            // Just return immediately (pages already released by loader)

            // Real operation example (matrix multiply):
            //   int warp_id = warpid();  // 0-15
            //   auto a_lid = s.instruction()[1];
            //   auto b_lid = s.instruction()[2];
            //   auto c_lid = s.instruction()[3];
            //
            //   auto a_pid = s.pid(a_lid);
            //   auto b_pid = s.pid(b_lid);
            //   auto c_pid = s.pid(c_lid);
            //
            //   // Each warp computes a tile of the output
            //   auto &tile_a = *reinterpret_cast<tile_type*>(s.pages[a_pid].ptr(...));
            //   auto &tile_b = *reinterpret_cast<tile_type*>(s.pages[b_pid].ptr(...));
            //   auto &tile_c = *reinterpret_cast<tile_type*>(s.pages[c_pid].ptr(...));
            //
            //   warpgroup::mma_AB(tile_c, tile_a, tile_b);
            //   warpgroup::mma_async_wait();
            //
            //   // Signal inputs are done
            //   if (laneid() == 0) {
            //       s.finish_page(a_pid, 1);
            //       s.finish_page(b_pid, 1);
            //   }
        }
    };

    // ========================================================================
    // STORER WORKER METHOD
    // ========================================================================
    // Called by storer warp's main_loop when it encounters this opcode.
    // Responsible for writing results from shared memory to global memory.

    struct storer {
        template <typename globals>
        static __device__ void run(const globals &g, state<config> &s) {
            // NoOp storer: No data to store
            // Just return immediately

            // Real operation example:
            //   auto output_lid = s.instruction()[4];
            //   auto output_pid = s.pid(output_lid);
            //
            //   // Wait for consumers to finish (implicit via page semaphores)
            //   s.wait_page_ready(output_pid);
            //
            //   auto &output_page = s.pages[output_pid];
            //   // ... TMA store from output_page to g.output_tensor ...
            //   // ... tma::store_async_read_wait() ...
            //
            //   // Release output page
            //   if (laneid() == 0)
            //       s.finish_page(output_pid, NUM_CONSUMER_WARPS);
        }
    };
};

// ============================================================================
// IMPLEMENTING YOUR OWN OPERATION - GUIDELINES
// ============================================================================
//
// When implementing a new operation, use NoOp as a template:
//
// 1. CHOOSE A UNIQUE OPCODE:
//    - Pick an unused integer (1-255 typically)
//    - Document it in your project (e.g., llama.cuh has OPCODE_* constants)
//
// 2. DEFINE CONTROLLER METHODS:
//    - release_lid: Determine which pages can be freed
//      * Return -1 to keep a page allocated
//      * Return logical ID to free it
//    - init_semaphores: Set up any custom synchronization
//      * Return number of semaphores initialized (0 if none)
//
// 3. IMPLEMENT LOADER:
//    - Read instruction to get input addresses/dimensions
//    - Wait for pages to be available
//    - Issue TMA loads from global to shared memory
//    - Signal pages are loaded (finish_page)
//
// 4. IMPLEMENT LAUNCHER (if using tensor cores):
//    - Wait for tensor memory (Blackwell)
//    - Allocate tensor descriptors
//    - Signal tensor memory is ready
//
// 5. IMPLEMENT CONSUMER:
//    - Read instruction to get operation parameters
//    - Each warp handles a subset of the work (check warpid())
//    - Load tiles from shared memory to registers
//    - Perform computation (MMA, element-wise ops, reductions)
//    - Store results to output pages
//    - Signal input pages are done
//
// 6. IMPLEMENT STORER:
//    - Read instruction to get output addresses/dimensions
//    - Wait for consumers to finish (implicit via page sync)
//    - Issue TMA stores from shared to global memory
//    - Wait for stores to complete
//    - Release output pages if appropriate
//
// 7. INSTRUCTION FORMAT:
//    - instruction[0] = opcode (always)
//    - instruction[1...] = your custom parameters
//    - Example for MatMul:
//      instruction[0] = OPCODE_MATMUL
//      instruction[1] = A_lid (logical page for matrix A)
//      instruction[2] = B_lid (logical page for matrix B)
//      instruction[3] = C_lid (logical page for matrix C output)
//      instruction[4] = M (number of rows)
//      instruction[5] = N (number of columns)
//      instruction[6] = K (inner dimension)
//
// 8. REGISTER YOUR OPERATION:
//    - Add to the operation list when launching kernel:
//      megakernel::mk<config, globals, NoOp<config>, MyOp1<config>, MyOp2<config>>
//    - The dispatch mechanism will route opcodes automatically
//
// ============================================================================
// PAGE LIFECYCLE EXAMPLE
// ============================================================================
//
// Consider a simple operation that loads input, squares it, and stores output:
//
//   Instruction 0: Load data from HBM
//     Pages: [input=lid0 → pid0]
//
//   Instruction 1: Square operation
//     Pages: [input=lid0 → pid0, output=lid1 → pid1]
//     release_lid: Keep lid0 (return -1 if query=pid0), free others
//
//   Instruction 2: Store result
//     Pages: [output=lid1 → pid1]
//     release_lid: Free lid1 after this instruction
//
// The page allocator automatically reuses freed physical pages for new
// logical pages, maximizing shared memory utilization.
//
// ============================================================================

} // namespace megakernel

// ============================================================================
// STANDALONE OPERATION TESTER
// ============================================================================
// This file provides a minimal kernel wrapper for testing individual operations
// without the full megakernel infrastructure. This enables:
//   - Faster iteration during development
//   - Isolated debugging of single operations
//   - Easy validation against reference implementations
//
// USAGE:
//   1. Build: make standalone
//   2. Test: python3 test_individual.py
//
// The test harness wraps a single operation in a basic kernel that:
//   - Allocates minimal shared memory state
//   - Sets up a single instruction
//   - Dispatches to operation workers
//   - No multi-operation synchronization needed
// ============================================================================

#include "rwkv7.cuh"
#include "token_mixing.cu"
#include "pyutils/pyutils.cuh"

using namespace kittens;
using namespace megakernel;

// ============================================================================
// STANDALONE TEST KERNEL TEMPLATE
// ============================================================================
// Generic wrapper that executes a single operation in isolation
//
// This kernel:
//   1. Creates megakernel state in shared memory
//   2. Populates a single instruction with test parameters
//   3. Dispatches warps to appropriate worker roles
//   4. Executes the operation once
//
// SHARED MEMORY ALLOCATION:
//   The kernel requires dynamic shared memory for megakernel state
//   Size: DYNAMIC_SHARED_MEMORY (208KB for default config)

template<typename Operation, typename Globals>
__global__ void test_single_operation(const __grid_constant__ Globals g) {
    extern __shared__ int shared_mem[];

    // Create megakernel state structure in shared memory
    // This manages pages, semaphores, and instruction state
    megakernel::state<default_config> s(shared_mem);

    // ========================================================================
    // SET UP TEST INSTRUCTION
    // ========================================================================
    // Populate the instruction with test parameters
    // Format: [opcode, layer_idx, arg1, arg2, ...]

    auto& inst = s.instruction();
    inst[0] = Operation::opcode;  // Operation to test
    inst[1] = 0;                   // layer_idx = 0 (test first layer)
    inst[2] = 0;                   // timestep = 0 (first token)

    // Remaining instruction fields can be set here if needed
    for (int i = 3; i < default_config::INSTRUCTION_WIDTH; i++) {
        inst[i] = 0;
    }

    // ========================================================================
    // DISPATCH TO WORKERS
    // ========================================================================
    // Each warp gets assigned to its worker role
    // Warps 0-15: Consumers (computation)
    // Warp 16: Loader (memory staging)
    // Warp 17: Storer (write-back)
    // Warp 18: Launcher (tensor core coordination)
    // Warp 19: Controller (instruction management) - skipped in standalone

    if (warpid() < default_config::NUM_CONSUMER_WARPS) {
        // Consumer warps: perform the actual computation
        Operation::consumer::run(g, s);
    } else {
        // Specialized warps
        switch (warpgroup::warpid()) {
            case 0:  // Warp 16: Loader
                Operation::loader::run(g, s);
                break;

            case 1:  // Warp 17: Storer
                Operation::storer::run(g, s);
                break;

            case 2:  // Warp 18: Launcher
                Operation::launcher::run(g, s);
                break;

            case 3:  // Warp 19: Controller
                // Skip controller in standalone mode
                // (No instruction pipeline needed for single-shot execution)
                break;
        }
    }

    // Operation completes when all warps finish their workers
}

// ============================================================================
// PYTHON BINDINGS
// ============================================================================
// Expose standalone test kernels to Python via PyBind11
//
// Each operation gets its own test function that can be called from Python
// with only the globals it needs (not all megakernel globals)

// Type aliases for clarity
using token_mixing_op = rwkv_token_mixing<default_config, rwkv7_1b5_globals>;

PYBIND11_MODULE(test_standalone, m) {
    m.doc() = "RWKV-7 Standalone Operation Tester";

    // ========================================================================
    // TOKEN MIXING TEST
    // ========================================================================
    // Bind standalone test for token mixing operation
    //
    // Required globals (only list what token_mixing actually uses):
    //   - x: input activations
    //   - x_prev: previous timestep state
    //   - tmix_r, tmix_w, tmix_k, tmix_v, tmix_a, tmix_g: learned parameters
    //   - tmix_out: output buffer
    //   - Bar: synchronization barriers

    py::bind_kernel<test_single_operation<token_mixing_op, rwkv7_1b5_globals>>(
        m, "test_token_mixing",

        // List globals in order they're accessed
        &rwkv7_1b5_globals::x,              // Input activations
        &rwkv7_1b5_globals::x_prev,         // Previous timestep
        &rwkv7_1b5_globals::tmix_r,         // Token mixing parameters
        &rwkv7_1b5_globals::tmix_w,
        &rwkv7_1b5_globals::tmix_k,
        &rwkv7_1b5_globals::tmix_v,
        &rwkv7_1b5_globals::tmix_a,
        &rwkv7_1b5_globals::tmix_g,
        &rwkv7_1b5_globals::tmix_out,       // Output buffer
        &rwkv7_1b5_globals::Bar,            // Barriers
        &rwkv7_1b5_globals::pos_id          // Scalar parameters
    );

    // ========================================================================
    // ADD MORE OPERATION TESTS HERE
    // ========================================================================
    // As you implement more operations, add their standalone tests:
    //
    // using channel_mixing_op = rwkv_channel_mixing<default_config, rwkv7_1b5_globals>;
    // py::bind_kernel<test_single_operation<channel_mixing_op, rwkv7_1b5_globals>>(
    //     m, "test_channel_mixing",
    //     &rwkv7_1b5_globals::...,  // List required globals
    // );
}

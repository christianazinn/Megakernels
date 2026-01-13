// ============================================================================
// RWKV-7 MEGAKERNEL ENTRY POINT
// ============================================================================
// This file defines the full megakernel with all operations integrated.
//
// The megakernel is a persistent kernel that executes an instruction stream
// containing multiple operations per layer. For RWKV-7, each layer typically:
//   1. Token Mixing (time-mixing with learned interpolation)
//   2. Channel Mixing (MLP with gating)
//   3. LayerNorm (normalize activations)
//
// USAGE FROM PYTHON:
//   import mk_rwkv7
//
//   # Set up global memory buffers
//   # (See test_megakernel.py for complete example)
//
//   # Create instruction stream
//   instructions = create_instruction_stream(num_layers)
//
//   # Launch megakernel
//   mk_rwkv7.mk_rwkv7(
//       Bar, instructions, timings,
//       x, hidden_states, ...  # All globals
//   )
//
// The megakernel executes instructions sequentially with pipelined execution:
//   - Controller fetches next instruction while workers execute current
//   - Operations coordinate via barriers for cross-op dependencies
//   - Shared memory pages recycled across operations
// ============================================================================

#include "rwkv7.cuh"

// Include all operation implementations
#include "token_mixing.cu"
// #include "channel_mixing.cu"     // TODO: Implement
// #include "layer_norm.cu"         // TODO: Implement

#include "pyutils/pyutils.cuh"

using namespace kittens;
using namespace megakernel;

// ============================================================================
// OPERATION TYPE ALIASES
// ============================================================================
// Create type aliases for all operations using default config and globals

using token_mixing_op = rwkv_token_mixing<default_config, rwkv7_1b5_globals>;
// using channel_mixing_op = rwkv_channel_mixing<default_config, rwkv7_1b5_globals>;
// using layer_norm_op = rwkv_layer_norm<default_config, rwkv7_1b5_globals>;

// ============================================================================
// PYTHON MODULE DEFINITION
// ============================================================================
// Expose megakernel to Python via PyBind11
//
// IMPORTANT: The order of globals in py::bind_kernel MUST match the order
// they are accessed by operations. This ensures correct memory layout.

PYBIND11_MODULE(mk_rwkv7, m) {
    m.doc() = "RWKV-7 Megakernel - Fused multi-operation inference";

    // ========================================================================
    // BIND MEGAKERNEL
    // ========================================================================
    // Template parameters:
    //   - default_config: Megakernel configuration (warps, pages, etc.)
    //   - rwkv7_1b5_globals: Global memory layout for 1.5B model
    //   - token_mixing_op, ...: All operations to include
    //
    // List ALL globals that ANY operation accesses
    // Order matters! List in the order operations will access them.

    py::bind_kernel<
        mk<default_config, rwkv7_1b5_globals,
           token_mixing_op
           // Add more operations here as you implement them:
           // channel_mixing_op,
           // layer_norm_op
        >
    >(
        m, "mk_rwkv7",

        // ====================================================================
        // MEGAKERNEL INFRASTRUCTURE
        // ====================================================================
        &rwkv7_1b5_globals::Bar,              // Synchronization barriers
        &rwkv7_1b5_globals::instructions,     // Instruction stream
        &rwkv7_1b5_globals::timings,          // Performance profiling data

        // ====================================================================
        // ACTIVATION BUFFERS
        // ====================================================================
        &rwkv7_1b5_globals::x,                // Current input token
        &rwkv7_1b5_globals::hidden_states,    // Residual stream
        &rwkv7_1b5_globals::tmix_out,         // Token mixing output
        &rwkv7_1b5_globals::x_prev,           // Previous timestep state

        // ====================================================================
        // TOKEN MIXING PARAMETERS
        // ====================================================================
        &rwkv7_1b5_globals::tmix_r,           // Receptance
        &rwkv7_1b5_globals::tmix_w,           // Weight
        &rwkv7_1b5_globals::tmix_k,           // Key
        &rwkv7_1b5_globals::tmix_v,           // Value
        &rwkv7_1b5_globals::tmix_a,           // Gate
        &rwkv7_1b5_globals::tmix_g,           // Group norm

        // ====================================================================
        // CHANNEL MIXING PARAMETERS (commented until implemented)
        // ====================================================================
        // &rwkv7_1b5_globals::cmix_r,
        // &rwkv7_1b5_globals::cmix_k,
        // &rwkv7_1b5_globals::cmix_v,

        // ====================================================================
        // WEIGHT MATRICES (commented until implemented)
        // ====================================================================
        // &rwkv7_1b5_globals::tmix_proj_weights,
        // &rwkv7_1b5_globals::cmix_key_weights,
        // &rwkv7_1b5_globals::cmix_value_weights,
        // &rwkv7_1b5_globals::cmix_receptance_weights,
        // &rwkv7_1b5_globals::ln_weights,

        // ====================================================================
        // INTERMEDIATE BUFFERS (commented until implemented)
        // ====================================================================
        // &rwkv7_1b5_globals::cmix_intermediates,

        // ====================================================================
        // SCALAR PARAMETERS
        // ====================================================================
        &rwkv7_1b5_globals::pos_id,           // Current position
        &rwkv7_1b5_globals::ln_eps            // LayerNorm epsilon
    );
}

// ============================================================================
// IMPLEMENTATION NOTES
// ============================================================================
//
// ADDING NEW OPERATIONS:
// ----------------------
// To add a new operation:
//
// 1. Implement the operation in a new .cu file (e.g., channel_mixing.cu)
//    - Define parsed_instruction struct
//    - Implement controller, loader, launcher, consumer, storer
//
// 2. Include the operation file at the top:
//    #include "channel_mixing.cu"
//
// 3. Create type alias:
//    using channel_mixing_op = rwkv_channel_mixing<default_config, rwkv7_1b5_globals>;
//
// 4. Add to megakernel template parameters:
//    mk<default_config, rwkv7_1b5_globals,
//       token_mixing_op,
//       channel_mixing_op,  // <-- Add here
//       ...
//    >
//
// 5. Add required globals to py::bind_kernel parameter list
//
// 6. Update instruction generation in Python (test_megakernel.py)
//
// INSTRUCTION STREAM FORMAT:
// --------------------------
// Each instruction is 128 bytes (32 int32s):
//   inst[0] = opcode (OPCODE_TOKEN_MIXING, OPCODE_CHANNEL_MIXING, etc.)
//   inst[1] = layer_idx (0 to num_layers-1)
//   inst[2..31] = operation-specific parameters
//
// Instructions are terminated with opcode=0
//
// Example instruction stream for 2 layers:
//   [OPCODE_TOKEN_MIXING, 0, 0, ...]    # Layer 0 token mixing
//   [OPCODE_CHANNEL_MIXING, 0, 0, ...]  # Layer 0 channel mixing
//   [OPCODE_TOKEN_MIXING, 1, 0, ...]    # Layer 1 token mixing
//   [OPCODE_CHANNEL_MIXING, 1, 0, ...]  # Layer 1 channel mixing
//   [0, 0, 0, ...]                       # Terminator
//
// SYNCHRONIZATION:
// ----------------
// Operations coordinate via barriers (g.Bar):
//   - Producer increments barrier after completion (in storer::run)
//   - Consumer spins on barrier until expected count (in loader/consumer::run)
//
// Barrier layout: [num_layers, max_opcodes, max_chunks]
//   g.Bar[{layer_idx, prev_opcode - 1, chunk_idx}]
//
// PROFILING:
// ----------
// Enable timing records by:
//   1. Set TIMING_RECORD_ENABLED = true in config.cuh
//   2. Use s.record(event_id) in operation code
//   3. Access timing data after kernel completion via timings global
//
// DEBUGGING:
// ----------
// Enable debug output:
//   - Add -DMK_DEBUG to NVCCFLAGS in Makefile
//   - Use printf in device code (only from lane 0 to avoid spam):
//     if (warpid() == 0 && laneid() == 0) {
//         printf("Debug: layer=%d\n", layer_idx);
//     }
//
// ============================================================================

// ============================================================================
// LLAMA MEGAKERNEL PYBIND11 ENTRY POINT - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file creates the Python interface for the LLaMA 1B megakernel.
//
// PURPOSE:
//   Exposes the complete LLaMA forward pass megakernel to Python via PyBind11,
//   allowing Python code to launch the GPU kernel and manage model state.
//
// WHAT IS PYBIND11?
//   PyBind11 is a C++/Python binding library that automatically generates
//   Python wrappers for C++ code. It handles:
//     - Type conversions between Python and C++ (numpy arrays ↔ GPU tensors)
//     - Function argument marshalling
//     - Memory management
//     - Error handling
//
// HOW THIS WORKS:
//   1. Include all operation implementations (.cu files)
//   2. Create type aliases for each operation
//   3. Use PYBIND11_MODULE macro to generate Python module
//   4. Bind the megakernel with all operations and global memory pointers
//
// PYTHON USAGE:
//   import mk_llama
//
//   # Launch megakernel
//   mk_llama.mk_llama(
//       Bar,                    # Synchronization barriers
//       instructions,           # Instruction stream
//       timings,                # Performance counters
//       qkv_weights,            # Model weights
//       attn_norm_weights,
//       ...,
//       hidden_states,          # Activations
//       ...,
//       pos_id,                 # Scalar parameters
//       attn_scale,
//       rms_norm_eps,
//       skip_attn_reduction
//   )
//
// COMPILATION:
//   This file is compiled with nvcc and linked with PyBind11 to create a
//   Python extension module (.so on Linux, .pyd on Windows).
//
//   Typical compile command:
//     nvcc -shared -std=c++20 llama.cu -o mk_llama.so \
//          -I/path/to/pybind11/include \
//          -I/path/to/python/include \
//          --expt-relaxed-constexpr \
//          -arch=sm_90  # H100
//
// ============================================================================

#include "llama.cuh"

// ============================================================================
// OPERATION INCLUDES
// ============================================================================
// Include all 7 operations that comprise the LLaMA forward pass
//
// These files contain the actual CUDA implementations of each operation.
// Order doesn't matter for includes, but listed here in execution order:

#include "rms_matvec_rope_append.cu"  // Op 1: QKV projection + RoPE
#include "attention_partial.cu"       // Op 2: Distributed attention
#include "attention_reduction.cu"     // Op 3: Attention reduction
#include "matvec_adds.cu"            // Ops 4 & 6: Projections + residual
#include "upgate.cu"                 // Op 5: MLP up/gate + SiLU
#include "rms_lm_head.cu"            // Op 7: Final projection

// PyBind11 utilities for binding CUDA kernels
#include "pyutils/pyutils.cuh"

using namespace kittens;
using namespace megakernel;

// ============================================================================
// OPERATION TYPE ALIASES
// ============================================================================
// Create type aliases for each operation instantiated with:
//   - default_config: 20 warps, 228KB shared memory, 2-stage pipeline
//   - llama_1b_globals: LLaMA 1B model configuration and global memory layout
//
// These aliases are used in the megakernel template instantiation below.

using rms_qkv_rope_append_op =
    rms_qkv_rope_append<default_config, llama_1b_globals>;

using attention_partial_op =
    attention_partial<default_config, llama_1b_globals>;

using attention_reduction_op =
    attention_reduction<default_config, llama_1b_globals>;

// Note: o_proj and downproj are instantiated from the same template
// (MatVecAddOp) but with different parameters
using o_proj_op = o_proj<default_config, llama_1b_globals>;

using rms_upgate_silu_op = rms_upgate_silu<default_config, llama_1b_globals>;

using downproj_op = downproj<default_config, llama_1b_globals>;

using rms_lm_head_op = rms_lm_head<default_config, llama_1b_globals>;

// ============================================================================
// PYBIND11 MODULE DEFINITION
// ============================================================================
// PYBIND11_MODULE(module_name, variable_name) creates a Python module
//
// Parameters:
//   - mk_llama: Name of the Python module (import mk_llama)
//   - m: Variable representing the module object

PYBIND11_MODULE(mk_llama, m) {
    m.doc() = "";  // Module documentation (empty for now)

    // ========================================================================
    // BIND MEGAKERNEL
    // ========================================================================
    // kittens::py::bind_kernel<KernelType>(...) generates Python bindings
    //
    // Template parameter:
    //   mk<config, globals, ops...>: The megakernel instantiation
    //
    // Arguments (all are pointers-to-members of llama_1b_globals):
    //   1. Module object (m)
    //   2. Python function name ("mk_llama")
    //   3-N. Pointers to all global memory tensors and scalars
    //
    // Order matters! Python arguments must match this order.

    kittens::py::bind_kernel<
        mk<default_config, llama_1b_globals,
            // ================================================================
            // OPERATION LIST
            // ================================================================
            // Order matters! Operations are indexed by opcode in this order:
            //   0: attention_partial_op       (OPCODE_PartialAttention = 2)
            //   1: attention_reduction_op     (OPCODE_AttentionReduction = 3)
            //   2: rms_qkv_rope_append_op     (OPCODE_RMS_QKV_MatVecRopeAppend = 1)
            //   3: downproj_op                (OPCODE_DownProjResidual = 6)
            //   4: o_proj_op                  (OPCODE_O_ProjResidual = 4)
            //   5: rms_upgate_silu_op         (OPCODE_RMS_DoubleMatVecSiLU = 5)
            //   6: rms_lm_head_op             (OPCODE_RMS_LM_Head = 7)
            //
            // Note: Order here is for template instantiation, not execution order!
            // Execution order is determined by instruction stream at runtime.

            attention_partial_op,
            attention_reduction_op,
            rms_qkv_rope_append_op,
            downproj_op,
            o_proj_op,
            rms_upgate_silu_op,
            rms_lm_head_op>>(

        m, "mk_llama",  // Python function name

        // ====================================================================
        // INFRASTRUCTURE TENSORS
        // ====================================================================
        // These tensors manage kernel execution state

        &llama_1b_globals::Bar,           // Synchronization barriers [layers, ops, blocks]
        &llama_1b_globals::instructions,  // Instruction stream
        &llama_1b_globals::timings,       // Performance timing data

        // ====================================================================
        // MODEL WEIGHT TENSORS
        // ====================================================================
        // All transformer weights (frozen during inference)

        // Attention weights
        &llama_1b_globals::qkv_weights,        // QKV projection: [layers, 3072, 2048]
        &llama_1b_globals::attn_norm_weights,  // Attention RMSNorm: [layers, 2048]
        &llama_1b_globals::o_weights,          // Output projection: [layers, 2048, 2048]

        // MLP weights
        &llama_1b_globals::mlp_norm_weights,   // MLP RMSNorm: [layers, 2048]
        &llama_1b_globals::up_weights,         // Up projection: [layers, 8192, 2048]
        &llama_1b_globals::gate_weights,       // Gate projection: [layers, 8192, 2048]
        &llama_1b_globals::down_weights,       // Down projection: [layers, 2048, 8192]

        // Final layer weights
        &llama_1b_globals::lm_head_norm_weights,  // Final RMSNorm: [2048]
        &llama_1b_globals::lm_head_weights,       // Vocabulary projection: [128256, 2048]

        // KV cache (written during forward pass)
        &llama_1b_globals::k_cache,  // Key cache: [layers, max_seq, 8 heads, 64]
        &llama_1b_globals::v_cache,  // Value cache: [layers, max_seq, 8 heads, 64]

        // ====================================================================
        // POSITIONAL ENCODING
        // ====================================================================
        // RoPE (Rotary Position Embedding) lookup tables

        &llama_1b_globals::rope_cos,  // Cosine table: [batch, head, max_seq, 64]
        &llama_1b_globals::rope_sin,  // Sine table: [batch, head, max_seq, 64]

        // ====================================================================
        // ACTIVATION TENSORS
        // ====================================================================
        // Intermediate values computed during forward pass

        &llama_1b_globals::hidden_states,  // Layer outputs: [2048]
        &llama_1b_globals::q_post_rope,    // Query after RoPE: [32 heads, 64]

        // Attention outputs
        &llama_1b_globals::attn_out,               // Final attention: [32 heads, 64]
        &llama_1b_globals::attn_lse_intermediates, // LSE for reduction: [32 heads, partials]
        &llama_1b_globals::attn_out_intermediates, // Partial attention: [32 heads, partials, 64]

        // MLP outputs
        &llama_1b_globals::silu_out,  // SiLU output: [8192]

        // Final outputs
        &llama_1b_globals::logits,  // Vocabulary logits: [128256]

        // ====================================================================
        // SCALAR PARAMETERS
        // ====================================================================
        // Configuration values passed from Python

        &llama_1b_globals::pos_id,             // Current position in sequence (int)
        &llama_1b_globals::attn_scale,         // 1/sqrt(head_dim) for attention scaling (float)
        &llama_1b_globals::rms_norm_eps,       // RMSNorm epsilon for stability (float, typically 1e-6)
        &llama_1b_globals::skip_attn_reduction // Whether to skip reduction (bool, for short sequences)
    );
}

// ============================================================================
// PYTHON INTERFACE DETAILS
// ============================================================================
//
// The generated Python function signature:
//
//   def mk_llama(
//       Bar: torch.Tensor,               # int32, shape [layers, ops, blocks]
//       instructions: torch.Tensor,      # int32, shape [max_instructions, instruction_len]
//       timings: torch.Tensor,           # int64, shape [timing_events]
//       qkv_weights: torch.Tensor,       # bf16, shape [layers, 3072, 2048]
//       attn_norm_weights: torch.Tensor, # bf16, shape [layers, 2048]
//       o_weights: torch.Tensor,         # bf16, shape [layers, 2048, 2048]
//       mlp_norm_weights: torch.Tensor,  # bf16, shape [layers, 2048]
//       up_weights: torch.Tensor,        # bf16, shape [layers, 8192, 2048]
//       gate_weights: torch.Tensor,      # bf16, shape [layers, 8192, 2048]
//       down_weights: torch.Tensor,      # bf16, shape [layers, 2048, 8192]
//       lm_head_norm_weights: torch.Tensor,  # bf16, shape [2048]
//       lm_head_weights: torch.Tensor,   # bf16, shape [128256, 2048]
//       k_cache: torch.Tensor,           # bf16, shape [layers, max_seq, 8, 64]
//       v_cache: torch.Tensor,           # bf16, shape [layers, max_seq, 8, 64]
//       rope_cos: torch.Tensor,          # float32, shape [batch, head, max_seq, 64]
//       rope_sin: torch.Tensor,          # float32, shape [batch, head, max_seq, 64]
//       hidden_states: torch.Tensor,     # bf16, shape [2048]
//       q_post_rope: torch.Tensor,       # bf16, shape [32, 64]
//       attn_out: torch.Tensor,          # bf16, shape [32, 64]
//       attn_lse_intermediates: torch.Tensor,  # float32, shape [32, partials]
//       attn_out_intermediates: torch.Tensor,  # float32, shape [32, partials, 64]
//       silu_out: torch.Tensor,          # bf16, shape [8192]
//       logits: torch.Tensor,            # bf16, shape [128256]
//       pos_id: int,                     # Current sequence position
//       attn_scale: float,               # 1/sqrt(64) ≈ 0.125
//       rms_norm_eps: float,             # Typically 1e-6
//       skip_attn_reduction: bool        # True for short sequences
//   ) -> None
//
// ============================================================================
// TYPICAL PYTHON USAGE
// ============================================================================
//
// import torch
// import mk_llama
//
// # Initialize model weights and caches (one-time setup)
// weights = load_llama_weights("llama-1b.pt")
// k_cache = torch.zeros(16, 2048, 8, 64, dtype=torch.bfloat16, device='cuda')
// v_cache = torch.zeros(16, 2048, 8, 64, dtype=torch.bfloat16, device='cuda')
// rope_cos, rope_sin = precompute_rope_tables(max_seq_len=2048)
//
// # Initialize infrastructure
// Bar = torch.zeros(16, 7, 512, dtype=torch.int32, device='cuda')
// instructions = generate_instructions(seq_len=1, num_layers=16)
// timings = torch.zeros(1024, dtype=torch.int64, device='cuda')
//
// # Allocate activation buffers
// hidden_states = torch.zeros(2048, dtype=torch.bfloat16, device='cuda')
// q_post_rope = torch.zeros(32, 64, dtype=torch.bfloat16, device='cuda')
// attn_out = torch.zeros(32, 64, dtype=torch.bfloat16, device='cuda')
// # ... (other activation tensors)
//
// # Autoregressive generation loop
// prompt_tokens = tokenize("Hello, world!")
// hidden_states[:] = embed(prompt_tokens[0])  # Initialize with first token
//
// for pos in range(len(prompt_tokens), max_new_tokens):
//     # Reset barriers for this generation step
//     Bar.zero_()
//
//     # Launch megakernel
//     mk_llama.mk_llama(
//         Bar, instructions, timings,
//         weights.qkv, weights.attn_norm, weights.o,
//         weights.mlp_norm, weights.up, weights.gate, weights.down,
//         weights.lm_head_norm, weights.lm_head,
//         k_cache, v_cache,
//         rope_cos, rope_sin,
//         hidden_states, q_post_rope, attn_out,
//         attn_lse_intermediates, attn_out_intermediates,
//         silu_out, logits,
//         pos,                          # Current position
//         1.0 / math.sqrt(64),          # Attention scale
//         1e-6,                         # RMSNorm epsilon
//         pos < 1024                    # Skip reduction for short sequences
//     )
//
//     # Sample next token from logits
//     next_token = sample(logits, temperature=0.7, top_p=0.9)
//
//     # Update hidden_states for next iteration
//     hidden_states[:] = embed(next_token)
//
//     # Decode and print
//     print(detokenize(next_token), end='', flush=True)
//
//     if next_token == EOS_TOKEN:
//         break
//
// ============================================================================
// INSTRUCTION STREAM GENERATION
// ============================================================================
//
// The instruction stream controls megakernel execution order.
//
// Example instruction stream for single token generation:
//
//   Layer 0:
//     [OPCODE_RMS_QKV_MatVecRopeAppend, 0, 0, 192]  # QKV + RoPE
//     [OPCODE_PartialAttention, 0, 0, 1, 0]        # Attention (1 partial)
//     [OPCODE_O_ProjResidual, 0, ...]              # O projection
//     [OPCODE_RMS_DoubleMatVecSiLU, 0, ...]        # MLP up/gate
//     [OPCODE_DownProjResidual, 0, ...]            # MLP down
//
//   Layer 1:
//     [Same pattern]
//
//   ...
//
//   Layer 15:
//     [Same pattern]
//
//   Final:
//     [OPCODE_RMS_LM_Head, 0, 512]                 # LM head projection
//
// The Python layer generates this instruction stream based on:
//   - Sequence length (affects number of attention partials)
//   - Model configuration (num_layers, hidden_dim, etc.)
//   - Optimization flags (skip_attn_reduction, etc.)
//
// ============================================================================
// PERFORMANCE MONITORING
// ============================================================================
//
// The 'timings' tensor captures performance events:
//
//   timings[event_id] = GPU cycle counter at that event
//
// Events include:
//   - TEVENT_CONTROLLER_START: Controller begins
//   - TEVENT_AT_GMEM_WAIT: Waiting for global memory
//   - TEVENT_DONE_GMEM_WAIT: Global memory ready
//   - TEVENT_CONSUMER_START: Consumer begins computation
//   - TEVENT_OUTPUT_READY: Output computed
//   - TEVENT_AT_GMEM_STORE: Starting global memory write
//   - TEVENT_DONE_GMEM_STORE: Finished global memory write
//
// Python analysis:
//   import numpy as np
//
//   # Convert cycles to microseconds (H100 @ 1.9 GHz)
//   cycles_per_us = 1900
//   times_us = timings.cpu().numpy() / cycles_per_us
//
//   # Analyze bottlenecks
//   wait_time = times_us[TEVENT_DONE_GMEM_WAIT] - times_us[TEVENT_AT_GMEM_WAIT]
//   compute_time = times_us[TEVENT_OUTPUT_READY] - times_us[TEVENT_CONSUMER_START]
//   store_time = times_us[TEVENT_DONE_GMEM_STORE] - times_us[TEVENT_AT_GMEM_STORE]
//
//   print(f"Wait: {wait_time:.1f} μs")
//   print(f"Compute: {compute_time:.1f} μs")
//   print(f"Store: {store_time:.1f} μs")
//
// ============================================================================
// ERROR HANDLING
// ============================================================================
//
// PyBind11 automatically converts CUDA errors to Python exceptions:
//
//   try:
//       mk_llama.mk_llama(...)
//   except RuntimeError as e:
//       print(f"CUDA error: {e}")
//       # Common errors:
//       # - Out of memory
//       # - Invalid tensor shapes
//       # - Null pointers
//       # - Launch failures
//
// ============================================================================
// COMPILATION AND LINKING
// ============================================================================
//
// This file is typically compiled as part of a setup.py build:
//
//   # setup.py
//   from setuptools import setup
//   from torch.utils.cpp_extension import BuildExtension, CUDAExtension
//
//   setup(
//       name='mk_llama',
//       ext_modules=[
//           CUDAExtension(
//               name='mk_llama',
//               sources=['llama.cu'],
//               include_dirs=[
//                   'include',
//                   'ThunderKittens/include',
//               ],
//               extra_compile_args={
//                   'cxx': ['-std=c++20'],
//                   'nvcc': [
//                       '-std=c++20',
//                       '--expt-relaxed-constexpr',
//                       '-arch=sm_90',  # H100
//                       '-O3',
//                       '--use_fast_math',
//                   ]
//               }
//           )
//       ],
//       cmdclass={'build_ext': BuildExtension}
//   )
//
//   # Build:
//   python setup.py build_ext --inplace
//
// ============================================================================
// ARCHITECTURE-SPECIFIC COMPILATION
// ============================================================================
//
// H100 (Hopper, sm_90):
//   -arch=sm_90 -DKITTENS_HOPPER
//
// B200 (Blackwell, sm_100):
//   -arch=sm_100 -DKITTENS_BLACKWELL
//
// A100 (Ampere, sm_80):
//   -arch=sm_80
//   Note: Some features may not be available (TMA, etc.)
//
// ============================================================================
// DEBUGGING TIPS
// ============================================================================
//
// 1. Enable CUDA error checking:
//    export CUDA_LAUNCH_BLOCKING=1
//
// 2. Use cuda-gdb:
//    cuda-gdb python
//    (gdb) run script.py
//
// 3. Add debug prints in CUDA code:
//    if (threadIdx.x == 0 && blockIdx.x == 0) {
//        printf("Debug: value = %f\n", value);
//    }
//
// 4. Check tensor shapes before launch:
//    assert qkv_weights.shape == (16, 3072, 2048)
//    assert qkv_weights.dtype == torch.bfloat16
//    assert qkv_weights.is_cuda
//
// 5. Profile with Nsight Systems:
//    nsys profile -o profile python script.py
//    nsys-ui profile.qdrep
//
// ============================================================================

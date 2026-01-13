// ============================================================================
// LLAMA 1B MEGAKERNEL - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This header file defines the complete infrastructure for running LLaMA 1B
// model inference using the megakernel framework. It includes:
//   - Operation opcodes (7 operations covering full transformer forward pass)
//   - Model configuration constants (dimensions, layer counts, etc.)
//   - Global memory layout (weights, activations, caches)
//   - Timing event definitions for profiling
//
// LLAMA 1B ARCHITECTURE:
//   - 16 layers
//   - 2048 hidden dimension
//   - 32 attention heads (8 KV heads with GQA)
//   - 8192 intermediate dimension (MLP)
//   - 128256 vocabulary size
//
// MEGAKERNEL DESIGN:
//   Instead of launching hundreds of small kernels (standard PyTorch approach),
//   we compile the entire forward pass into 7 fused operations that execute
//   sequentially within a single persistent kernel. This eliminates kernel
//   launch overhead and enables fine-grained scheduling.
//
// OPERATION BREAKDOWN:
//   1. RMS_QKV_MatVecRopeAppend: Normalize + compute QKV + apply RoPE + append to cache
//   2. PartialAttention: Compute attention scores (Q*K^T) on subsets of sequence
//   3. AttentionReduction: Reduce partial attention results to final output
//   4. O_ProjResidual: Output projection + residual connection
//   5. RMS_DoubleMatVecSiLU: MLP up/gate projection + SiLU activation
//   6. DownProjResidual: MLP down projection + residual connection
//   7. RMS_LM_Head: Final normalization + vocabulary projection
//
// ============================================================================

#pragma once

#include "kittens.cuh"      // ThunderKittens library
#include "megakernel.cuh"   // Megakernel framework
#include <iostream>

// ============================================================================
// OPERATION OPCODES
// ============================================================================
// Each operation is assigned a unique opcode. Instructions encode these
// opcodes to tell the megakernel which operation to execute.
//
// Design pattern: Operations correspond to major computational blocks in
// the transformer architecture, not individual primitives. This enables
// maximal fusion and minimal data movement.

#define OPCODE_RMS_QKV_MatVecRopeAppend 1  // Attention input processing
#define OPCODE_PartialAttention 2          // Attention score computation
#define OPCODE_AttentionReduction 3        // Attention output reduction
#define OPCODE_O_ProjResidual 4            // Attention output projection
#define OPCODE_RMS_DoubleMatVecSiLU 5      // MLP up/gate projection
#define OPCODE_DownProjResidual 6          // MLP down projection
#define OPCODE_RMS_LM_Head 7               // Final output projection

// ============================================================================
// MODEL CONFIGURATION - LLAMA 1B
// ============================================================================
// These constants define the model architecture. To support other LLaMA
// variants (e.g., 3B, 8B), change these values and recompile.

// Model depth
#define LLAMA_1B_NUM_LAYERS 16  // Number of transformer layers

// Dimensions
#define LLAMA_1B_HIDDEN_DIM 2048  // Model dimension (d_model)
#define LLAMA_1B_INTERMEDIATE_DIM 8192  // MLP intermediate dimension (4 * hidden_dim)
#define LLAMA_1B_HEAD_DIM 64  // Dimension per attention head (hidden_dim / num_heads)

// Attention configuration
#define LLAMA_1B_NUM_ATTENTION_HEADS 32  // Number of query heads
#define LLAMA_1B_NUM_KV_HEADS 8  // Number of key/value heads (GQA - Grouped Query Attention)
// GQA: Each KV head is shared by 4 query heads (32/8 = 4)
// This reduces KV cache memory by 4x compared to MHA (Multi-Head Attention)

// Block sizes for computation
#define LLAMA_1B_KV_BLOCK_SIZE 16  // Tiles for KV cache (16 tokens per block)
#define LLAMA_1B_MATVEC_BLOCK_SIZE 16  // Tiles for matrix-vector products
#define LLAMA_1B_LM_HEAD_BLOCK_SIZE 32  // Tiles for final vocabulary projection

// Vocabulary
#define LLAMA_1B_VOCAB_SIZE 128256  // Number of tokens in vocabulary

// GPU-specific constants
#define H100_SM_COUNT 132   // H100 has 132 SMs (Streaming Multiprocessors)
#define B200_SM_COUNT 148   // B200 has 148 SMs

// ============================================================================
// TIMING EVENT DEFINITIONS
// ============================================================================
// These constants define indices into the timing array for profiling.
// They extend the base timing events defined in util.cuh.
//
// Usage: mks.record(EVENT_ID) stores current clock cycle at timing()[EVENT_ID]

// Timing slots start after the framework's reserved slots
constexpr int ATOMIC_ADD_START = megakernel::FREE_SLOTS_START;  // ~55
constexpr int ATOMIC_ADD_END = ATOMIC_ADD_START + 1;

// Epilogue timing (post-computation work like reductions)
constexpr int EPILOGUE_START = ATOMIC_ADD_END + 1;

// Activation and weight loading timing
constexpr int ACT_WAIT_DONE = EPILOGUE_START + 2;      // Activation load complete
constexpr int WEIGHT_WAIT_START = ACT_WAIT_DONE + 3;   // Weight load start
constexpr int WEIGHT_WAIT_DONE = WEIGHT_WAIT_START + 4;  // Weight load complete

// RMS normalization timing
constexpr int RMS_START = WEIGHT_WAIT_DONE + 4;
constexpr int RMS_SCALE_WAIT_START = RMS_START + 1;    // Waiting for RMS scale
constexpr int RMS_SCALE_WAIT_DONE = RMS_SCALE_WAIT_START + 1;
constexpr int RMS_DONE = RMS_SCALE_WAIT_DONE + 1;

// Temporary slots for operation-specific events
constexpr int TEMP1 = RMS_DONE + 1;
constexpr int TEMP2 = TEMP1 + 1;
constexpr int TEMP3 = TEMP2 + 1;
constexpr int TEMP4 = TEMP3 + 1;
constexpr int TEMP5 = TEMP4 + 1;
constexpr int TEMP6 = TEMP5 + 1;

// Use default megakernel configuration
using config = megakernel::default_config;

// ============================================================================
// GLOBALS STRUCTURE - MODEL STATE AND CONFIGURATION
// ============================================================================
// This template struct encapsulates all global memory pointers and runtime
// configuration for the LLaMA model. It's instantiated with model-specific
// parameters and passed to the megakernel.
//
// Template parameters match model configuration constants defined above.

template <int _num_layers, int _hidden_dim, int _intermediate_dim,
          int _head_dim, int _num_attention_heads, int _num_kv_heads,
          int _kv_block_size, int _matvec_block_size, int _sm_count>
struct globals_t {

    // ========================================================================
    // COMPILE-TIME CONSTANTS
    // ========================================================================
    // Make template parameters accessible as constexpr members
    constexpr static int num_layers = _num_layers;
    constexpr static int matvec_block_size = _matvec_block_size;
    constexpr static int kv_block_size = _kv_block_size;
    constexpr static int head_dim = _head_dim;
    constexpr static int hidden_dim = _hidden_dim;
    constexpr static int intermediate_dim = _intermediate_dim;
    constexpr static int num_attention_heads = _num_attention_heads;
    constexpr static int num_kv_heads = _num_kv_heads;
    constexpr static int sm_count = _sm_count;

    // ========================================================================
    // TYPE ALIASES FOR GLOBAL MEMORY LAYOUTS
    // ========================================================================
    // These types define how tensors are organized in HBM and how they're
    // accessed from the GPU. ThunderKittens' gl<> (global layout) provides
    // multi-dimensional indexing with compile-time tile awareness.

    // Megakernel infrastructure types
    using instruction_layout = megakernel::instruction_layout<config>;
    using timing_layout = megakernel::timing_layout<config>;

    // Weight tensor layout: gl<datatype, batch, row, col, width, tile_type>
    // - bf16: bfloat16 format (good for ML, less precision than fp16 but same range as fp32)
    // - Batch=1: single batch (no batch parallelism in this kernel)
    // - Row=-1, Col=-1: runtime-determined dimensions
    // - Width=hidden_dim: tensors are 2048 columns wide
    // - Tile: st_bf<16, 512> for efficient 16x512 tile loads
    using weights_t =
        kittens::gl<kittens::bf16, 1, -1, -1, hidden_dim,
           kittens::st_bf<matvec_block_size, 512>>; // Assumed to be N by 2048 (X@W.T)

    // Weight layout for MLP down projection (wider input dimension)
    using weights_big_indim_t =
        kittens::gl<kittens::bf16, 1, -1, -1, intermediate_dim,
           kittens::st_bf<matvec_block_size, 512>>; // Assumed to be N by 8192

    // Activation tensor layout (vectors, not matrices)
    // - Multiple tile types for different access patterns:
    //   * sv_bf<hidden_dim>: Full vector (2048 elements)
    //   * sv_bf<head_dim>: Per-head vectors (64 elements)
    //   * sv_bf<matvec_block_size>: Blocked vectors (16 elements)
    using activations_t = kittens::gl<kittens::bf16, 1, 1, 1, hidden_dim,
                                      kittens::sv_bf<hidden_dim>,
                                      kittens::sv_bf<head_dim>,
                                      kittens::sv_bf<matvec_block_size>>;

    // Activation layout for MLP intermediate (8192 dimension)
    using activations_big_indim_t =
        kittens::gl<kittens::bf16, 1, 1, 1, intermediate_dim,
                    kittens::sv_bf<intermediate_dim>,
                    kittens::sv_bf<hidden_dim>,
                    kittens::sv_bf<matvec_block_size>>;

    // Logits layout (vocabulary dimension, runtime-determined)
    using logits_t = kittens::gl<kittens::bf16, 1, 1, 1, -1,
                                 kittens::sv_bf<matvec_block_size>>;

    // Normalization weight layout (RMSNorm scales)
    using norm_weights_t = kittens::gl<kittens::bf16, 1, 1, -1, hidden_dim,
                                       kittens::sv_bf<hidden_dim>,
                                       kittens::sv_bf<matvec_block_size>>;

    // RoPE (Rotary Position Embedding) frequency tables
    // - float (not bf16) for numerical stability
    // - Dimensions: [max_seq_len, head_dim]
    using rope_table_t = kittens::gl<float, 1, 1, -1, head_dim,
                                     kittens::sv_fl<head_dim>>;

    // KV cache layout: [layer, head, seq_pos, head_dim]
    // - Stores keys and values for all positions in sequence
    // - Batch=-1, Head=-1, Seq=-1: runtime dimensions
    // - TMA descriptor for efficient async loads of 16x64 tiles
    using kv_cache_t = kittens::gl<kittens::bf16, -1, -1, -1, head_dim,
                                   kittens::sv_bf<matvec_block_size>,
                                   kittens::tma::descriptor<kittens::st_bf<kv_block_size, head_dim>, 1>>;

    // Attention intermediate buffers (for distributed computation across SMs)
    // - When sequence is long, attention is computed in parallel across SMs
    // - Each SM produces partial results that are later reduced

    // Partial attention outputs: [head, sm_id, head_dim]
    using attn_out_intermediates_t =
        kittens::gl<float, 1, num_attention_heads, -1, head_dim,
                    kittens::sv_fl<head_dim>>;

    // Partial log-sum-exp values: [head, sm_id]
    // - LSE is used for numerically stable softmax reduction
    // - Padded to multiple of 16 for alignment
    using attn_lse_intermediates_t = kittens::gl<float, 1, 1, num_attention_heads, -1,
                                        kittens::sv_fl<((sm_count + 15) / 16) * 16>>;

    // Barrier array for synchronization between SMs
    // - Each layer×operation×head needs a barrier
    // - Dimensions: [layer, operation, head]
    using barriers = kittens::gl<uint, 1, -1, -1, num_attention_heads + 2 * num_kv_heads>;

    // ========================================================================
    // MEGAKERNEL INFRASTRUCTURE
    // ========================================================================

    barriers Bar;  // Synchronization barriers
    instruction_layout instructions;  // Instruction stream
    timing_layout timings;  // Profiling data output

    // ========================================================================
    // MODEL WEIGHTS
    // ========================================================================
    // All weight matrices for the model. These are loaded from HuggingFace
    // checkpoints and remain constant during inference.

    weights_t qkv_weights;  // Combined Q, K, V projection (fused for efficiency)
    norm_weights_t attn_norm_weights;  // RMSNorm before attention
    weights_t o_weights;  // Attention output projection
    norm_weights_t mlp_norm_weights;  // RMSNorm before MLP
    weights_t up_weights;  // MLP up projection
    weights_t gate_weights;  // MLP gate projection (for SwiGLU/SiLU)
    weights_big_indim_t down_weights;  // MLP down projection
    norm_weights_t lm_head_norm_weights;  // Final RMSNorm
    weights_t lm_head_weights;  // Vocabulary projection

    // ========================================================================
    // KV CACHE
    // ========================================================================
    // Persistent storage for keys and values from previous tokens.
    // Essential for autoregressive generation (each new token attends to all
    // previous tokens without recomputing their keys/values).

    kv_cache_t k_cache;  // Key cache: [layer, head, position, head_dim]
    kv_cache_t v_cache;  // Value cache: [layer, head, position, head_dim]

    // ========================================================================
    // STATIC BUFFERS
    // ========================================================================
    // Pre-computed tables that don't change during inference

    rope_table_t rope_cos;  // RoPE cosine frequencies: [position, head_dim]
    rope_table_t rope_sin;  // RoPE sine frequencies: [position, head_dim]

    // ========================================================================
    // ACTIVATION BUFFERS
    // ========================================================================
    // Intermediate activations computed during forward pass.
    // These are reused across layers to minimize memory footprint.

    activations_t hidden_states;  // Main hidden state vector (2048 dim)
    activations_t q_post_rope;  // Query after RoPE rotation
    activations_t attn_out;  // Attention output

    // Attention reduction intermediates (distributed computation)
    attn_lse_intermediates_t attn_lse_intermediates;  // Log-sum-exp values
    attn_out_intermediates_t attn_out_intermediates;  // Partial outputs

    activations_big_indim_t silu_out;  // MLP intermediate (after SiLU activation)
    logits_t logits;  // Final output logits over vocabulary

    // ========================================================================
    // RUNTIME PARAMETERS
    // ========================================================================
    // Values that change per inference call

    unsigned int pos_id;  // Current position in sequence (for RoPE, KV cache indexing)
    float attn_scale;  // Attention scaling factor (1/sqrt(head_dim) = 1/8)
    float rms_norm_eps;  // RMSNorm epsilon for numerical stability (typically 1e-6)
    bool skip_attn_reduction;  // If true, skip reduction step (single SM case)

    // ========================================================================
    // KERNEL LAUNCH CONFIGURATION
    // ========================================================================
    // Methods to determine grid/block dimensions for kernel launch

    dim3 grid() { return dim3(sm_count); }  // One block per SM
    dim3 block() { return dim3(config::NUM_THREADS); }  // 640 threads per block
    int dynamic_shared_memory() { return config::DYNAMIC_SHARED_MEMORY; }  // ~206KB
};

// ============================================================================
// LLAMA 1B INSTANTIATION
// ============================================================================
// Create a concrete type for LLaMA 1B with all parameters filled in.
// This is the type used for actual inference.

typedef globals_t<LLAMA_1B_NUM_LAYERS, LLAMA_1B_HIDDEN_DIM,
                  LLAMA_1B_INTERMEDIATE_DIM, LLAMA_1B_HEAD_DIM,
                  LLAMA_1B_NUM_ATTENTION_HEADS, LLAMA_1B_NUM_KV_HEADS,
                  LLAMA_1B_KV_BLOCK_SIZE, LLAMA_1B_MATVEC_BLOCK_SIZE,
#ifndef KITTENS_BLACKWELL
                  H100_SM_COUNT>  // Use H100 SM count on Hopper
#else
                  B200_SM_COUNT>  // Use B200 SM count on Blackwell
#endif
    llama_1b_globals;

// ============================================================================
// OPERATION FORWARD DECLARATIONS
// ============================================================================
// These structs are defined in separate .cu files and implement the actual
// operations. Each follows the operation interface defined in noop.cuh:
//   - static constexpr int opcode
//   - struct controller { release_lid, init_semaphores }
//   - struct loader { run }
//   - struct launcher { run }
//   - struct consumer { run }
//   - struct storer { run }

// Attention operations
template <typename config = config, typename globals = llama_1b_globals>
struct attention_partial;  // Computes Q*K^T for subset of sequence

template <typename config = config, typename globals = llama_1b_globals>
struct attention_reduction;  // Reduces partial attention results

template <typename config = config, typename globals = llama_1b_globals>
struct rms_qkv_rope_append;  // RMS + QKV projection + RoPE + cache append

template <typename config = config, typename globals = llama_1b_globals>
struct o_proj;  // Attention output projection

// MLP operations
template <typename config = config, typename globals = llama_1b_globals>
struct rms_upgate_silu;  // RMS + up/gate projection + SiLU

template <typename config = config, typename globals = llama_1b_globals>
struct downproj;  // MLP down projection

// ============================================================================
// USAGE EXAMPLE
// ============================================================================
//
// To use this megakernel:
//
// 1. Allocate and populate globals struct on host:
//    llama_1b_globals g;
//    g.qkv_weights.base = d_qkv_weights;  // Device pointer
//    g.hidden_states.base = d_hidden_states;
//    // ... (populate all pointers)
//    g.pos_id = current_position;
//    g.attn_scale = 1.0f / sqrtf(64);  // 1/sqrt(head_dim)
//    g.rms_norm_eps = 1e-6f;
//
// 2. Generate instruction stream (Python layer handles this):
//    - One instruction per operation
//    - Instructions encode: opcode, page IDs, dimensions, etc.
//    - Example: [OPCODE_RMS_QKV_MatVecRopeAppend, layer_id, ...]
//
// 3. Launch megakernel:
//    megakernel::mk<config, llama_1b_globals, NoOp, rms_qkv_rope_append,
//                   attention_partial, attention_reduction, o_proj,
//                   rms_upgate_silu, downproj><<<g.grid(), g.block(),
//                                                 g.dynamic_shared_memory()>>>(g);
//
// 4. Read output from g.logits or g.hidden_states
//
// ============================================================================
// ADVANTAGES OF MEGAKERNEL APPROACH
// ============================================================================
//
// Compared to traditional PyTorch implementation:
//
// 1. Reduced kernel launch overhead:
//    - PyTorch: ~100+ kernel launches per forward pass
//    - Megakernel: 1 kernel launch
//    - Saves microseconds per layer, significant at small batch sizes
//
// 2. Fine-grained scheduling:
//    - Can optimize operation order for L2 cache reuse
//    - Example: Overlap attention computation with next layer's weight loading
//
// 3. Persistent SMs:
//    - Thread blocks stay resident on SMs
//    - Shared memory pages reused across operations
//    - No teardown/setup overhead between operations
//
// 4. Custom fusion:
//    - Operations fused at granularity not possible in PyTorch
//    - Example: RMSNorm + MatMul + RoPE in single operation
//
// 5. Instruction-level control:
//    - Python scheduler can optimize instruction stream
//    - Example: Reorder layers, skip operations, dynamic scheduling
//
// ============================================================================

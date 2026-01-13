#pragma once

#include "kittens.cuh"
#include "megakernel.cuh"
#include <iostream>

using namespace kittens;
using namespace megakernel;

// ============================================================================
// RWKV-7 OPCODES
// ============================================================================
// Define operation codes for each megakernel operation
// Each layer will execute multiple operations in sequence

#define OPCODE_TOKEN_MIXING       1  // Time-mixing with learnable parameters
#define OPCODE_CHANNEL_MIXING     2  // Channel-mixing MLP
#define OPCODE_WKV_RECURRENCE     3  // WKV recurrent attention (if using)
#define OPCODE_LAYER_NORM         4  // Layer normalization

// ============================================================================
// RWKV-7 MODEL CONFIGURATION
// ============================================================================
// Default parameters for a 1.5B RWKV-7 model
// Adjust these for different model sizes

#define RWKV7_1B5_NUM_LAYERS 24
#define RWKV7_1B5_HIDDEN_DIM 2048
#define RWKV7_1B5_INTERMEDIATE_DIM 7168  // Typically ~3.5x hidden_dim
#define RWKV7_1B5_MATVEC_BLOCK_SIZE 16   // Chunk size for distributed matvec
#define H100_SM_COUNT 132
#define B200_SM_COUNT 148

// Semaphore allocation offsets (from FREE_SLOTS_START in megakernel)
constexpr int RMS_START = megakernel::FREE_SLOTS_START;
constexpr int RMS_DONE = RMS_START + 1;

// ============================================================================
// RWKV-7 GLOBAL MEMORY LAYOUT
// ============================================================================
// This struct defines all global memory buffers and their TMA layouts
// Template parameters allow different model sizes without code changes

template <int _num_layers, int _hidden_dim, int _intermediate_dim,
          int _matvec_block_size, int _sm_count>
struct rwkv7_globals_t {

    // Model hyperparameters (accessible at compile-time)
    static constexpr int num_layers = _num_layers;
    static constexpr int hidden_dim = _hidden_dim;
    static constexpr int intermediate_dim = _intermediate_dim;
    static constexpr int matvec_block_size = _matvec_block_size;
    static constexpr int sm_count = _sm_count;

    // ========================================================================
    // MEGAKERNEL INFRASTRUCTURE (Required for all megakernels)
    // ========================================================================

    using instruction_layout = megakernel::instruction_layout<default_config>;
    using timing_layout = megakernel::timing_layout<default_config>;

    // Synchronization barriers for cross-operation dependencies
    // Size: [num_layers, max_opcodes, max_chunks]
    // Each operation atomically increments barriers to signal completion
    using barriers = gl<uint, 1, -1, -1, 1>;

    barriers Bar;
    instruction_layout instructions;
    timing_layout timings;

    // ========================================================================
    // MEMORY LAYOUT DEFINITIONS
    // ========================================================================

    // Weight matrices for matvec operations
    // Layout: [num_layers, num_blocks, block_rows, hidden_dim]
    // Uses tiled layout (st_bf) for efficient TMA access
    using weights_t =
        gl<bf16, 1, -1, -1, hidden_dim, st_bf<matvec_block_size, 512>>;

    // Larger intermediate dimension for channel mixing
    using weights_big_indim_t =
        gl<bf16, 1, -1, -1, intermediate_dim, st_bf<matvec_block_size, 512>>;

    // Activation buffers (single vector for batch=1, decode-only)
    // Layout: [1, 1, 1, hidden_dim] - single token
    using activations_t = gl<bf16, 1, 1, 1, hidden_dim,
                             sv_bf<hidden_dim>,
                             sv_bf<matvec_block_size>>;

    using activations_big_indim_t =
        gl<bf16, 1, 1, 1, intermediate_dim,
           sv_bf<intermediate_dim>,
           sv_bf<matvec_block_size>>;

    // LayerNorm/RMSNorm scale parameters
    // Layout: [num_layers, 1, hidden_dim]
    using norm_weights_t = gl<bf16, 1, 1, -1, hidden_dim,
                              sv_bf<hidden_dim>,
                              sv_bf<matvec_block_size>>;

    // ========================================================================
    // TOKEN MIXING PARAMETERS
    // ========================================================================
    // RWKV token mixing: out = x_curr + (x_prev - x_curr) * param
    // Each parameter is a learned vector per layer

    using tmix_param_t = gl<bf16, -1, 1, 1, hidden_dim, sv_bf<hidden_dim>>;

    tmix_param_t tmix_r;    // Receptance parameter
    tmix_param_t tmix_w;    // Weight parameter
    tmix_param_t tmix_k;    // Key parameter
    tmix_param_t tmix_v;    // Value parameter
    tmix_param_t tmix_a;    // Gate parameter
    tmix_param_t tmix_g;    // Group norm parameter

    // ========================================================================
    // CHANNEL MIXING PARAMETERS
    // ========================================================================

    using cmix_param_t = gl<bf16, -1, 1, 1, hidden_dim, sv_bf<hidden_dim>>;

    cmix_param_t cmix_r;    // Receptance parameter
    cmix_param_t cmix_k;    // Key parameter
    cmix_param_t cmix_v;    // Value parameter

    // ========================================================================
    // WEIGHT MATRICES
    // ========================================================================

    // Token mixing projection weights (if using learned projections)
    weights_t tmix_proj_weights;

    // Channel mixing MLP weights
    weights_t cmix_key_weights;      // hidden_dim -> intermediate_dim
    weights_t cmix_value_weights;    // hidden_dim -> intermediate_dim
    weights_big_indim_t cmix_receptance_weights;  // intermediate_dim -> hidden_dim

    // Layer normalization scales
    norm_weights_t ln_weights;

    // ========================================================================
    // ACTIVATION BUFFERS
    // ========================================================================

    activations_t x;                  // Current input token
    activations_t hidden_states;      // Main residual stream
    activations_t tmix_out;          // Token mixing output
    activations_big_indim_t cmix_intermediates;  // Channel mixing intermediate

    // Recurrent state (previous token for each layer)
    // Layout: [num_layers, 1, hidden_dim]
    using layer_state_t = gl<bf16, -1, 1, 1, hidden_dim, sv_bf<hidden_dim>>;
    layer_state_t x_prev;  // Previous timestep for token mixing

    // WKV state (if using WKV recurrence instead of simple token mixing)
    // using wkv_state_t = gl<float, -1, 1, hidden_dim, 1>;
    // wkv_state_t wkv_aa;  // WKV accumulator state
    // wkv_state_t wkv_bb;  // WKV denominator state
    // wkv_state_t wkv_pp;  // WKV maximum state

    // ========================================================================
    // SCALAR PARAMETERS
    // ========================================================================

    unsigned int pos_id;     // Current position in sequence
    float ln_eps;            // LayerNorm epsilon (typically 1e-5)

    // ========================================================================
    // GRID/BLOCK CONFIGURATION
    // ========================================================================
    // These methods define kernel launch parameters

    dim3 grid() { return dim3(sm_count); }  // One block per SM
    dim3 block() { return dim3(default_config::NUM_THREADS); }  // 20 warps = 640 threads
    int dynamic_shared_memory() { return default_config::DYNAMIC_SHARED_MEMORY; }  // 208KB
};

// ============================================================================
// MODEL SIZE CONFIGURATIONS
// ============================================================================

// RWKV-7 1.5B configuration
typedef rwkv7_globals_t<
    RWKV7_1B5_NUM_LAYERS,
    RWKV7_1B5_HIDDEN_DIM,
    RWKV7_1B5_INTERMEDIATE_DIM,
    RWKV7_1B5_MATVEC_BLOCK_SIZE,
#ifndef KITTENS_BLACKWELL
    H100_SM_COUNT
#else
    B200_SM_COUNT
#endif
> rwkv7_1b5_globals;

// Forward declarations for operations (implemented in separate .cu files)
template <typename config = default_config, typename globals = rwkv7_1b5_globals>
struct rwkv_token_mixing;

template <typename config = default_config, typename globals = rwkv7_1b5_globals>
struct rwkv_channel_mixing;

template <typename config = default_config, typename globals = rwkv7_1b5_globals>
struct rwkv_layer_norm;

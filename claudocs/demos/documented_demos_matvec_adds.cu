// ============================================================================
// MATRIX-VECTOR WITH RESIDUAL ADD - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file implements Operations 4 and 6 of the LLaMA forward pass:
//   - Operation 4 (o_proj): Attention output projection + residual
//   - Operation 6 (downproj): MLP down projection + residual
//
// SHARED PATTERN:
//   Both operations follow the same pattern:
//     Y = X @ W.T + Residual
//   Where:
//     - X: Input activations (from previous operation)
//     - W: Weight matrix
//     - Residual: Skip connection from earlier in the layer
//     - Y: Output activations (written to hidden_states)
//
// RESIDUAL CONNECTIONS:
//   These are critical for training deep networks. Instead of Y = f(X),
//   we compute Y = f(X) + X, allowing gradients to flow directly through
//   the network. In LLaMA:
//     - After attention: hidden = attention_output + hidden (pre-attention)
//     - After MLP: hidden = mlp_output + hidden (pre-MLP)
//
// KEY OPTIMIZATION: store_add_async
//   Instead of:
//     1. Read residual from global memory
//     2. Add matrix-vector result
//     3. Write back to global memory
//   We use:
//     - TMA store_add_async: Atomically add to existing value in HBM
//   This saves memory bandwidth and simplifies synchronization.
//
// ============================================================================

#pragma once

#include "llama.cuh"
#include "utils.cuh"
#include "matvec_pipeline.cuh"

using namespace kittens;
using namespace megakernel;

// ============================================================================
// GENERIC MATVEC + RESIDUAL ADD OPERATION
// ============================================================================
// This template implements the reusable pattern for matrix-vector operations
// that add their result to existing activations.
//
// Template parameters:
//   _EXPECTED_ARRIVAL_COUNT: How many blocks must finish previous operation
//   WeightsPtr: Pointer-to-member for weight matrix in Globals
//   InputActivationsPtr: Pointer-to-member for input in Globals
//   OutputActivationsPtr: Pointer-to-member for output in Globals
//   _opcode: This operation's opcode
//   _prev_opcode: Previous operation's opcode (for barrier synchronization)
//   Config: Megakernel configuration
//   Globals: Global memory layout
//
// Example instantiation for downproj:
//   MatVecAddOp<128, &Globals::down_weights, &Globals::silu_out,
//               &Globals::hidden_states, OPCODE_DownProjResidual, ...>

template <int _EXPECTED_ARRIVAL_COUNT, auto WeightsPtr,
          auto InputActivationsPtr, auto OutputActivationsPtr, int _opcode,
          int _prev_opcode = 0,
          typename Config = default_config,
          typename Globals = llama_1b_globals>
struct MatVecAddOp {
    static constexpr int opcode = _opcode;
    static constexpr int prev_opcode = _prev_opcode;
    static constexpr int EXPECTED_ARRIVAL_COUNT = _EXPECTED_ARRIVAL_COUNT;

    // ========================================================================
    // INSTRUCTION PARSER
    // ========================================================================
    // Decodes instruction to extract operation parameters.
    //
    // Instruction format:
    //   instruction[0] = opcode
    //   instruction[1] = layer index (0-15 for LLaMA 1B)
    //   instruction[2] = start_block_idx (which 16-element block to start from)
    //   instruction[3] = end_block_idx (which block to end at)
    //   instruction[4] = reduction_block_idx (which hidden_dim block, for multi-part ops)
    //
    // Block indexing:
    //   - Activations are 2048 elements, processed in 16-element blocks
    //   - start_block_idx=0, end_block_idx=128 means all 2048 elements
    //   - This allows processing large vectors in multiple megakernel invocations

    struct parsed_instruction {
        int layer, start_block_idx, end_block_idx, reduction_block_idx,
            start_reduction_col, iters;

        __device__ inline parsed_instruction(
            typename Config::instruction_t &instruction) {
            layer = instruction[1];  // Layer index (0-15)

            // Block indices in units of 1 block = 16 elements
            // Example: start=0, end=128 means elements 0-2047
            start_block_idx = instruction[2];
            end_block_idx = instruction[3];

            // For operations split across multiple parts
            // reduction_block_idx in units of hidden_dim (2048)
            // Example: 0 for first part, 1 for second part (if parallelizing)
            reduction_block_idx = instruction[4];
            start_reduction_col = reduction_block_idx * Globals::hidden_dim;

            // Number of iterations = number of 16-element blocks to process
            iters = end_block_idx - start_block_idx;
        }

        __device__ inline parsed_instruction(megakernel::state<Config> &s)
            : parsed_instruction(s.instruction()) {}
    };

    // ========================================================================
    // PIPELINE SPECIFICS
    // ========================================================================
    // Defines how this operation loads weights and stores results.

    struct pipeline_specifics {
        // ====================================================================
        // WEIGHT LOADING
        // ====================================================================
        // Load one weight chunk (16×512 tile) via TMA.
        //
        // Parameters:
        //   iter: Which iteration (0 to iters-1)
        //   col_idx: Which 512-column chunk (0-3, for 4×512=2048 total cols)

        static __device__ inline void
        load_iter(megakernel::state<Config> &s, const globals &g, parsed_instruction &inst,
                  int iter, int col_idx, kittens::st_bf<16, 512> &weight_chunk,
                  kittens::semaphore &sem) {
            // Calculate row and column indices in weight matrix
            // - Rows: (start_block_idx + iter) * 16 (each iter is 16 rows)
            // - Cols: start_reduction_col + 512 * col_idx
            kittens::tma::load_async<dim::ROW, cache_policy::EVICT_FIRST>(
                weight_chunk, g.*WeightsPtr,
                coord<>{inst.layer,
                        (inst.start_block_idx + iter) *
                            Globals::matvec_block_size,
                        inst.start_reduction_col + 512 * col_idx},
                sem);
        }

        // ====================================================================
        // OUTPUT STORAGE WITH RESIDUAL ADD
        // ====================================================================
        // Reduce partial results across warps and add to residual.
        //
        // Key operation: store_add_async
        //   - Atomically adds result to existing value in global memory
        //   - Implements: output[idx] += result (residual connection)

        static __device__ inline void store(megakernel::state<Config> &s, const globals &g,
                                            parsed_instruction &inst,
                                            int output_idx, int output_stage) {
            // Calculate which 16-element block we're storing
            int block_idx = inst.start_block_idx + output_idx;

            // Get pointer to this stage's output scratch space
            uint8_t *output_scratch_start =
                pipeline::get_output_start(s, output_stage);

            // Will store as bf16 (matches output format)
            kittens::sv_bf<16> &output_smem_bf =
                *reinterpret_cast<kittens::sv_bf<16> *>(output_scratch_start);

            // ================================================================
            // STEP 1: REDUCE ACROSS WARPS
            // ================================================================
            // All 16 consumer warps computed partial results
            // Sum them to get final matrix-vector product
            kittens::rv_fl<16> output_rv;
            matvec_reduce<Config, kittens::sv_fl<16>, kittens::rv_fl<16>,
                          pipeline::SCRATCH_BYTES_PER_WARP>(
                output_scratch_start, output_rv);

            // ================================================================
            // STEP 2: CONVERT TO BF16 AND STORE TO SHARED MEMORY
            // ================================================================
            kittens::warp::sync();
            kittens::warp::store(output_smem_bf, output_rv);
            kittens::warp::sync();

            // ================================================================
            // STEP 3: ADD TO RESIDUAL IN GLOBAL MEMORY
            // ================================================================
            if (kittens::warp::laneid() == 0) {
                auto &OutputActivations = g.*OutputActivationsPtr;

                // CRITICAL: store_add_async instead of store_async
                // This atomically adds our result to the existing value
                // Implements the residual connection: Y = MatVec(X) + Residual
                kittens::tma::store_add_async<cache_policy::EVICT_LAST>(
                    OutputActivations, output_smem_bf, {block_idx});

                // Wait for store to complete before signaling
                kittens::tma::store_async_read_wait();
            }

            kittens::warp::sync();
        }
    };

    // Use standard matvec_pipeline infrastructure
    using pipeline = matvec_pipeline<Config, Globals, parsed_instruction,
                                     pipeline_specifics>;

    // ========================================================================
    // CONTROLLER METHODS
    // ========================================================================
    struct controller {
        static __device__ int
        release_lid(const Globals &g,
                    typename Config::instruction_t &instruction, int &query) {
            // Delegate to pipeline's page release policy
            return pipeline::release_lid(g, instruction, query);
        }

        static __device__ int init_semaphores(const Globals &g,
                                              megakernel::state<Config> &s) {
            // Initialize pipeline semaphores
            return pipeline::init_semaphores(s);
        }
    };

    // ========================================================================
    // LOADER WORKER
    // ========================================================================
    struct loader {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            // Standard weight loading loop
            pipeline::loader_loop(s, g);
        }
    };

    // ========================================================================
    // LAUNCHER WORKER
    // ========================================================================
    struct launcher {
        static __device__ void run(const globals &g, megakernel::state<Config> &s) {
            if (kittens::laneid() == 0) {
#ifdef KITTENS_BLACKWELL
                // Blackwell: manage tensor memory
                s.wait_tensor_ready();
                arrive(s.tensor_finished, Config::NUM_CONSUMER_WARPS);
#endif
            }
        }
    };

    // ========================================================================
    // CONSUMER WORKER
    // ========================================================================
    struct consumer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            using sv_t = kittens::sv_bf<pipeline::REDUCTION_DIM_PER_WARP>;
            using rv_t = kittens::rv_fl<pipeline::REDUCTION_DIM_PER_WARP>;
            parsed_instruction inst{s};

            // ================================================================
            // STEP 1: WAIT FOR INPUT ACTIVATIONS TO BE READY
            // ================================================================
            // Previous operation must finish writing to InputActivations
            // Use barrier synchronization in global memory
            if (kittens::laneid() == 0 && kittens::warpid() == 0) {
                int activation_page = pipeline::get_activation_page(s);
                s.wait_page_ready(activation_page);

                // Spin on global memory barrier until previous op completes
                // Barrier format: Bar[layer, operation, block_idx]
                s.record(megakernel::TEVENT_AT_GMEM_WAIT);
                while (*(volatile int *)&g.Bar[{inst.layer, prev_opcode - 1,
                                                inst.reduction_block_idx}] <
                       EXPECTED_ARRIVAL_COUNT) {
                    // Sleep to reduce power consumption while spinning
                    __nanosleep(Config::GMEM_SPIN_LOOP_SLEEP_NANOS);
                }
                s.record(megakernel::TEVENT_DONE_GMEM_WAIT);
            }

            // Synchronize all consumer warps before loading
            group<Config::NUM_CONSUMER_WARPS>::sync(4);

            // ================================================================
            // STEP 2: LOAD INPUT ACTIVATIONS
            // ================================================================
            // Each warp loads its slice of the input vector
            sv_t &activations_smem = reinterpret_cast<sv_t *>(
                &pipeline::get_activations(s))[kittens::warpid()];

            kittens::warp::load(activations_smem, g.*InputActivationsPtr,
                       coord<>{inst.start_reduction_col +
                               kittens::warpid() * pipeline::REDUCTION_DIM_PER_WARP});
            kittens::warp::sync();

            // ================================================================
            // STEP 3: MOVE ACTIVATIONS TO REGISTERS
            // ================================================================
            rv_t activations_vec;
            kittens::warp::load(activations_vec, activations_smem);
            kittens::warp::sync();

            // Release activation page (we're done with shared memory copy)
            s.warp_finish_page(pipeline::get_activation_page(s), 1);

            // ================================================================
            // STEP 4: COMPUTE MATRIX-VECTOR PRODUCT
            // ================================================================
            // Pipeline handles: weights × activations → partial outputs
            pipeline::consumer_loop(s, g, activations_vec);
        }
    };

    // ========================================================================
    // STORER WORKER
    // ========================================================================
    struct storer {
        static __device__ void run(const globals &g, megakernel::state<Config> &s) {
            // Standard storing loop (includes store_add_async in pipeline_specifics)
            pipeline::storer_loop(s, g);
            kittens::warp::sync();

            // ================================================================
            // SIGNAL COMPLETION VIA BARRIER
            // ================================================================
            // Increment barrier so next operation knows we're done
            if (kittens::laneid() == 0) {
                s.record(megakernel::TEVENT_AT_GMEM_STORE);
                parsed_instruction inst{s};

                // Wait for all stores to complete before signaling
                // (Not just read wait - full wait for global visibility)
                kittens::tma::store_async_wait();

                // Atomic increment: signal that 'iters' blocks are complete
                // Next operation waits for this barrier to reach expected count
                atomicAdd(&g.Bar[{inst.layer, opcode - 1, 0}], inst.iters);
                s.record(megakernel::TEVENT_DONE_GMEM_STORE);
            }
        }
    };
};

// ============================================================================
// OPERATION 6: MLP DOWN PROJECTION + RESIDUAL
// ============================================================================
// Completes the MLP block: hidden = down_proj(silu_out) + hidden
//
// Dataflow:
//   Input:  silu_out (8192 dim, output of up/gate + SiLU)
//   Weights: down_weights (2048 × 8192)
//   Output: hidden_states (2048 dim, with residual added)
//
// Expected arrivals: 128 blocks (2048 / 16 = 128)
//   - Each block of 16 elements must complete from previous operation

template <typename Config, typename Globals>
struct downproj : MatVecAddOp<
    llama_1b_globals::hidden_dim / llama_1b_globals::matvec_block_size,  // 2048/16 = 128
    &Globals::down_weights,        // Weight matrix
    &Globals::silu_out,            // Input activations
    &Globals::hidden_states,       // Output (with residual)
    OPCODE_DownProjResidual,       // This operation's opcode (6)
    OPCODE_DownProjResidual - 1,   // Previous operation's opcode (5)
    Config, Globals> {};

// ============================================================================
// OPERATION 4: ATTENTION OUTPUT PROJECTION + RESIDUAL
// ============================================================================
// Completes the attention block: hidden = o_proj(attn_out) + hidden
//
// Dataflow:
//   Input:  attn_out (2048 dim, output of attention mechanism)
//   Weights: o_weights (2048 × 2048)
//   Output: hidden_states (2048 dim, with residual added)
//
// Expected arrivals: 32 blocks (num_attention_heads = 32)
//   - Attention reduction produces results per-head
//   - Each head must complete before we can project

template <typename Config, typename Globals>
struct o_proj : MatVecAddOp<
    llama_1b_globals::num_attention_heads,  // 32 attention heads
    &Globals::o_weights,           // Weight matrix
    &Globals::attn_out,            // Input activations
    &Globals::hidden_states,       // Output (with residual)
    OPCODE_O_ProjResidual,         // This operation's opcode (4)
    OPCODE_O_ProjResidual - 1,     // Previous operation's opcode (3)
    Config, Globals> {};

// ============================================================================
// USAGE IN LLAMA FORWARD PASS
// ============================================================================
//
// Layer N processing (N = 0 to 15):
//
//   1. RMSNorm + QKV projection + RoPE         [Operation 1]
//   2. Attention partial computation           [Operation 2]
//   3. Attention reduction                     [Operation 3]
//   4. O projection + residual  ← o_proj      [Operation 4] ★
//      hidden = o_proj(attn_out) + hidden_pre_attn
//   5. RMSNorm + Up/Gate + SiLU                [Operation 5]
//   6. Down projection + residual ← downproj   [Operation 6] ★
//      hidden = down_proj(silu_out) + hidden_pre_mlp
//
// The residual connections ensure:
//   - Gradients can flow directly through the network
//   - Network can learn identity function (just pass input through)
//   - Helps training deep networks (16 layers for LLaMA 1B)
//
// ============================================================================
// RESIDUAL ADD OPTIMIZATION
// ============================================================================
//
// Traditional approach (3 memory operations):
//   1. Load residual from HBM → registers
//   2. Add: result = matvec_output + residual
//   3. Store result to HBM
//
// Optimized approach (1 memory operation):
//   1. store_add_async: atomically add to HBM
//
// Why this works:
//   - Residual is already in HBM (from earlier in the layer)
//   - TMA store_add hardware support for atomic add
//   - Saves 2 HBM accesses = ~200 cycles on H100
//
// Bandwidth savings:
//   - Traditional: 2048 × 2 bytes × 2 = 8KB read + write
//   - Optimized: 2048 × 2 bytes × 1 = 4KB write only
//   - 50% bandwidth reduction for residual connection
//
// ============================================================================
// BARRIER SYNCHRONIZATION
// ============================================================================
//
// These operations use global memory barriers (Bar) for synchronization
// because their inputs come from operations that may run on different SMs.
//
// Example for o_proj:
//   - Attention reduction (Op 3) runs across multiple SMs
//   - Each SM writes partial results to attn_out
//   - Each SM increments Bar[layer, 3, head_idx]
//   - o_proj spins waiting for all 32 heads to complete
//   - Once Bar reaches 32, all attention outputs are ready
//
// This is more efficient than global synchronization because:
//   - No kernel launches between operations
//   - Minimal overhead (just atomic increment + spin)
//   - Enables fine-grained pipelining across SMs
//
// ============================================================================

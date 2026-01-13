// ============================================================================
// MLP UP/GATE PROJECTION WITH SILU - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file implements Operation 5 of the LLaMA forward pass:
//   MLP block input processing with SiLU (Swish) activation
//
// ALGORITHM:
//   1. RMS normalization of hidden states
//   2. Two parallel matrix-vector products:
//      - up_proj: hidden (2048) → up (8192)
//      - gate_proj: hidden (2048) → gate (8192)
//   3. SiLU activation: gate = gate / (1 + exp(-gate))
//   4. Element-wise multiply: output = up * gate
//   5. Store to silu_out for next operation (downproj)
//
// WHY SILU (Swish)?
//   SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
//   - Smooth, non-monotonic activation
//   - Better gradient flow than ReLU
//   - Used in modern transformers (GPT, LLaMA, PaLM)
//
// WHY UP/GATE PATTERN?
//   - Gate controls information flow (like LSTM gates)
//   - Up provides linear transformation
//   - Together: gated linear unit (GLU variant)
//   - Empirically better than simple MLP
//
// MEMORY LAYOUT:
//   Hidden: 2048 elements (input)
//   Up weights: 8192 × 2048 (projects to intermediate dimension)
//   Gate weights: 8192 × 2048 (gate values)
//   Silu_out: 8192 elements (output)
//
// PIPELINING:
//   Processes weights in chunks, alternating between up and gate
//   - Iteration 0: up weights for block 0
//   - Iteration 1: gate weights for block 0
//   - Iteration 2: up weights for block 1
//   - Iteration 3: gate weights for block 1
//   - ...
// ============================================================================

#include "llama.cuh"
#include "utils.cuh"

using namespace kittens;
using namespace megakernel;

using globals = llama_1b_globals;
using config = default_config;

// ============================================================================
// RMS + UP/GATE MLP OPERATION
// ============================================================================
template <typename Config, typename Globals> struct rms_upgate_silu {
    static constexpr int opcode = OPCODE_RMS_DoubleMatVecSiLU;  // Opcode 5
    static constexpr int prev_opcode = OPCODE_O_ProjResidual;   // Previous: o_proj (4)

    // Expected arrivals: All blocks from previous operation
    // 2048 hidden_dim / 16 matvec_block_size = 128 blocks
    static constexpr int EXPECTED_ARRIVAL_COUNT =
        Globals::hidden_dim / Globals::matvec_block_size;

    // ========================================================================
    // INSTRUCTION PARSER
    // ========================================================================
    // Instruction format:
    //   instruction[0] = opcode (5)
    //   instruction[1] = layer_idx (0-15)
    //   instruction[2] = num_blocks (how many 16-element blocks to process)
    //   instruction[3+] = block_idxs (which blocks to process)

    struct parsed_instruction {
        int layer_idx, start_block_idx, end_block_idx, iters;
        int *block_idxs;  // Array of block indices to process

        __device__ inline parsed_instruction(
            typename Config::instruction_t &instruction) {
            layer_idx = instruction[1];

            // iters = 2 * num_blocks (because we do both up AND gate)
            iters = 2 * instruction[2];

            // Pointer to block index array in instruction
            block_idxs = instruction + 3;
        }

        __device__ inline parsed_instruction(megakernel::state<Config> &s)
            : parsed_instruction(s.instruction()) {}
    };

    // ========================================================================
    // PIPELINE SPECIFICS
    // ========================================================================
    struct pipeline_specifics {
        // ====================================================================
        // WAIT FOR INPUT ACTIVATIONS
        // ====================================================================
        // Spin on barrier until previous operation (o_proj) completes
        static __device__ inline void gmem_wait(const Globals &g,
                                                megakernel::state<Config> &s) {
            parsed_instruction inst{s};

            // Wait for all blocks from previous operation
            // prev_opcode - 1 because barriers are 0-indexed by operation
            while (
                *(volatile int *)&g.Bar[{inst.layer_idx, prev_opcode - 1, 0}] <
                EXPECTED_ARRIVAL_COUNT) {
                __nanosleep(Config::GMEM_SPIN_LOOP_SLEEP_NANOS);
            }
        }

        // ====================================================================
        // LOAD WEIGHT ITERATION
        // ====================================================================
        // Alternate between loading up_weights and gate_weights
        //
        // Iteration pattern:
        //   iter 0 (even): up_weights for block 0
        //   iter 1 (odd):  gate_weights for block 0
        //   iter 2 (even): up_weights for block 1
        //   iter 3 (odd):  gate_weights for block 1

        static __device__ inline void
        load_iter(megakernel::state<Config> &s, const globals &g,
                  parsed_instruction &inst, int iter, int col_idx,
                  kittens::st_bf<16, 512> &weight_chunk,
                  kittens::semaphore &sem) {
            // Which output block are we computing?
            // (Divide by 2 because each block needs 2 iters: up + gate)
            auto block_idx = inst.block_idxs[iter / 2];

            if (iter % 2 == 0) {
                // Even iterations: load up projection weights
                kittens::tma::load_async<dim::ROW, cache_policy::EVICT_FIRST>(
                    weight_chunk, g.up_weights,
                    {inst.layer_idx, block_idx, col_idx}, sem);
            } else {
                // Odd iterations: load gate projection weights
                kittens::tma::load_async<dim::ROW, cache_policy::EVICT_FIRST>(
                    weight_chunk, g.gate_weights,
                    {inst.layer_idx, block_idx, col_idx}, sem);
            }
        }

        // ====================================================================
        // STORE OUTPUT WITH SILU ACTIVATION
        // ====================================================================
        // Every pair of iterations (up + gate), we:
        //   1. Reduce up projection across warps
        //   2. Reduce gate projection across warps
        //   3. Apply SiLU to gate: gate = gate / (1 + exp(-gate))
        //   4. Multiply: output = up * gate
        //   5. Store to silu_out in global memory

        static __device__ inline void store(megakernel::state<Config> &s, const Globals &g,
                                            parsed_instruction &inst,
                                            int output_idx, int output_stage) {
            // Only store on odd iterations (when both up and gate are ready)
            if (output_idx % 2 == 0) {
                return;  // Wait for gate to be ready
            }

            auto true_output_idx = output_idx / 2;  // Actual block index

            // ================================================================
            // DETERMINE SCRATCH SPACE LOCATIONS
            // ================================================================
            // Current iteration (gate): output_stage
            // Previous iteration (up): prev_output_stage
            // Note: 3 output stages hardcoded for now
            auto prev_output_idx = (output_idx - 1);
            auto prev_output_stage = prev_output_idx % 3;

            int block_idx = inst.block_idxs[true_output_idx];

            // Get pointers to scratch space for current and previous stages
            uint8_t *output_scratch_start =
                pipeline::get_output_start(s, output_stage);
            uint8_t *prev_output_scratch_start =
                pipeline::get_output_start(s, prev_output_stage);

            // Final output location in shared memory
            kittens::sv_bf<16> &out_smem =
                *reinterpret_cast<kittens::sv_bf<16> *>(output_scratch_start);

            kittens::rv_fl<16> up_out, gate_out, gate_scratch;

            // ================================================================
            // STEP 1: REDUCE UP AND GATE PROJECTIONS
            // ================================================================
            // Sum partial results from all 16 consumer warps

            // TODO: Could optimize by reducing up_out while gate is still
            // being computed, but kept simple for now
            matvec_reduce<Config, kittens::sv_fl<16>, kittens::rv_fl<16>,
                          pipeline::SCRATCH_BYTES_PER_WARP>(
                prev_output_scratch_start, up_out);

            matvec_reduce<Config, kittens::sv_fl<16>, kittens::rv_fl<16>,
                          pipeline::SCRATCH_BYTES_PER_WARP>(
                output_scratch_start, gate_out);

            // ================================================================
            // STEP 2: APPLY SILU ACTIVATION TO GATE
            // ================================================================
            // SiLU(x) = x / (1 + exp(-x))
            //
            // Computed as:
            //   1. gate_scratch = -gate
            //   2. gate_scratch = exp(gate_scratch) = exp(-gate)
            //   3. gate_scratch = gate_scratch + 1 = 1 + exp(-gate)
            //   4. gate_out = gate / gate_scratch = gate / (1 + exp(-gate))

            kittens::warp::mul(gate_scratch, gate_out, -1.f);  // Negate
            kittens::warp::exp(gate_scratch, gate_scratch);    // Exponential
            kittens::warp::add(gate_scratch, gate_scratch, 1.f);  // Add 1
            kittens::warp::div(gate_out, gate_out, gate_scratch);  // Divide

            // Now gate_out contains sigmoid(original_gate)

            // ================================================================
            // STEP 3: GATED LINEAR UNIT
            // ================================================================
            // Multiply up by gated: output = up * gate
            kittens::warp::mul(gate_out, up_out, gate_out);

            // Wait before overwriting gate_out (still need it)
            kittens::warp::sync();

            // ================================================================
            // STEP 4: WRITE TO SHARED MEMORY
            // ================================================================
            kittens::warp::store(out_smem, gate_out);
            kittens::warp::sync();

            // ================================================================
            // STEP 5: WRITE TO GLOBAL MEMORY
            // ================================================================
            if (kittens::laneid() == 0) {
                kittens::tma::store_async<cache_policy::EVICT_LAST>(
                    g.silu_out, out_smem, {block_idx});
                kittens::tma::store_async_wait();

                // ============================================================
                // STEP 6: UPDATE BARRIER FOR NEXT OPERATION
                // ============================================================
                s.record(megakernel::TEVENT_AT_GMEM_STORE);

                // Signal that this block is complete
                // Block index scaled by matvec_block_size / hidden_dim
                // to align with barrier granularity
                atomicAdd(&g.Bar[{inst.layer_idx, opcode - 1,
                                  block_idx * globals::matvec_block_size /
                                      globals::hidden_dim}],
                          1);

                s.record(megakernel::TEVENT_DONE_GMEM_STORE);
            }

            kittens::warp::sync();
        }
    };

    // ========================================================================
    // PIPELINE INSTANTIATION
    // ========================================================================
    // Use rms_matvec_pipeline for RMSNorm + MatVec fusion
    using pipeline =
        rms_matvec_pipeline<Config, Globals, parsed_instruction,
                            pipeline_specifics,
                            &Globals::hidden_states,      // Input activations
                            &Globals::mlp_norm_weights>;  // RMSNorm weights

    // Verify we have 3 output stages (as assumed in store())
    static_assert(pipeline::OUTPUT_PIPELINE_STAGES == 3);

    // ========================================================================
    // CONTROLLER METHODS
    // ========================================================================
    struct controller {
        static __device__ int
        release_lid(const Globals &g,
                    typename Config::instruction_t &instruction, int &query) {
            return pipeline::release_lid(g, instruction, query);
        }

        static __device__ int init_semaphores(const Globals &g,
                                              megakernel::state<Config> &s) {
            return pipeline::init_semaphores(s);
        }
    };

    // ========================================================================
    // LOADER WORKER
    // ========================================================================
    struct loader {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            parsed_instruction inst{s};
            // Pipeline loader handles both RMS weights and up/gate weights
            pipeline::loader_loop(s, g, inst.layer_idx);
        }
    };

    // ========================================================================
    // LAUNCHER WORKER
    // ========================================================================
    struct launcher {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            pipeline::launcher_loop(s, g);
        }
    };

    // ========================================================================
    // CONSUMER WORKER
    // ========================================================================
    struct consumer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            // Pipeline consumer handles:
            // 1. Loading hidden_states from global memory
            // 2. RMS normalization
            // 3. Matrix-vector products (alternating up/gate)
            pipeline::consumer_loop(s, g);
        }
    };

    // ========================================================================
    // STORER WORKER
    // ========================================================================
    struct storer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            // iter_scale=2 because we store every 2 iterations (up + gate pair)
            pipeline::storer_loop<2>(s, g);
        }
    };
};

// ============================================================================
// USAGE IN LLAMA FORWARD PASS
// ============================================================================
//
// After attention block completes (operations 1-4), the MLP block runs:
//
//   5. rms_upgate_silu (this operation):
//      a. RMSNorm: hidden_norm = RMSNorm(hidden)
//      b. Up projection: up = hidden_norm @ up_weights.T (2048 → 8192)
//      c. Gate projection: gate = hidden_norm @ gate_weights.T (2048 → 8192)
//      d. SiLU activation: gate_activated = gate / (1 + exp(-gate))
//      e. Gating: silu_out = up * gate_activated
//
//   6. downproj:
//      hidden = silu_out @ down_weights.T + hidden (8192 → 2048, with residual)
//
// The MLP expands to 4x dimension (2048 → 8192 → 2048), following the
// standard transformer FFN pattern. The gating mechanism allows the network
// to control information flow, similar to LSTM gates.
//
// ============================================================================
// COMPUTATIONAL COST
// ============================================================================
//
// For LLaMA 1B (single token):
//   - RMSNorm: 2048 elements → negligible cost
//   - Up projection: 2048 × 8192 = 16.8M multiply-adds
//   - Gate projection: 2048 × 8192 = 16.8M multiply-adds
//   - SiLU: 8192 exp() calls + arithmetic → ~100K cycles
//   - Gating: 8192 multiplies → negligible
//
// Total: ~34M FLOPs
// On H100: ~34M / 1000 TFLOPS = 0.034 μs (compute bound)
// In practice: ~0.5 μs (memory bound for weight loading)
//
// Breakdown:
//   - Weight loading: ~300 ns (2×8192×2048×2 bytes / 3 TB/s)
//   - Compute: ~34 ns (if fully utilized)
//   - Overhead: ~166 ns (synchronization, activation)
//
// ============================================================================
// OPTIMIZATION OPPORTUNITIES
// ============================================================================
//
// 1. Overlapped Reduction:
//    Currently: wait for gate, reduce up, reduce gate
//    Better: reduce up while waiting for gate weights to load
//
// 2. Fused exp():
//    SiLU requires exp(-x) which is expensive (~100 cycles)
//    Could use fast approximation or tensor core-based exp
//
// 3. Weight Reuse:
//    Up and gate weights could be fused into single matrix
//    Load once, split in registers
//    Saves 1 TMA operation
//
// 4. Activation Fusion:
//    Could fuse SiLU with reduction step
//    Apply activation while reducing across warps
//
// ============================================================================

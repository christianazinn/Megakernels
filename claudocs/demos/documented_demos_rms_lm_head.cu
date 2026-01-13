// ============================================================================
// LM HEAD FINAL PROJECTION - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file implements Operation 7 of the LLaMA forward pass:
//   Final layer normalization and vocabulary projection
//
// ALGORITHM:
//   1. RMS normalization of final hidden states (from last layer)
//   2. Matrix-vector product: hidden (2048) × lm_head_weights → logits (128256)
//   3. Store logits for next token prediction
//
// PURPOSE:
//   This is the final operation in the LLaMA forward pass. It converts the
//   hidden representation (2048 dimensions) into logits over the vocabulary
//   (128256 tokens for LLaMA). The token with highest logit is typically
//   selected as the next token (greedy decoding) or sampled from the
//   distribution (sampling).
//
// WHY RMS NORM BEFORE LM HEAD?
//   - Stabilizes the magnitude of hidden states
//   - Prevents extreme logit values
//   - Improves numerical stability for softmax/sampling
//
// VOCABULARY SIZE:
//   LLaMA 1B uses 128256 tokens (power of 256 for efficient processing)
//   This requires a MASSIVE weight matrix: 128256 × 2048 = 262M parameters
//   At bf16: 262M × 2 bytes = 524MB just for this layer!
//
// CHUNKED PROCESSING:
//   Because of the huge vocabulary, we process in chunks:
//   - Typical: 512 chunks × 256 tokens/chunk = 131072 tokens
//   - Actual vocab: 128256 tokens (some chunks are partial)
//   - This allows pipelining and doesn't exhaust shared memory
//
// ============================================================================

#include "llama.cuh"
#include "utils.cuh"
#include "matvec_pipeline.cuh"

using namespace kittens;
using namespace megakernel;

using globals = llama_1b_globals;

// ============================================================================
// LM HEAD OPERATION
// ============================================================================
template <typename Config, typename Globals> struct rms_lm_head {
    static constexpr int opcode = OPCODE_RMS_LM_Head;  // Opcode 7 (final operation)

    // Expected arrivals from previous operation (downproj in last layer)
    // 512 = conservative estimate for chunked processing
    // Actual: 2048 / 16 = 128, but allowing for multiple SM parallelism
    static constexpr int EXPECTED_ARRIVAL_COUNT = 512;

    // ========================================================================
    // INSTRUCTION PARSER
    // ========================================================================
    // Instruction format:
    //   instruction[0] = opcode (7)
    //   instruction[1] = start_block_idx (which vocab chunk to start from)
    //   instruction[2] = end_block_idx (which vocab chunk to end at)
    //
    // Vocab chunking:
    //   - Total vocab: 128256 tokens
    //   - Chunk size: variable (typically 256-512 tokens)
    //   - start/end define which range to process
    //   - Multiple instructions can process different ranges in parallel

    struct parsed_instruction {
        int start_block_idx, end_block_idx, iters;

        __device__ inline parsed_instruction(
            typename Config::instruction_t &instruction) {
            start_block_idx = instruction[1];  // Start vocab block
            end_block_idx = instruction[2];    // End vocab block
            iters = end_block_idx - start_block_idx;  // Number of blocks to process
        }

        __device__ inline parsed_instruction(megakernel::state<Config> &s)
            : parsed_instruction(s.instruction()) {}
    };

    // ========================================================================
    // PIPELINE SPECIFICS
    // ========================================================================
    struct pipeline_specifics {
        // ====================================================================
        // WAIT FOR INPUT HIDDEN STATES
        // ====================================================================
        // Wait for final layer's downproj to complete
        // This is the output of layer 15 (last layer) in LLaMA 1B
        static __device__ inline void gmem_wait(const Globals &g,
                                                megakernel::state<Config> &s) {
            parsed_instruction inst{s};

            // Wait on last layer's (num_layers - 1) downproj operation
            // OPCODE_DownProjResidual - 1 = 5 (downproj's barrier index)
            while (*(volatile int *)&g.Bar[{globals::num_layers - 1,
                                            OPCODE_DownProjResidual - 1, 0}] <
                   EXPECTED_ARRIVAL_COUNT) {
                __nanosleep(Config::GMEM_SPIN_LOOP_SLEEP_NANOS);
            }
        }

        // ====================================================================
        // LOAD LM HEAD WEIGHTS
        // ====================================================================
        // Load weights for vocabulary projection
        //
        // Weight matrix: 128256 × 2048 (vocab_size × hidden_dim)
        // We load in 16×512 chunks, iterating over vocab dimension

        static __device__ inline void
        load_iter(megakernel::state<Config> &s, const globals &g,
                  parsed_instruction &inst, int iter, int col_idx,
                  kittens::st_bf<16, 512> &weight_chunk,
                  kittens::semaphore &sem) {
            auto block_idx = inst.start_block_idx + iter;

            // Load weight chunk: 16 vocab tokens × 512 hidden dims
            // block_idx: which set of 16 tokens
            // col_idx: which 512-column chunk (0-3 for 2048 total columns)
            kittens::tma::load_async<dim::ROW, cache_policy::EVICT_FIRST>(
                weight_chunk, g.lm_head_weights, {block_idx, col_idx}, sem);
        }

        // ====================================================================
        // STORE LOGITS
        // ====================================================================
        // Reduce partial results and write logits to global memory
        static __device__ inline void store(megakernel::state<Config> &s,
                                            const Globals &g,
                                            parsed_instruction &inst,
                                            int output_idx, int output_stage) {
            int block_idx = inst.start_block_idx + output_idx;

            // ================================================================
            // STEP 1: GET OUTPUT SCRATCH SPACE
            // ================================================================
            uint8_t *output_scratch_start =
                pipeline::get_output_start(s, output_stage);
            kittens::sv_bf<16> &logits_smem_bf =
                *reinterpret_cast<kittens::sv_bf<16> *>(output_scratch_start);

            // ================================================================
            // STEP 2: REDUCE ACROSS WARPS
            // ================================================================
            // All 16 consumer warps computed partial results
            // Sum them to get final logits for these 16 tokens
            kittens::rv_fl<16> logits_rv;
            matvec_reduce<Config, kittens::sv_fl<16>, kittens::rv_fl<16>,
                          pipeline::SCRATCH_BYTES_PER_WARP>(
                output_scratch_start, logits_rv);

            // ================================================================
            // STEP 3: CONVERT TO BF16 AND WRITE TO SHARED MEMORY
            // ================================================================
            kittens::warp::sync();
            kittens::warp::store(logits_smem_bf, logits_rv);
            kittens::warp::sync();

            // ================================================================
            // STEP 4: WRITE LOGITS TO GLOBAL MEMORY
            // ================================================================
            if (kittens::warp::laneid() == 0) {
                // Record timing for final output
                s.record(megakernel::TEVENT_OUTPUT_READY);

                // Store logits to global memory
                // Logits layout: [batch, head, seq, vocab_block]
                // For batch=1, head=1, seq=1: {0, 0, 0, block_idx}
                kittens::tma::store_async<cache_policy::EVICT_LAST>(
                    g.logits, logits_smem_bf, {0, 0, 0, block_idx});

                // Wait for store to complete
                kittens::tma::store_async_read_wait();
            }

            kittens::warp::sync();

            // Note: No barrier update needed - this is the final operation
            // Python layer will read logits and select next token
        }
    };

    // ========================================================================
    // PIPELINE INSTANTIATION
    // ========================================================================
    // Use rms_matvec_pipeline for RMSNorm + MatVec fusion
    using pipeline =
        rms_matvec_pipeline<Config, Globals, parsed_instruction,
                            pipeline_specifics,
                            &Globals::hidden_states,        // Input: final hidden states
                            &Globals::lm_head_norm_weights>;  // RMSNorm weights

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
            // Load LM head weights
            // Note: layer_idx=0 because lm_head is not per-layer
            // (There's only one lm_head for the entire model)
            pipeline::loader_loop(s, g, 0);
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
            // Pipeline handles:
            // 1. Loading final hidden_states from last layer
            // 2. RMS normalization
            // 3. Matrix-vector product (hidden × lm_head_weights)
            pipeline::consumer_loop(s, g);
        }
    };

    // ========================================================================
    // STORER WORKER
    // ========================================================================
    struct storer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            // Standard storing loop
            // Stores logits to g.logits for token selection
            pipeline::storer_loop(s, g);
        }
    };
};

// ============================================================================
// USAGE IN LLAMA FORWARD PASS
// ============================================================================
//
// Complete forward pass for generating one token:
//
//   Layers 0-15 (repeat for each layer):
//     1. RMSNorm + QKV projection + RoPE + cache append
//     2. Attention partial computation
//     3. Attention reduction
//     4. O projection + residual
//     5. RMSNorm + Up/Gate + SiLU
//     6. Down projection + residual
//
//   Final (after all layers):
//     7. RMSNorm + LM head projection ← rms_lm_head ★
//        logits = LM_head(RMSNorm(hidden_states[-1]))
//
// Post-processing (done in Python):
//   - Apply temperature scaling: logits /= temperature
//   - Apply top-k/top-p filtering
//   - Sample or greedy select: next_token = argmax(logits)
//   - Decode token to text
//
// ============================================================================
// PERFORMANCE CHARACTERISTICS
// ============================================================================
//
// Computational cost (single token):
//   - RMSNorm: 2048 elements → negligible
//   - MatVec: 2048 × 128256 = 262M multiply-adds
//   - Total: ~524M FLOPs (2× for multiply-add)
//
// Memory cost:
//   - Weight matrix: 128256 × 2048 × 2 bytes = 524MB
//   - Hidden states: 2048 × 2 bytes = 4KB
//   - Logits: 128256 × 2 bytes = 256KB
//
// Bottleneck: Weight loading from HBM
//   - 524MB / 3 TB/s = 175 μs (ideal)
//   - Actual: ~200-250 μs (includes overhead)
//   - Compute time: ~0.5 μs (if fully utilizing tensor cores)
//
// Optimization: Chunked processing
//   - Don't compute all 128K logits at once
//   - For sampling: compute only top-k vocab subset
//   - For beam search: compute only relevant candidates
//   - Can reduce to ~1000 tokens → 200x speedup!
//
// ============================================================================
// VOCABULARY PROJECTION OPTIMIZATION
// ============================================================================
//
// Standard approach (this implementation):
//   Compute full logits over entire vocab (128256 tokens)
//
// Optimized approaches:
//
// 1. Adaptive softmax:
//    - Frequent tokens: full precision
//    - Rare tokens: lower precision or skip
//    - Reduces effective vocab size by 10-100x
//
// 2. Learned sparse output:
//    - Train model to predict which vocab regions are relevant
//    - Only compute logits for predicted region
//    - Requires model changes
//
// 3. Cached logits:
//    - Cache logits for common prefixes
//    - Only update affected tokens when prefix changes
//    - Works well for repetitive generation
//
// 4. Quantized weights:
//    - Store lm_head_weights in int8 or int4
//    - Dequantize on-the-fly during MatVec
//    - 2-4x memory bandwidth reduction
//
// For LLaMA 1B at batch size 1, the LM head MatVec is the single most
// expensive operation (~40% of total latency). These optimizations can
// reduce end-to-end latency by 25-35%.
//
// ============================================================================
// NEXT STEPS AFTER LM HEAD
// ============================================================================
//
// The megakernel writes logits to g.logits. Python layer then:
//
// 1. Read logits from GPU:
//    logits_cpu = logits_gpu.cpu()  # DtoH transfer
//
// 2. Apply sampling/selection:
//    if greedy:
//        next_token = torch.argmax(logits)
//    else:
//        probs = torch.softmax(logits / temperature, dim=-1)
//        next_token = torch.multinomial(probs, 1)
//
// 3. Decode to text:
//    text = tokenizer.decode([next_token])
//
// 4. Update KV cache and repeat:
//    - Append new token to sequence
//    - Generate next instruction stream
//    - Launch megakernel again
//
// For autoregressive generation, steps 1-4 repeat until:
//   - EOS token generated
//   - Maximum length reached
//   - User stops generation
//
// ============================================================================

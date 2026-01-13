// ============================================================================
// MATRIX-VECTOR PIPELINE - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file provides reusable infrastructure for matrix-vector operations in
// the LLaMA megakernel. It implements a pipelined execution pattern where:
//   - Loader streams weight tiles from HBM to shared memory
//   - Consumers compute partial products (vector × weight_chunk)
//   - Storer reduces partial results and writes to HBM
//
// TWO PIPELINE TEMPLATES:
//   1. matvec_pipeline: Basic matrix-vector product
//   2. rms_matvec_pipeline: RMSNorm + matrix-vector product (fused)
//
// PIPELINING STRATEGY:
//   - INPUT_PIPELINE_STAGES = 3: Triple-buffer weight loading
//     * Stage 0 loads while stage 1 computes and stage 2 stores
//   - OUTPUT_PIPELINE_STAGES = 3: Triple-buffer output accumulation
//     * Stage 0 reduces while stage 1 stores and stage 2 frees
//
// MEMORY LAYOUT:
//   - Page 0: Activations (input vector, 2048 elements)
//   - Pages 1-12: Weight tiles (3 stages × 4 pages/stage = 12 pages)
//   - Scratch space: Partial outputs (3 stages × 16 warps × 16 floats)
//
// This architecture enables maximum throughput for Y = X @ W.T operations
// where X is a vector (batch size 1) and W is a large weight matrix.
// ============================================================================

#pragma once

#include "llama.cuh"

// ============================================================================
// BASIC MATRIX-VECTOR PIPELINE
// ============================================================================
// Template parameters:
//   Config: Megakernel configuration (default_config)
//   Globals: Global memory layout (llama_1b_globals)
//   parsed_instruction: Operation-specific instruction parser
//   pipeline_specifics: Operation-specific load/store logic
//
// The pipeline_specifics struct must provide:
//   - gmem_wait(): Wait for input activations to be ready
//   - load_iter(): Load one weight chunk
//   - store(): Store one output chunk

template <typename Config, typename Globals, typename parsed_instruction,
          typename pipeline_specifics>
struct matvec_pipeline {
    // ========================================================================
    // PIPELINE CONFIGURATION
    // ========================================================================

    // Number of weight loading stages (triple buffering)
    // - Stage 0: Loading new weights
    // - Stage 1: Computing with loaded weights
    // - Stage 2: Freeing finished weights
    static constexpr int INPUT_PIPELINE_STAGES = 3;

    // Number of output accumulation stages (triple buffering)
    // - Stage 0: Accumulating new outputs
    // - Stage 1: Reducing accumulated outputs
    // - Stage 2: Storing reduced outputs
    static constexpr int OUTPUT_PIPELINE_STAGES = 3;

    // Pages per weight stage
    // - 4 pages × 16KB = 64KB per stage
    // - Enough for 16 rows × 2048 cols × 2 bytes (bf16) = 65536 bytes
    static constexpr int STAGE_PAGES = 4;

    // Page allocation strategy
    static constexpr int ACTIVATION_PAGE = 0;     // Logical page 0: activations
    static constexpr int WEIGHTS_START_PAGE = 1;  // Logical pages 1+: weights

    // ========================================================================
    // PARALLELIZATION CONFIGURATION
    // ========================================================================

    // Columns processed per consumer warp
    // - 2048 hidden_dim / 16 warps = 128 columns per warp
    // - Each warp computes partial dot product over its column slice
    static constexpr int REDUCTION_DIM_PER_WARP =
        Globals::hidden_dim / Config::NUM_CONSUMER_WARPS;

    // ========================================================================
    // SEMAPHORE CONFIGURATION
    // ========================================================================

    // Total semaphores needed for pipeline coordination:
    // - 1: activations_arrived (input ready)
    // - 3: weights_arrived[0-2] (each stage's weights loaded)
    // - 3: weights_finished[0-2] (each stage's weights consumed)
    // - 3: outputs_arrived[0-2] (each stage's outputs accumulated)
    // - 3: outputs_finished[0-2] (each stage's outputs stored)
    // Total: 1 + 3*2 + 3*2 = 13 semaphores
    static constexpr int SEM_COUNT =
        1 + (INPUT_PIPELINE_STAGES + OUTPUT_PIPELINE_STAGES) * 2;

    // ========================================================================
    // SCRATCH MEMORY CONFIGURATION
    // ========================================================================

    // Each warp outputs 16 floats per iteration
    static constexpr int SCRATCH_BYTES_PER_WARP = 16 * sizeof(float);

    // Each output stage needs space for all 16 consumer warps
    static constexpr int SCRATCH_BYTES_PER_STAGE =
        SCRATCH_BYTES_PER_WARP * Config::NUM_CONSUMER_WARPS;

    // Total scratch usage across all output stages
    // - 3 stages × 16 warps × 16 floats × 4 bytes = 3072 bytes
    // - Well under the 4096 byte limit in default_config
    static constexpr int USED_SCRATCH_BYTES =
        OUTPUT_PIPELINE_STAGES * SCRATCH_BYTES_PER_STAGE;
    static_assert(USED_SCRATCH_BYTES <= Config::SCRATCH_BYTES,
                  "USED_SCRATCH_BYTES must be less than SCRATCH_BYTES");

    // ========================================================================
    // PAGE ACCESSOR FUNCTIONS
    // ========================================================================

    // Get physical page ID for activation vector
    __device__ static inline int get_activation_page(megakernel::state<Config> &s) {
        return s.pid(ACTIVATION_PAGE);
    }

    // Get physical page ID for weight tile
    // Parameters:
    //   stage: Which pipeline stage (0-2)
    //   offset: Which page within stage (0-3)
    // Returns: Physical page ID
    //
    // Example: get_weight_page(s, 1, 2) → lid 7 (1+1*4+2) → pid X
    __device__ static inline int get_weight_page(megakernel::state<Config> &s, int stage,
                                                 int offset) {
        return s.pid(WEIGHTS_START_PAGE + stage * STAGE_PAGES + offset);
    }

    // ========================================================================
    // SEMAPHORE ACCESSOR FUNCTIONS
    // ========================================================================

    // Semaphore 0: Signals that activation vector is loaded and ready
    __device__ static inline kittens::semaphore &activations_arrived(megakernel::state<Config> &s) {
        return s.semaphores()[0];
    }

    // Semaphores 1-3: Signal that weights for stage N are loaded
    __device__ static inline kittens::semaphore &weights_arrived(megakernel::state<Config> &s,
                                                        int stage) {
        return s.semaphores()[1 + stage];
    }

    // Semaphores 4-6: Signal that weights for stage N are consumed (can be freed)
    __device__ static inline kittens::semaphore &weights_finished(megakernel::state<Config> &s,
                                                         int stage) {
        return s.semaphores()[1 + INPUT_PIPELINE_STAGES + stage];
    }

    // Semaphores 7-9: Signal that outputs for stage N are accumulated
    __device__ static inline kittens::semaphore &outputs_arrived(megakernel::state<Config> &s,
                                                        int stage) {
        return s.semaphores()[1 + 2 * INPUT_PIPELINE_STAGES + stage];
    }

    // Semaphores 10-12: Signal that outputs for stage N are stored (can be reused)
    __device__ static inline kittens::semaphore &outputs_finished(megakernel::state<Config> &s,
                                                         int stage) {
        return s.semaphores()[1 + 2 * INPUT_PIPELINE_STAGES +
                              OUTPUT_PIPELINE_STAGES + stage];
    }

    // ========================================================================
    // MEMORY ACCESSOR FUNCTIONS
    // ========================================================================

    // Get reference to activation vector in shared memory
    // Returns: 2048-element bfloat16 vector
    __device__ static inline kittens::sv_bf<Globals::hidden_dim> &
    get_activations(megakernel::state<Config> &s) {
        return *reinterpret_cast<kittens::sv_bf<Globals::hidden_dim> *>(
            s.pages[get_activation_page(s)].ptr());
    }

    // Get pointer to output scratch space for a stage
    // Returns: uint8_t pointer to 1024-byte region (16 warps × 64 bytes)
    __device__ static inline uint8_t *get_output_start(megakernel::state<Config> &s,
                                                       int stage) {
        return (uint8_t *)s.scratch() + (stage * SCRATCH_BYTES_PER_STAGE);
    }

    // ========================================================================
    // PAGE RELEASE POLICY
    // ========================================================================
    // Determines which pages can be freed after the operation completes.
    // This is called by the controller's page allocator.
    //
    // Strategy:
    //   - Keep activation page (lid 0) - always needed
    //   - Free weight pages based on how many iterations ran
    //   - Different orderings optimize for 1, 2, or 3+ iteration cases

    __device__ static inline int
    release_lid(const Globals &g, typename Config::instruction_t &instruction,
                int &query) {
        parsed_instruction inst{instruction};

        static_assert(INPUT_PIPELINE_STAGES == 3,
                      "INPUT_PIPELINE_STAGES must be 3");

        auto iters = inst.iters;
        auto remainder = iters % INPUT_PIPELINE_STAGES;

        // Special handling for edge cases to optimize page reuse
        //
        // ret_order[query] = lid means:
        //   "Physical page query should release the data from logical page lid"
        //
        // For 13 pages total:
        //   pid 0-12 map to lids based on iteration count

        if (iters == 1) {
            // Only 1 iteration: free stages 1 and 2 (unused) before stage 0
            int ret_order[13] = {5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4};
            return ret_order[query];
        } else if (iters == 2) {
            // Only 2 iterations: free stage 2 (unused) before stage 0
            int ret_order[13] = {9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8};
            return ret_order[query];
        } else if (remainder == 1) {
            // N iterations (N % 3 == 1): last iteration uses stage 0
            int ret_order[13] = {0, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4};
            return ret_order[query];
        } else if (remainder == 2) {
            // N iterations (N % 3 == 2): last iteration uses stage 1
            int ret_order[13] = {0, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8};
            return ret_order[query];
        } else {
            // N iterations (N % 3 == 0): identity mapping
            int ret_order[13] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
            return ret_order[query];
        }
    }

    // ========================================================================
    // SEMAPHORE INITIALIZATION
    // ========================================================================
    // Called by controller to set up all pipeline semaphores

    __device__ static inline int init_semaphores(megakernel::state<Config> &s) {
        // Activation semaphore: expect 1 arrival (loader)
        init_semaphore(activations_arrived(s), 1);

        // Weight semaphores for each input stage
        for (int i = 0; i < INPUT_PIPELINE_STAGES; i++) {
            // weights_arrived: expect 1 arrival (loader completes TMA)
            init_semaphore(weights_arrived(s, i), 1);

            // weights_finished: expect 16 arrivals (all consumer warps done)
            init_semaphore(weights_finished(s, i), Config::NUM_CONSUMER_WARPS);
        }

        // Output semaphores for each output stage
        for (int i = 0; i < OUTPUT_PIPELINE_STAGES; i++) {
            // outputs_arrived: expect 16 arrivals (all consumer warps accumulated)
            init_semaphore(outputs_arrived(s, i), Config::NUM_CONSUMER_WARPS);

            // outputs_finished: expect 1 arrival (storer completes write)
            init_semaphore(outputs_finished(s, i), 1);
        }

        return SEM_COUNT;
    }

    // ========================================================================
    // LOADER WORKER LOOP
    // ========================================================================
    // Streams weight tiles from global memory to shared memory.
    //
    // Pipeline flow:
    //   Iteration 0: Load stage 0 weights
    //   Iteration 1: Load stage 1 weights (while consumers use stage 0)
    //   Iteration 2: Load stage 2 weights (while consumers use stage 1)
    //   Iteration 3: Load stage 0 weights (reuse, while consumers use stage 2)
    //   ...

    __device__ static inline void loader_loop(megakernel::state<Config> &s,
                                              const Globals &g) {
        parsed_instruction inst{s};

        // Calculate how many pages are actually needed
        auto needed_pages =
            1 + min(inst.iters, INPUT_PIPELINE_STAGES) * STAGE_PAGES;

        if (kittens::laneid() == 0) {
            // Only lane 0 does TMA loads (hardware limitation)

            int input_stage = 0;
            for (int iter = 0; iter < inst.iters; iter++) {
                // Wait for this stage's weights to be consumed by previous iteration
                // - First 3 iterations don't need to wait (stages are initially free)
                // - Phase bit alternates to distinguish even/odd cycles through pipeline
                kittens::wait(weights_finished(s, input_stage),
                     (iter % (2 * INPUT_PIPELINE_STAGES)) <
                         INPUT_PIPELINE_STAGES);

                // Set up semaphore to expect weight data
                auto &sem = weights_arrived(s, input_stage);
                kittens::tma::expect_bytes(sem, sizeof(kittens::bf16) * 2048 * 16);

                // Load 4 weight pages for this stage (4 × 16×512 tiles = 16×2048)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    int weight_page = get_weight_page(s, input_stage, i);

                    // First 3 iterations: wait for page to be allocated
                    if (iter < INPUT_PIPELINE_STAGES) {
                        s.wait_page_ready(weight_page);
                    }

                    // Get reference to weight tile in shared memory
                    auto &weight_chunk = reinterpret_cast<kittens::st_bf<16, 512> &>(
                        s.pages[weight_page]);

                    // Timing events for profiling
                    if (iter == 0 && i == 0) {
                        s.record(megakernel::TEVENT_FIRST_LOAD);
                    } else if (iter == inst.iters - 1 && i == 3) {
                        s.record(megakernel::TEVENT_LAST_LOAD);
                    }

                    // Call operation-specific load function
                    // - Different operations load from different weight matrices
                    // - Example: QKV loads from qkv_weights, MLP loads from up_weights
                    pipeline_specifics::load_iter(s, g, inst, iter, i,
                                                  weight_chunk, sem);
                }

                // Advance to next stage (wrap around after 3)
                input_stage = (input_stage + 1) % INPUT_PIPELINE_STAGES;
            }
        } else if (kittens::laneid() >= needed_pages && kittens::laneid() < Config::NUM_PAGES) {
            // Other lanes release unused pages immediately
            // - If we only need 9 pages but have 13 total, release pages 9-12
            auto pid = s.pid(kittens::laneid());
            s.wait_page_ready(pid);
            s.finish_page(pid, Config::NUM_CONSUMER_WARPS);
        }
    }

    // ========================================================================
    // CONSUMER WORKER LOOP
    // ========================================================================
    // Computes partial products: activations × weights → partial outputs
    //
    // Each warp computes a slice of the output:
    //   - 16 warps total, 4 warps per weight page
    //   - Each warp: 128 columns × 16 rows → 16 output elements
    //
    // Template parameter:
    //   rv_t: Register vector type for activations (e.g., rv_fl<2048>)

    template <typename rv_t>
    __device__ static inline void
    consumer_loop(megakernel::state<Config> &s, const Globals &g, rv_t &activations_vec) {
        parsed_instruction inst{s};

        // Sanity check: 16 warps / 4 pages = 4 warps per page
        static_assert(Config::NUM_CONSUMER_WARPS % STAGE_PAGES == 0,
                      "NUM_CONSUMER_WARPS must be divisible by STAGE_PAGES");
        constexpr int WARPS_PER_PAGE = Config::NUM_CONSUMER_WARPS / STAGE_PAGES;

        // Determine which weight page this warp uses
        // - Warps 0-3: page 0, Warps 4-7: page 1, etc.
        int page_index = kittens::warpid() / WARPS_PER_PAGE;

        int input_stage = 0, output_stage = 0;
        for (int i = 0; i < inst.iters; i++) {
            // Get physical page for this iteration's weights
            int weight_page = get_weight_page(s, input_stage, page_index);

            // Wait for weights to be loaded
            // - Phase bit ensures we wait for the correct cycle
            kittens::wait(weights_arrived(s, input_stage),
                 (i % (2 * INPUT_PIPELINE_STAGES)) >= INPUT_PIPELINE_STAGES);

            // Wait for output scratch space to be available
            kittens::wait(outputs_finished(s, output_stage),
                 (i % (2 * OUTPUT_PIPELINE_STAGES)) < OUTPUT_PIPELINE_STAGES);

            // Get this warp's slice of the weight tile
            // - Each page is divided among WARPS_PER_PAGE warps
            // - Warp gets 16 rows × 128 columns (REDUCTION_DIM_PER_WARP)
            kittens::st_bf<16, REDUCTION_DIM_PER_WARP> &weights =
                reinterpret_cast<kittens::st_bf<16, REDUCTION_DIM_PER_WARP> *>(
                    s.pages[weight_page].ptr())[kittens::warpid() % WARPS_PER_PAGE];

            // Get this warp's output location in scratch space
            kittens::sv_fl<16> &out_smem = *reinterpret_cast<kittens::sv_fl<16> *>(
                get_output_start(s, output_stage) +
                (kittens::warpid() * SCRATCH_BYTES_PER_WARP));

            // Timing events
            if (i == 0) {
                s.record(megakernel::TEVENT_FIRST_USE);
            } else if (i == inst.iters - 1) {
                s.record(megakernel::TEVENT_LAST_USE);
            }

            // Perform matrix-vector multiply: out = weights × activations
            // - matvec() is defined in utils.cuh
            // - Uses tensor cores (MMA) for efficient computation
            matvec(out_smem, weights, activations_vec);

            // Synchronize and signal completion
            kittens::warp::sync();
            kittens::warp::arrive(outputs_arrived(s, output_stage));  // Output ready
            kittens::warp::arrive(weights_finished(s, input_stage));  // Weights consumed

            // Release weight pages in final iterations
            // - Once we're in the last 3 iterations, we can free earlier stages
            if (i >= inst.iters - INPUT_PIPELINE_STAGES) {
#pragma unroll
                for (int j = 0; j < STAGE_PAGES; j++) {
                    s.warp_finish_page(get_weight_page(s, input_stage, j), 1);
                }
            }

            // Advance to next stages
            input_stage = (input_stage + 1) % INPUT_PIPELINE_STAGES;
            output_stage = (output_stage + 1) % OUTPUT_PIPELINE_STAGES;
        }
    }

    // ========================================================================
    // STORER WORKER LOOP
    // ========================================================================
    // Reduces partial outputs and stores final results to global memory.
    //
    // Template parameter:
    //   iter_scale: How many iterations per store (default 1)
    //     - Set to 2 for operations that produce 2 outputs per iteration

    template <int iter_scale = 1>
    __device__ static inline void storer_loop(megakernel::state<Config> &s,
                                              const Globals &g) {
        parsed_instruction inst{s};

        int output_stage = 0;
        for (int i = 0; i < inst.iters; i++) {
            auto &sem = outputs_arrived(s, output_stage);
            auto bit =
                (i % (2 * OUTPUT_PIPELINE_STAGES)) >= OUTPUT_PIPELINE_STAGES;

            // Wait for all consumer warps to accumulate their outputs
            kittens::wait(sem, bit);

            // Timing events
            if (i == 0) {
                s.record(megakernel::TEVENT_FIRST_STORE);
            } else if (i == inst.iters - 1) {
                s.record(megakernel::TEVENT_LAST_STORE);
            }

            // Call operation-specific store function
            // - Reduces across warps and writes to global memory
            // - Different operations store to different locations
            pipeline_specifics::store(s, g, inst, i, output_stage);

            // Signal that output stage is done
            // - iter_scale allows batching arrivals (e.g., for paired outputs)
            if ((i + 1) % iter_scale == 0) {
                for (int j = 0; j < iter_scale; j++) {
                    auto stage_to_arrive = (i - j) % OUTPUT_PIPELINE_STAGES;
                    kittens::warp::arrive(outputs_finished(s, stage_to_arrive));
                }
            }
            output_stage = (output_stage + 1) % OUTPUT_PIPELINE_STAGES;
        }
    }
};

// ============================================================================
// RMS NORMALIZATION + MATRIX-VECTOR PIPELINE
// ============================================================================
// Extends matvec_pipeline to include RMS normalization before the matrix-vector
// product. This fusion is critical for performance - loading activations,
// normalizing them, and multiplying in one operation avoids extra memory traffic.
//
// Additional template parameters:
//   ActPtr: Pointer to member in Globals for activations (e.g., &Globals::hidden_states)
//   RmsPtr: Pointer to member in Globals for RMS weights (e.g., &Globals::attn_norm_weights)
//
// Memory layout changes:
//   - Page 0 now holds BOTH activations AND RMS scale weights
//   - Activations: bytes 0-4095 (2048 × bf16)
//   - RMS weights: bytes 4096-8191 (2048 × bf16)

template <typename Config, typename Globals, typename parsed_instruction,
          typename pipeline_specifics, auto ActPtr, auto RmsPtr>
struct rms_matvec_pipeline
    : public matvec_pipeline<Config, Globals, parsed_instruction,
                             pipeline_specifics> {
    using pipeline = matvec_pipeline<Config, Globals, parsed_instruction,
                                     pipeline_specifics>;

    static constexpr int REDUCTION_DIM_PER_WARP =
        Globals::hidden_dim / Config::NUM_CONSUMER_WARPS;

    // One extra semaphore for RMS scale weights
    static constexpr int SEM_COUNT = 1 + pipeline::SEM_COUNT;

    // ========================================================================
    // RMS-SPECIFIC SEMAPHORE
    // ========================================================================

    __device__ static inline kittens::semaphore &rms_scale_arrived(megakernel::state<Config> &s) {
        return s.semaphores()[pipeline::SEM_COUNT];
    }

    // ========================================================================
    // RMS SCALE ACCESSOR
    // ========================================================================
    // Gets RMS normalization weights from activation page.
    // These are stored after the activations in the same page.

    __device__ static inline kittens::sv_bf<Globals::hidden_dim> &
    get_rms_scale(megakernel::state<Config> &s) {
        return *reinterpret_cast<kittens::sv_bf<Globals::hidden_dim> *>(
            s.pages[get_activation_page(s)].ptr(
                sizeof(kittens::sv_bf<Globals::hidden_dim>)));
    }

    // ========================================================================
    // SEMAPHORE INITIALIZATION
    // ========================================================================

    __device__ static inline int init_semaphores(megakernel::state<Config> &s) {
        pipeline::init_semaphores(s);
        init_semaphore(rms_scale_arrived(s), 1);
        return SEM_COUNT;
    }

    // ========================================================================
    // LOADER LOOP (EXTENDED)
    // ========================================================================
    // Loads both RMS scale weights and regular weights.

    __device__ static inline void loader_loop(megakernel::state<Config> &s,
                                              const Globals &g, int layer_idx) {
        if (kittens::laneid() == 0) {
            int activation_page = get_activation_page(s);
            s.wait_page_ready(activation_page);

            // Load RMS normalization weights
            auto &rms_scale = get_rms_scale(s);
            auto &sem = rms_scale_arrived(s);

            kittens::tma::expect(sem, rms_scale);
            kittens::tma::load_async<kittens::cache_policy::EVICT_LAST>(
                rms_scale, g.*RmsPtr, {layer_idx, 0}, sem);
        }

        // Call base class loader for weight matrices
        pipeline::loader_loop(s, g);
    }

    // ========================================================================
    // LAUNCHER LOOP
    // ========================================================================

    __device__ static inline void launcher_loop(megakernel::state<Config> &s,
                                                const Globals &g) {
        if (kittens::laneid() == 0) {
#ifdef KITTENS_BLACKWELL
            // Blackwell: manage tensor memory
            s.wait_tensor_ready();
            arrive(s.tensor_finished, Config::NUM_CONSUMER_WARPS);
#endif
        }
    }

    // ========================================================================
    // CONSUMER LOOP (WITH RMS NORMALIZATION)
    // ========================================================================
    // Performs RMS normalization before matrix-vector multiply.
    //
    // Algorithm:
    //   1. Load activations from global memory
    //   2. Compute RMS: sqrt(mean(x²) + eps)
    //   3. Normalize: x_norm = x / RMS
    //   4. Apply learned scale: x_scaled = x_norm * rms_scale
    //   5. Matrix multiply: output = weights × x_scaled

    __device__ static inline void consumer_loop(megakernel::state<Config> &s,
                                                const Globals &g) {
        // Get this warp's slice of RMS scale and activations
        using sv_t = kittens::sv_bf<REDUCTION_DIM_PER_WARP>;
        auto &rms_scale_smem =
            reinterpret_cast<sv_t *>(&get_rms_scale(s))[kittens::warpid()];
        auto &activations_smem =
            reinterpret_cast<sv_t *>(&get_activations(s))[kittens::warpid()];

        // Warp 0, lane 0: Load activations from global memory
        if (kittens::laneid() == 0 && kittens::warpid() == 0) {
            parsed_instruction inst{s};

            int activation_page = get_activation_page(s);
            s.wait_page_ready(activation_page);

            // Wait for previous operation to finish writing activations
            s.record(megakernel::TEVENT_AT_GMEM_WAIT);
            pipeline_specifics::gmem_wait(g, s);
            s.record(megakernel::TEVENT_DONE_GMEM_WAIT);
        }

        // All warps sync before loading activations
        kittens::group<Config::NUM_CONSUMER_WARPS>::sync(3);

        // Each warp loads its slice of activations
        kittens::warp::load(activations_smem, g.*ActPtr, {kittens::warpid()});

        auto activation_page = get_activation_page(s);

        // Wait for RMS scale weights to be loaded
        kittens::wait(rms_scale_arrived(s), 0);

        // Perform RMS normalization (defined in utils.cuh)
        // - Computes normalized and scaled activations
        // - Returns register vector ready for matrix multiply
        auto activations_vec = rms_norm<Config>(
            rms_scale_smem, activations_smem, g.rms_norm_eps,
            pipeline::get_output_start(s, pipeline::OUTPUT_PIPELINE_STAGES));

        // Release activation page (RMS norm is done)
        kittens::warp::sync();
        s.warp_finish_page(activation_page, 1);

        // Call base class consumer loop with normalized activations
        pipeline::consumer_loop(s, g, activations_vec);
    }
};

// ============================================================================
// USAGE EXAMPLE
// ============================================================================
//
// To use matvec_pipeline in your operation:
//
// 1. Define parsed_instruction struct:
//    struct parsed_instruction {
//        int layer_idx, iters;
//        int *block_idxs;
//        __device__ parsed_instruction(instruction_t &inst) {
//            layer_idx = inst[1];
//            iters = inst[2];
//            block_idxs = inst + 3;
//        }
//    };
//
// 2. Define pipeline_specifics struct:
//    struct pipeline_specifics {
//        static __device__ void gmem_wait(const Globals &g, state<Config> &s) {
//            // Wait for previous operation to write activations
//            while (atomic_flag_not_ready(...)) __nanosleep(...);
//        }
//
//        static __device__ void load_iter(...) {
//            // Load one weight chunk via TMA
//            tma::load_async(weight_chunk, g.my_weights, {layer, block, col}, sem);
//        }
//
//        static __device__ void store(...) {
//            // Reduce across warps and store result
//            matvec_reduce<...>(scratch, output_vec);
//            tma::store_async(g.output, output_vec, {block_idx});
//        }
//    };
//
// 3. Instantiate pipeline:
//    using pipeline = rms_matvec_pipeline<
//        Config, Globals, parsed_instruction, pipeline_specifics,
//        &Globals::hidden_states, &Globals::attn_norm_weights>;
//
// 4. Use in worker methods:
//    struct loader {
//        static __device__ void run(const Globals &g, state<Config> &s) {
//            parsed_instruction inst{s};
//            pipeline::loader_loop(s, g, inst.layer_idx);
//        }
//    };
//
// ============================================================================

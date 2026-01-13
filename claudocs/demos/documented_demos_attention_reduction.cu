// ============================================================================
// ATTENTION REDUCTION - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file implements Operation 3 of the LLaMA forward pass:
//   Reduce partial attention results from distributed computation
//
// ALGORITHM:
//   For each Q head:
//     1. Load all partial LSE values (log-sum-exp)
//     2. For each partial:
//        a. Load partial attention output O_i
//        b. Combine with accumulated output using LSE-based rescaling
//        c. Update accumulated LSE
//     3. Store final combined attention output
//
// PURPOSE:
//   When attention_partial (operation 2) splits sequence processing across
//   multiple SMs, this operation combines the partial results into the final
//   attention output. Uses numerically stable LSE-based reduction.
//
// WHY LSE-BASED REDUCTION?
//   Standard softmax: softmax(x) = exp(x) / sum(exp(x))
//
//   Problem: Combining partial softmax results naïvely doesn't work:
//     softmax([x, y]) ≠ [softmax(x), softmax(y)]
//
//   Solution: Track log-sum-exp (LSE) alongside partial outputs:
//     LSE = log(sum(exp(x_i)))
//
//   Combining rule:
//     Given two partials with outputs O1, O2 and LSE values l1, l2:
//
//     max_lse = max(l1, l2)
//     w1 = exp(l1 - max_lse) / (exp(l1 - max_lse) + exp(l2 - max_lse))
//     w2 = exp(l2 - max_lse) / (exp(l1 - max_lse) + exp(l2 - max_lse))
//
//     O_combined = w1 * O1 + w2 * O2
//     LSE_combined = max_lse + log(exp(l1 - max_lse) + exp(l2 - max_lse))
//
//   This generalizes to N partials through sequential reduction.
//
// WHEN IS THIS OPERATION USED?
//   - Short sequences (< 1024 tokens): skip_attn_reduction=true, not used
//   - Long sequences (≥ 1024 tokens): Distributed across SMs, reduction needed
//
//   Example: seq_len=2048, 4 partials
//     Partial 0: Processes tokens 0-511
//     Partial 1: Processes tokens 512-1023
//     Partial 2: Processes tokens 1024-1535
//     Partial 3: Processes tokens 1536-2047
//
//     Reduction: Combines all 4 partials → final output
//
// MEMORY LAYOUT:
//   Uses 1 page (16KB) for all 4 Q heads:
//
//   Per head:
//     - L_partial: MAX_PARTIALS float values (LSE from each partial)
//     - O_partial[2]: 2-stage pipeline for partial outputs (64 floats each)
//     - O_final: Final combined output (64 bf16 values)
//
//   Total per head: ~1KB
//   Total for 4 heads: ~4KB (well within 16KB page)
//
// PIPELINING:
//   2-stage pipeline for loading partial outputs:
//     - While computing with partial i, load partial i+1
//     - Hides memory latency behind computation
//
// ============================================================================

#include "llama.cuh"
#include <limits>

using namespace kittens;
using namespace megakernel;

using globals = llama_1b_globals;

// ============================================================================
// CONFIGURATION CONSTANTS
// ============================================================================
// Number of Q heads processed per instruction (GQA_RATIO = 4)
constexpr int Q_HEADS_PER_INSTRUCTION = 4;

// Maximum number of partials = number of SMs
// (Each SM can process one partial)
constexpr int MAX_ATTN_PARTIALS = globals::sm_count;

// Rounded up to nearest multiple of 16 for alignment
constexpr int ROUNDED_MAX_ATTN_PARTIALS = ((MAX_ATTN_PARTIALS + 15) / 16) * 16;

// ============================================================================
// TYPE DEFINITIONS
// ============================================================================
// LSE partial vector: One float per partial
using l_partial_sv = kittens::sv_fl<ROUNDED_MAX_ATTN_PARTIALS>;

// Partial output vector: 64 floats (head_dim)
using o_sv = kittens::sv_fl<globals::head_dim>;
using o_rv = kittens::rv_fl<globals::head_dim>;

// Final output vector: 64 bf16 values
using o_final_sv = kittens::sv_bf<globals::head_dim>;

// ============================================================================
// ATTENTION REDUCTION OPERATION
// ============================================================================
template <typename Config, typename Globals> struct attention_reduction {
    static constexpr int opcode = OPCODE_AttentionReduction;  // Opcode 3
    static constexpr int prev_opcode = OPCODE_PartialAttention;  // Opcode 2

    // 2-stage pipeline for loading partial outputs
    static constexpr int NUM_STAGES = 2;
    static_assert(NUM_STAGES <= 2,
                  "Reduction NUM_STAGES must be less than or equal to 2");

    // ========================================================================
    // INSTRUCTION PARSER
    // ========================================================================
    // Instruction format:
    //   instruction[0] = opcode (3)
    //   instruction[1] = layer_idx (0-15)
    //   instruction[2] = q_head_start_idx (which group of 4 Q heads)
    //   instruction[3] = num_partials (how many partials to reduce)
    //   instruction[4] = is_terminal (not used)
    //   instruction[5] = reduction_list_length (same as num_partials)
    //   instruction[6+] = reduction_list (which partial indices to reduce)
    //
    // reduction_list specifies the order to reduce partials
    // Example: [2, 0, 3, 1] reduces in that order

    struct parsed_instruction {
        int layer_idx;
        int q_head_start_idx;      // 0, 4, 8, 12, 16, 20, 24, 28
        int num_partials;          // Number of partials to reduce
        int is_terminal;           // Not used
        int reduction_list_length; // Same as num_partials
        int reduction_list[ROUNDED_MAX_ATTN_PARTIALS];  // Partial indices

        __device__ inline parsed_instruction(megakernel::state<Config> &s) {
            layer_idx = s.instruction()[1];
            q_head_start_idx = s.instruction()[2];
            num_partials = s.instruction()[3];
            is_terminal = s.instruction()[4];  // not used
            reduction_list_length = s.instruction()[5];

            // Load reduction list (which partials to reduce)
#pragma unroll
            for (int k = 0; k < MAX_ATTN_PARTIALS; ++k) {
                if (k < reduction_list_length) {
                    reduction_list[k] = s.instruction()[6 + k];
                }
            }
        }
    };

    // ========================================================================
    // SEMAPHORE INDEX CALCULATIONS
    // ========================================================================
    // Semaphores coordinate data movement for 4 Q heads × 2 stages
    //
    // Layout:
    //   - O_partial semaphores: [head][stage][arrived/finished]
    //   - L_partial semaphores: [head][arrived/finished]
    //   - Final_O semaphores: [head]
    //
    // Total: 4 heads × (2 stages × 2 + 2 + 1) = 4 × 7 = 28 semaphores

    __device__ static constexpr int
    O_partial_sem_idx(int q_head_local_idx, int stage, bool is_finished) {
        return q_head_local_idx * (NUM_STAGES * 2) + stage * 2 +
               (is_finished ? 1 : 0);
    }
    __device__ static constexpr int L_partial_sem_idx(int q_head_local_idx,
                                                      bool is_finished) {
        return (Q_HEADS_PER_INSTRUCTION * NUM_STAGES * 2) +
               q_head_local_idx * 2 + (is_finished ? 1 : 0);
    }
    __device__ static constexpr int
    Final_O_ready_sem_idx(int q_head_local_idx) {
        return (Q_HEADS_PER_INSTRUCTION * NUM_STAGES * 2) +
               (Q_HEADS_PER_INSTRUCTION * 2) + q_head_local_idx;
    }

    // ========================================================================
    // SEMAPHORE ACCESSORS
    // ========================================================================
    __device__ static inline kittens::semaphore &
    O_partial_arrived(megakernel::state<config> &s, int q_head_local_idx, int stage) {
        return s
            .semaphores()[O_partial_sem_idx(q_head_local_idx, stage, false)];
    }
    __device__ static inline kittens::semaphore &
    O_partial_finished(megakernel::state<config> &s, int q_head_local_idx, int stage) {
        return s.semaphores()[O_partial_sem_idx(q_head_local_idx, stage, true)];
    }
    __device__ static inline kittens::semaphore &
    L_partial_all_arrived(megakernel::state<config> &s, int q_head_local_idx) {
        return s.semaphores()[L_partial_sem_idx(q_head_local_idx, false)];
    }
    __device__ static inline kittens::semaphore &
    L_partial_all_finished(megakernel::state<config> &s, int q_head_local_idx) {
        return s.semaphores()[L_partial_sem_idx(q_head_local_idx, true)];
    }
    __device__ static inline kittens::semaphore &final_O_ready(megakernel::state<config> &s,
                                                      int q_head_local_idx) {
        return s.semaphores()[Final_O_ready_sem_idx(q_head_local_idx)];
    }

    // ========================================================================
    // PAGE MANAGEMENT
    // ========================================================================
    // Use only the first page for all shared memory needs
    static constexpr int SHARED_DATA_PAGE = 0;

    __device__ static inline void wait_shared_page(megakernel::state<Config> &s) {
        if (kittens::warp::laneid() == 0) {
            s.wait_page_ready(s.pid(SHARED_DATA_PAGE));
        }
    }
    __device__ static inline void finish_shared_page(megakernel::state<Config> &s) {
        if (kittens::warp::laneid() == 0) {
            s.finish_page(s.pid(SHARED_DATA_PAGE), Config::NUM_CONSUMER_WARPS);
        }
    }

    // ========================================================================
    // SHARED MEMORY LAYOUT
    // ========================================================================
    // Single page layout for 4 Q heads:
    //
    // Head 0:
    //   - L_partial_sv: LSE values from all partials
    //   - O_partial_sv[0]: Stage 0 partial output
    //   - O_partial_sv[1]: Stage 1 partial output
    //   - O_final_sv: Final combined output
    //
    // Head 1: (same structure)
    // Head 2: (same structure)
    // Head 3: (same structure)

    // Size per head
    static constexpr size_t size_per_head =
        sizeof(l_partial_sv) + NUM_STAGES * sizeof(o_sv) + sizeof(o_final_sv);

    // Total size for 4 heads
    static constexpr size_t total_smem_needed =
        Q_HEADS_PER_INSTRUCTION * size_per_head;

    // Verify fits in page
    static_assert(total_smem_needed <= config::PAGE_SIZE,
                  "Required shared memory exceeds configured page size.");

    // ========================================================================
    // SHARED MEMORY ACCESSORS
    // ========================================================================
    __device__ static inline l_partial_sv &
    get_L_partial_smem(megakernel::state<config> &s, int q_head_local_idx) {
        int pid = s.pid(SHARED_DATA_PAGE);
        char *page_base_ptr = reinterpret_cast<char *>(s.pages[pid].data);
        char *head_base_ptr = page_base_ptr + q_head_local_idx * size_per_head;
        return *reinterpret_cast<l_partial_sv *>(head_base_ptr);
    }

    __device__ static inline o_sv &
    get_O_partial_smem(megakernel::state<config> &s, int q_head_local_idx, int stage) {
        int pid = s.pid(SHARED_DATA_PAGE);
        char *page_base_ptr = reinterpret_cast<char *>(s.pages[pid].data);
        char *head_base_ptr = page_base_ptr + q_head_local_idx * size_per_head;
        size_t offset = sizeof(l_partial_sv) + stage * sizeof(o_sv);
        return *reinterpret_cast<o_sv *>(head_base_ptr + offset);
    }

    __device__ static inline o_final_sv &
    get_O_final_smem(megakernel::state<config> &s, int q_head_local_idx) {
        int pid = s.pid(SHARED_DATA_PAGE);
        char *page_base_ptr = reinterpret_cast<char *>(s.pages[pid].data);
        char *head_base_ptr = page_base_ptr + q_head_local_idx * size_per_head;
        size_t offset = sizeof(l_partial_sv) + NUM_STAGES * sizeof(o_sv);
        return *reinterpret_cast<o_final_sv *>(head_base_ptr + offset);
    }

    // ========================================================================
    // CONTROLLER METHODS
    // ========================================================================
    struct controller {
        // Page allocation order: prioritize pages 1-12, then page 0
        static __device__ int
        release_lid(const Globals &g,
                    typename Config::instruction_t &instruction, int &query) {
            int ret_order[13] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0};
            return ret_order[query];
        }

        static __device__ int init_semaphores(const Globals &g,
                                              megakernel::state<Config> &s) {
            // Initialize semaphores for all 4 Q heads
            for (int q_head = 0; q_head < Q_HEADS_PER_INSTRUCTION; ++q_head) {
                // O_partial semaphores for 2 stages
                for (int stage = 0; stage < NUM_STAGES; stage++) {
                    init_semaphore(O_partial_arrived(s, q_head, stage), 0, 1);
                    init_semaphore(O_partial_finished(s, q_head, stage), 0, 1);
                }
                // L_partial semaphores (one per head)
                init_semaphore(L_partial_all_arrived(s, q_head), 0, 1);
                init_semaphore(L_partial_all_finished(s, q_head), 0, 1);

                // Final output ready semaphore
                init_semaphore(final_O_ready(s, q_head), 0, 1);
            }
            // Return total semaphore count:
            // 4 heads × ((2 stages × 2) + 2 + 1) = 4 × 7 = 28
            return 4 * ((NUM_STAGES * 2) + 3);
        }
    };

    // ========================================================================
    // LOADER WORKER
    // ========================================================================
    // Loader waits for page allocation, releases unused pages
    struct loader {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            auto laneid = kittens::warp::laneid();

            if (laneid == 0) {
                // Lane 0 waits for the shared data page
                wait_shared_page(s);
            } else if (laneid < Config::NUM_PAGES) {
                // Other lanes release unused pages
                s.wait_page_ready(s.pid(laneid));
                s.finish_page(s.pid(laneid), Config::NUM_CONSUMER_WARPS);
            }
            kittens::warp::sync();  // Ensure lane 0 finished waiting
        }
    };

    // ========================================================================
    // LAUNCHER WORKER
    // ========================================================================
    // Launcher loads LSE values and partial outputs from global memory
    struct launcher {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            if (kittens::warp::laneid() == 0) {
#ifdef KITTENS_BLACKWELL
                // Blackwell: Wait for tensor memory readiness
                s.wait_tensor_ready();
                arrive(s.tensor_finished, Config::NUM_CONSUMER_WARPS);
#endif

                parsed_instruction inst{s};

                // ============================================================
                // WAIT FOR ALL PARTIALS TO COMPLETE
                // ============================================================
                // Wait for attention_partial to finish for all 4 Q heads
                s.record(megakernel::TEVENT_AT_GMEM_WAIT);
                while (*(volatile int *)&g.Bar[{inst.layer_idx, prev_opcode - 1,
                                                inst.q_head_start_idx + 0}] <
                           inst.num_partials ||
                       *(volatile int *)&g.Bar[{inst.layer_idx, prev_opcode - 1,
                                                inst.q_head_start_idx + 1}] <
                           inst.num_partials ||
                       *(volatile int *)&g.Bar[{inst.layer_idx, prev_opcode - 1,
                                                inst.q_head_start_idx + 2}] <
                           inst.num_partials ||
                       *(volatile int *)&g.Bar[{inst.layer_idx, prev_opcode - 1,
                                                inst.q_head_start_idx + 3}] <
                           inst.num_partials) {
                    __nanosleep(Config::GMEM_SPIN_LOOP_SLEEP_NANOS);
                }
                s.record(megakernel::TEVENT_DONE_GMEM_WAIT);

                // ============================================================
                // LOAD LSE VALUES FOR ALL HEADS
                // ============================================================
                // Load all LSE values at once (one vector per head)
                // LSE intermediates layout: [batch, seq, head, partial]
                for (int i = 0; i < 4; ++i) {
                    l_partial_sv &L_smem = get_L_partial_smem(s, i);
                    kittens::tma::expect(L_partial_all_arrived(s, i), L_smem);
                    kittens::tma::load_async<cache_policy::EVICT_FIRST>(
                        L_smem, g.attn_lse_intermediates,
                        {0, 0, inst.q_head_start_idx + i, 0},
                        L_partial_all_arrived(s, i));
                }

                // ============================================================
                // LOAD PARTIAL OUTPUTS IN PIPELINE
                // ============================================================
                // 2-stage pipeline: load partial i+1 while computing partial i
                for (int i = 0; i < inst.num_partials; ++i) {
                    int stage = i % NUM_STAGES;
                    int cur_partial_idx = inst.reduction_list[i];

                    // Load partial output for all 4 heads
                    for (int j = 0; j < 4; ++j) {
                        o_sv &O_smem = get_O_partial_smem(s, j, stage);

                        // Wait for consumer to finish with this stage
                        // (if we've looped around in the 2-stage rotation)
                        if (i >= NUM_STAGES) {
                            int prev_phase = (i / NUM_STAGES - 1) % 2;
                            kittens::wait(O_partial_finished(s, j, stage), prev_phase);
                        }

                        // Load partial output from intermediate buffer
                        // Layout: [batch, head, partial, dim]
                        kittens::tma::expect(O_partial_arrived(s, j, stage), O_smem);
                        kittens::tma::load_async<cache_policy::EVICT_FIRST>(
                            O_smem, g.attn_out_intermediates,
                            {0, inst.q_head_start_idx + j, cur_partial_idx, 0},
                            O_partial_arrived(s, j, stage));
                    }
                }
            }
        }
    };

    // ========================================================================
    // CONSUMER WORKER
    // ========================================================================
    // Consumer performs LSE-based reduction for one Q head per warp
    struct consumer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {

            // Each of the first 4 warps handles one Q head
            if (kittens::warpid() < Q_HEADS_PER_INSTRUCTION) {

                parsed_instruction inst{s};
                int q_head_local_idx = kittens::warpid();  // 0, 1, 2, or 3

                // ============================================================
                // INITIALIZE ACCUMULATORS
                // ============================================================
                o_rv accumulated_out;        // Accumulated attention output
                float accumulated_lse = -INFINITY;  // Accumulated LSE

                o_rv current_out;            // Current partial output
                float current_lse;           // Current partial LSE

                kittens::warp::zero(accumulated_out);

                // ============================================================
                // WAIT FOR LSE VALUES
                // ============================================================
                kittens::warp::wait(L_partial_all_arrived(s, q_head_local_idx), 0);
                if (kittens::laneid() == 0)
                    s.record(megakernel::TEVENT_CONSUMER_START + 16 + kittens::warpid());
                l_partial_sv &L_smem = get_L_partial_smem(s, q_head_local_idx);

                // ============================================================
                // REDUCTION LOOP: COMBINE ALL PARTIALS
                // ============================================================
                // LSE-based reduction algorithm:
                //   For each partial i:
                //     1. Load LSE_i and O_i
                //     2. Compute weights based on LSE values
                //     3. Combine: O_acc = w_acc * O_acc + w_i * O_i
                //     4. Update: LSE_acc = log(exp(LSE_acc) + exp(LSE_i))

                for (int i = 0; i < inst.num_partials; ++i) {
                    int stage = i % NUM_STAGES;

                    // Wait for partial output to arrive
                    kittens::warp::wait(O_partial_arrived(s, q_head_local_idx, stage),
                               (i / NUM_STAGES) % 2);

                    o_sv &O_smem =
                        get_O_partial_smem(s, q_head_local_idx, stage);

                    // ========================================================
                    // STEP 1: LOAD CURRENT PARTIAL LSE AND OUTPUT
                    // ========================================================
                    int cur_partial_idx = inst.reduction_list[i];

                    // Load LSE value for this partial
                    uint32_t src_ptr_L =
                        static_cast<uint32_t>(__cvta_generic_to_shared(
                            &L_smem.data[cur_partial_idx]));
                    move<float>::lds(current_lse, src_ptr_L);

                    // Load output vector for this partial
                    kittens::warp::load(current_out, O_smem);

                    // ========================================================
                    // STEP 2: COMPUTE MAXIMUM LSE
                    // ========================================================
                    // For numerical stability, use max LSE
                    float max_lse = max(accumulated_lse, current_lse);

                    // ========================================================
                    // STEP 3: COMPUTE UNNORMALIZED WEIGHTS
                    // ========================================================
                    // w_acc = exp(LSE_acc - max_lse)
                    // w_cur = exp(LSE_cur - max_lse)
                    float accumulated_exp = exp2f(accumulated_lse - max_lse);
                    float current_exp = exp2f(current_lse - max_lse);

                    // ========================================================
                    // STEP 4: NORMALIZE WEIGHTS
                    // ========================================================
                    // Total weight
                    float new_denom = accumulated_exp + current_exp;

                    // Normalized weights
                    float accumulated_scale = accumulated_exp / new_denom;
                    float current_scale = current_exp / new_denom;

                    // ========================================================
                    // STEP 5: COMBINE OUTPUTS
                    // ========================================================
                    // O_combined = w_acc * O_acc + w_cur * O_cur
                    kittens::warp::mul(accumulated_out, accumulated_out,
                              accumulated_scale);
                    kittens::warp::mul(current_out, current_out, current_scale);
                    kittens::warp::add(accumulated_out, accumulated_out, current_out);

                    // ========================================================
                    // STEP 6: UPDATE ACCUMULATED LSE
                    // ========================================================
                    // LSE_combined = max_lse + log(exp(LSE_acc - max_lse) + exp(LSE_cur - max_lse))
                    //              = max_lse + log(new_denom)
                    accumulated_lse = max_lse + log2f(new_denom);

                    // Signal that we're done with this stage
                    kittens::warp::arrive(
                        O_partial_finished(s, q_head_local_idx, stage));
                }

                // ============================================================
                // FINALIZE AND STORE RESULT
                // ============================================================
                kittens::warp::arrive(L_partial_all_finished(s, q_head_local_idx));

                // Store final combined output to shared memory
                o_final_sv &O_final_smem =
                    get_O_final_smem(s, q_head_local_idx);
                kittens::warp::store(O_final_smem, accumulated_out);
                kittens::warp::sync();

                // Signal that final output is ready
                kittens::warp::arrive(final_O_ready(s, q_head_local_idx));
            }
        }
    };

    // ========================================================================
    // STORER WORKER
    // ========================================================================
    // Storer writes final combined attention output to global memory
    struct storer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            parsed_instruction inst{s};

            // First 4 threads write the 4 Q head outputs
            if (kittens::warp::laneid() < Q_HEADS_PER_INSTRUCTION) {
                int q_head_local_idx = kittens::warp::laneid();

                // ============================================================
                // WAIT FOR FINAL OUTPUT AND STORE
                // ============================================================
                o_final_sv &O_final_smem =
                    get_O_final_smem(s, q_head_local_idx);
                kittens::wait(final_O_ready(s, q_head_local_idx), 0);

                if (kittens::warp::laneid() == 0) {
                    s.record(megakernel::TEVENT_OUTPUT_READY);
                }

                // Store final attention output to global memory
                // Layout: [batch, seq, head, dim]
                kittens::tma::store_async<cache_policy::NORMAL>(
                    g.attn_out, O_final_smem,
                    {0, 0, 0, inst.q_head_start_idx + q_head_local_idx});
                kittens::tma::store_async_wait();
            }

            // ================================================================
            // FINISH PAGE AND UPDATE BARRIER
            // ================================================================
            finish_shared_page(s);

            kittens::warp::sync();
            if (kittens::warp::laneid() == 0) {
                s.record(megakernel::TEVENT_AT_GMEM_STORE);

                // Signal next operation (o_proj) that attention is complete
                // Add 4 because we completed 4 Q heads
                atomicAdd(&g.Bar[{inst.layer_idx, opcode - 1, 0}],
                          Q_HEADS_PER_INSTRUCTION);
                s.record(megakernel::TEVENT_DONE_GMEM_STORE);
            }
        }
    };
};

// ============================================================================
// USAGE IN LLAMA FORWARD PASS
// ============================================================================
//
// Operation 3: Attention reduction (only when needed)
//
//   For each layer:
//     1. rms_qkv_rope_append: Compute Q, K, V
//     2. attention_partial: Compute partial attention (possibly distributed)
//     3. attention_reduction ← This operation ★
//        - IF skip_attn_reduction=false (long sequences):
//          - Load partial outputs and LSE values
//          - Combine using LSE-based reduction
//          - Store final attention output
//        - ELSE (short sequences):
//          - Skipped, attention_partial writes directly to attn_out
//     4. o_proj: Project attention output
//
// Typical usage:
//   - seq_len < 1024: skip_attn_reduction=true (not used)
//   - seq_len ≥ 1024: distributed attention (reduction needed)
//
// ============================================================================
// LSE-BASED REDUCTION MATHEMATICS
// ============================================================================
//
// Problem: Combine partial softmax results
//
// Given:
//   Partial 1: O1 = softmax(S1) @ V1, LSE1 = log(sum(exp(S1)))
//   Partial 2: O2 = softmax(S2) @ V2, LSE2 = log(sum(exp(S2)))
//
// Want: O_combined = softmax([S1, S2]) @ [V1, V2]
//
// Solution:
//   Let:
//     max_lse = max(LSE1, LSE2)
//     w1 = exp(LSE1 - max_lse)
//     w2 = exp(LSE2 - max_lse)
//     total = w1 + w2
//
//   Then:
//     O_combined = (w1/total) * O1 + (w2/total) * O2
//     LSE_combined = max_lse + log(total)
//
// Why this works:
//   Softmax property: softmax(x + c) = softmax(x)
//
//   exp(S1) / sum(exp(S1)) = exp(S1 - LSE1)
//   exp(S2) / sum(exp(S2)) = exp(S2 - LSE2)
//
//   Combined softmax:
//     exp(S1) / (sum(exp(S1)) + sum(exp(S2)))
//   = exp(S1) / (exp(LSE1) + exp(LSE2))
//   = exp(S1 - max_lse) / (exp(LSE1 - max_lse) + exp(LSE2 - max_lse))
//   = exp(S1 - max_lse) * (1 / total)
//
// Generalization to N partials:
//   Sequential reduction: reduce(reduce(P1, P2), P3), ...
//
// ============================================================================
// NUMERICAL STABILITY
// ============================================================================
//
// Key insight: Always subtract max before exp()
//
// Unstable (can overflow):
//   w1 = exp(LSE1) / (exp(LSE1) + exp(LSE2))
//
//   If LSE1=100, LSE2=101:
//     exp(100) = 2.7e43 (huge!)
//     exp(101) = 7.2e43 (huge!)
//
// Stable (no overflow):
//   max_lse = max(100, 101) = 101
//   w1 = exp(100-101) / (exp(100-101) + exp(101-101))
//      = exp(-1) / (exp(-1) + exp(0))
//      = 0.368 / (0.368 + 1.0)
//      = 0.269
//
// This is the same result but computed stably!
//
// ============================================================================
// PERFORMANCE CHARACTERISTICS
// ============================================================================
//
// Computational cost (per Q head, N partials):
//   For each partial (N iterations):
//     - 2 exp2() calls: ~200 cycles each = 400 cycles
//     - 2 divisions: ~30 cycles each = 60 cycles
//     - 1 log2() call: ~200 cycles
//     - Vector ops (mul, add): ~50 cycles
//     Total per partial: ~710 cycles
//
//   For N=4 partials: ~2840 cycles = ~2 μs on H100
//
//   All 4 Q heads (parallel): ~2 μs total
//
// Memory bandwidth:
//   Per Q head:
//     - LSE values: N × 4 bytes
//     - Partial outputs: N × 64 × 4 bytes = N × 256 bytes
//     - Final output: 64 × 2 bytes = 128 bytes
//
//   For 4 heads, 4 partials:
//     - Input: 4 × (4×4 + 4×256) = 4160 bytes
//     - Output: 4 × 128 = 512 bytes
//     Total: ~4.7KB
//
//   Transfer time: 4.7KB / 3 TB/s = 1.6 ns (negligible)
//
// Bottleneck: Transcendental functions (exp, log)
//   - Latency: ~2 μs
//   - Well hidden by other operations in pipeline
//
// Overall impact:
//   - Only used for long sequences (seq_len ≥ 1024)
//   - Adds ~2 μs overhead
//   - Enables parallel processing → net speedup 2-4x
//
// ============================================================================
// OPTIMIZATION OPPORTUNITIES
// ============================================================================
//
// 1. Parallel reduction tree:
//    - Currently: sequential reduction O(N)
//    - Better: tree reduction O(log N)
//    - Requires more synchronization
//
// 2. Fused transcendentals:
//    - exp(a - b) can be computed as single operation
//    - log(a + b) can use approximations
//    - Potential 2x speedup
//
// 3. Quantized intermediates:
//    - Store partial outputs in bf16 instead of fp32
//    - 2x bandwidth reduction
//    - Minimal accuracy loss
//
// 4. Ring reduction:
//    - Each SM reduces its neighbor's results
//    - Better load balancing
//    - More complex coordination
//
// ============================================================================
// CORRECTNESS NOTES
// ============================================================================
//
// Critical implementation details:
//
// 1. LSE initialization (line 240):
//    - Must start with -INFINITY
//    - First reduction: max(-inf, LSE1) = LSE1 ✓
//
// 2. Empty partial handling:
//    - If partial processed no tokens: LSE = -inf
//    - Reduction: exp(-inf - max_lse) = 0 (no contribution) ✓
//
// 3. Numerical stability:
//    - Always subtract max_lse before exp
//    - Critical for large LSE values
//
// 4. Pipeline synchronization:
//    - O_partial_finished ensures consumer done before reuse
//    - Prevents data races in 2-stage pipeline
//
// 5. Barrier signaling:
//    - Atomic add of 4 (one per Q head)
//    - Next operation (o_proj) waits for all heads
//
// ============================================================================

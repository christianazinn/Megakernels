// ============================================================================
// PARTIAL ATTENTION COMPUTATION - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file implements Operation 2 of the LLaMA forward pass:
//   Distributed attention score computation with online softmax
//
// ALGORITHM:
//   For each KV head and each sequence chunk:
//     1. Load Q (query) for 4 Q heads (GQA_RATIO=4)
//     2. Stream K blocks from KV cache
//     3. Compute attention scores: S = Q @ K^T / √d
//     4. Apply causal mask (mask future positions)
//     5. Online softmax with running max
//     6. Stream V blocks from KV cache
//     7. Accumulate: O += softmax(S) @ V
//     8. Store partial O and LSE (log-sum-exp) for reduction
//
// PURPOSE:
//   Computes multi-head attention in a distributed manner. For long sequences,
//   multiple SMs can process different chunks in parallel, then reduce results
//   in attention_reduction (operation 3).
//
// FLASHATTENTION ONLINE SOFTMAX:
//   Standard attention requires storing full attention matrix S (Q @ K^T):
//     - Memory: O(seq_len²)
//     - For seq_len=2048: 4MB per head!
//
//   FlashAttention uses online (streaming) softmax:
//     - Process K/V in blocks
//     - Track running maximum and normalization factor
//     - Never materialize full attention matrix
//     - Memory: O(seq_len) instead of O(seq_len²)
//
//   Online softmax algorithm:
//     For each block i:
//       1. Compute scores: s_i = Q @ K_i^T
//       2. Update max: m = max(m_prev, max(s_i))
//       3. Rescale previous output: O = O * exp(m_prev - m)
//       4. Compute block softmax: p_i = exp(s_i - m)
//       5. Update output: O = O + p_i @ V_i
//       6. Update normalizer: l = l * exp(m_prev - m) + sum(p_i)
//
//     Final: O = O / l
//
// GROUPED QUERY ATTENTION (GQA):
//   LLaMA 1B: 32 Q heads, 8 KV heads (ratio 4:1)
//   Each instruction processes 1 KV head → 4 Q heads
//
//   Q heads processed together: [0-3], [4-7], [8-11], ...
//   Each group shares same K and V
//
// DISTRIBUTED ATTENTION:
//   For long sequences, split into chunks across multiple SMs:
//
//   Example: seq_len=2048, 4 partials:
//     SM 0: Process sequence blocks 0-511
//     SM 1: Process sequence blocks 512-1023
//     SM 2: Process sequence blocks 1024-1535
//     SM 3: Process sequence blocks 1536-2047
//
//   Each partial produces:
//     - O_partial: Partial attention output
//     - LSE_partial: Log-sum-exp for normalization
//
//   attention_reduction (op 3) combines these partials
//
// MEMORY LAYOUT:
//   This operation uses 2 pages:
//     - QOL_PAGE: Q (query), O (output accumulator), L (log-sum-exp)
//     - KV_PAGE: K/V blocks in 3-stage pipeline
//
//   Page layout:
//     QOL_PAGE (16KB):
//       - Q: 16×64 bf16 tile (only 4 rows used) = 2KB
//       - O[4]: 4× 64 float vectors = 1KB
//       - L: 16 float values = 64 bytes
//
//     KV_PAGE (16KB):
//       - K[3]: 3× (64×64 bf16 tiles) = 24KB
//       - V[3]: 3× (64×64 bf16 tiles) = 24KB
//       (Overlaps using 3-stage rotation)
//
// KV BLOCK SIZE:
//   Process K/V in 64-token blocks (LLAMA_1B_KV_BLOCK_SIZE = 64)
//   For seq_len=2048: 32 total blocks per head
//
// ============================================================================

#include "llama.cuh"

using namespace kittens;
using namespace megakernel;

// ============================================================================
// PARTIAL ATTENTION OPERATION
// ============================================================================
template <typename config, typename globals> struct attention_partial {
    static constexpr int opcode = OPCODE_PartialAttention;  // Opcode 2

    // ========================================================================
    // PIPELINE CONFIGURATION
    // ========================================================================
    // 3-stage pipeline for K/V loading
    // While computing with stage i, load stage i+1
    static constexpr int NUM_STAGES = 3;

    // Grouped Query Attention: 32 Q heads / 8 KV heads = 4
    static constexpr int GQA_RATIO =
        LLAMA_1B_NUM_ATTENTION_HEADS / LLAMA_1B_NUM_KV_HEADS;

    // Page allocation indices
    static constexpr int QOL_PAGE = 0;  // Query + Output + LSE
    static constexpr int KV_PAGE = 1;   // Key + Value blocks

    static_assert(GQA_RATIO == 4, "GQA_RATIO must be 4.");
    static_assert(NUM_STAGES <= 4, "Modify page allocation for KVs.");

    // ========================================================================
    // TYPE DEFINITIONS
    // ========================================================================
    // Register and shared memory tiles for attention computation

    // Query: 16×64 (only first 4 rows used for GQA_RATIO=4)
    using q_rt = kittens::rt_bf<16, LLAMA_1B_HEAD_DIM>;  // Register tile
    using q_st = kittens::st_bf<16, LLAMA_1B_HEAD_DIM>;  // Shared memory tile

    // Key: 64×64 (LLAMA_1B_KV_BLOCK_SIZE = 64 tokens)
    using k_rt = kittens::rt_bf<LLAMA_1B_KV_BLOCK_SIZE, LLAMA_1B_HEAD_DIM>;

    // Value: 64×64 (column-major layout for efficient MMA)
    using v_rt = kittens::rt_bf<LLAMA_1B_KV_BLOCK_SIZE, LLAMA_1B_HEAD_DIM, col_l>;

    // K/V shared memory: 64×64
    using kv_st = kittens::st_bf<LLAMA_1B_KV_BLOCK_SIZE, LLAMA_1B_HEAD_DIM>;

    // Attention scores: 16×64 (Q rows × K rows)
    // Only first 4 rows used
    using attn_fl_rt = kittens::rt_fl<16, LLAMA_1B_KV_BLOCK_SIZE>;  // Float
    using attn_bf_rt = kittens::rt_bf<16, LLAMA_1B_KV_BLOCK_SIZE>;  // BF16 for MMA

    // Running maximum per row (4 values used)
    using max_vec_rv = col_vec<kittens::rt_fl<16, LLAMA_1B_HEAD_DIM>>;
    using max_vec_sv = kittens::sv_fl<16>;

    // Running normalizer per row (4 values used)
    using norm_vec_rv = col_vec<kittens::rt_fl<16, LLAMA_1B_HEAD_DIM>>;
    using norm_vec_sv = kittens::sv_fl<16>;

    // Log-sum-exp per row (4 values used)
    using l_rv = col_vec<kittens::rt_fl<16, LLAMA_1B_HEAD_DIM>>;
    using l_sv = kittens::sv_fl<16>;

    // Output accumulator: 16×64 (only first 4 rows used)
    using o_rt = kittens::rt_fl<16, LLAMA_1B_HEAD_DIM>;
    using o_sv = kittens::sv_fl<LLAMA_1B_HEAD_DIM>;
    using o_sv_bf = kittens::sv_bf<LLAMA_1B_HEAD_DIM>;

    // ========================================================================
    // INSTRUCTION PARSER
    // ========================================================================
    // Instruction format:
    //   instruction[0] = opcode (2)
    //   instruction[1] = layer_idx (0-15)
    //   instruction[2] = kv_head_idx (0-7, which KV head to process)
    //   instruction[3] = num_partials (how many SMs split the sequence)
    //   instruction[4] = partial_idx (which chunk this SM handles)

    struct parsed_instruction {
        int layer_idx;
        int kv_head_idx;    // 0-7
        int num_partials;   // Number of sequence chunks
        int partial_idx;    // Which chunk (0 to num_partials-1)

        __device__ inline parsed_instruction(
            typename config::instruction_t &instruction) {
            layer_idx = instruction[1];
            kv_head_idx = instruction[2];
            num_partials = instruction[3];
            partial_idx = instruction[4];
        }

        __device__ inline parsed_instruction(megakernel::state<config> &s)
            : parsed_instruction(s.instruction()) {}
    };

    // ========================================================================
    // SEMAPHORE ACCESSORS
    // ========================================================================
    // Semaphores coordinate data movement between workers
    //
    // Q_arrived: Query loaded and ready
    // O_arrived: Output computation finished
    // L_arrived: LSE computation finished
    // K_arrived[stage]: K block loaded for stage
    // V_arrived[stage]: V block loaded for stage
    // K_finished[stage]: Consumer done with K for stage
    // V_finished[stage]: Consumer done with V for stage

    __device__ static inline kittens::semaphore &Q_arrived(megakernel::state<config> &s) {
        return s.semaphores()[0];
    }
    __device__ static inline kittens::semaphore &O_arrived(megakernel::state<config> &s) {
        return s.semaphores()[1];
    }
    __device__ static inline kittens::semaphore &L_arrived(megakernel::state<config> &s) {
        return s.semaphores()[2];
    }
    __device__ static inline kittens::semaphore &K_arrived(megakernel::state<config> &s, int stage) {
        return s.semaphores()[3 + stage * 2];
    }
    __device__ static inline kittens::semaphore &V_arrived(megakernel::state<config> &s, int stage) {
        return s.semaphores()[3 + stage * 2 + 1];
    }
    __device__ static inline kittens::semaphore &K_finished(megakernel::state<config> &s,
                                                   int stage) {
        return s.semaphores()[3 + NUM_STAGES * 2 + stage * 2];
    }
    __device__ static inline kittens::semaphore &V_finished(megakernel::state<config> &s,
                                                   int stage) {
        return s.semaphores()[3 + NUM_STAGES * 2 + stage * 2 + 1];
    }

    // ========================================================================
    // PAGE MANAGEMENT HELPERS
    // ========================================================================
    __device__ static inline void wait_QOL_page(megakernel::state<config> &s) {
        s.wait_page_ready(s.pid(QOL_PAGE));
    }
    __device__ static inline void wait_KV_page(megakernel::state<config> &s) {
        s.wait_page_ready(s.pid(KV_PAGE));
    }
    __device__ static inline void finish_QOL_page(megakernel::state<config> &s) {
        if (kittens::warp::laneid() == 0)
            s.finish_page(s.pid(QOL_PAGE), config::NUM_CONSUMER_WARPS);
    }
    __device__ static inline void finish_KV_page(megakernel::state<config> &s) {
        if (kittens::warp::laneid() == 0)
            s.finish_page(s.pid(KV_PAGE), config::NUM_CONSUMER_WARPS);
    }

    // ========================================================================
    // SHARED MEMORY ACCESSORS
    // ========================================================================
    // Get typed pointers into page memory

    __device__ static inline q_st &get_Q_smem(megakernel::state<config> &s) {
        int pid = s.pid(QOL_PAGE);
        return *reinterpret_cast<q_st *>(s.pages[pid].data);
    }

    // Output array: 4 vectors (one per Q head in this KV head group)
    __device__ static inline o_sv (&get_O_smem(megakernel::state<config> &s))[4] {
        int pid = s.pid(QOL_PAGE);
        return *reinterpret_cast<o_sv(*)[4]>(
            reinterpret_cast<char *>(s.pages[pid].data) + sizeof(q_st));
    }

    // LSE (log-sum-exp) vector
    __device__ static inline l_sv &get_L_smem(megakernel::state<config> &s) {
        int pid = s.pid(QOL_PAGE);
        return *reinterpret_cast<l_sv *>(
            reinterpret_cast<char *>(s.pages[pid].data) + sizeof(q_st) +
            sizeof(o_sv) * 4);
    }

    // K tile for given pipeline stage
    __device__ static inline kv_st &get_K_smem(megakernel::state<config> &s, int stage) {
        int pid = s.pid(KV_PAGE);
        return *reinterpret_cast<kv_st *>(
            reinterpret_cast<char *>(s.pages[pid].data) +
            sizeof(kv_st) * (stage * 2));
    }

    // V tile for given pipeline stage
    __device__ static inline kv_st &get_V_smem(megakernel::state<config> &s, int stage) {
        int pid = s.pid(KV_PAGE);
        return *reinterpret_cast<kv_st *>(
            reinterpret_cast<char *>(s.pages[pid].data) +
            sizeof(kv_st) * (1 + stage * 2));
    }

    // ========================================================================
    // UTILITY: STORE 4 ROWS FROM 16-ROW REGISTER TILE
    // ========================================================================
    // Extract 4 rows from a 16-row register tile and store to shared memory
    //
    // Parameters:
    //   dst[4]: 4 shared memory vectors to write to
    //   src: 16-row register tile
    //   row4idx: Which group of 4 rows (0, 1, 2, or 3)
    //            0 → rows 0-3, 1 → rows 4-7, 2 → rows 8-11, 3 → rows 12-15
    //
    // This is needed because GQA_RATIO=4, so we only use 4 of the 16 rows
    // but ThunderKittens register tiles are always 16-row aligned.

    template <ducks::sv::all SV, ducks::rt::all RT>
    __device__ static inline void
    store_4_rows(SV (&dst)[4], const RT &src, int row4idx /*= 0, 1, 2, or 3*/) {
        static_assert(RT::rows == 16, "src rows must be 16.");
        static_assert(SV::length == src.cols,
                      "dst length must match src cols.");

        using T2 = RT::dtype;
        using T = base_types::packing<T2>::unpacked_type;
        using U = SV::dtype;
        using U2 = base_types::packing<U>::packed_type;

        // Get shared memory addresses for 4 destination vectors
        uint32_t dst_ptr[4];
        dst_ptr[0] =
            static_cast<uint32_t>(__cvta_generic_to_shared(&dst[0].data[0]));
        dst_ptr[1] =
            static_cast<uint32_t>(__cvta_generic_to_shared(&dst[1].data[0]));
        dst_ptr[2] =
            static_cast<uint32_t>(__cvta_generic_to_shared(&dst[2].data[0]));
        dst_ptr[3] =
            static_cast<uint32_t>(__cvta_generic_to_shared(&dst[3].data[0]));

        int laneid = kittens::warp::laneid();
        int local_row_idx = (laneid % 16) / 4;  // 0-3 within a 4-row group
        int local_col_idx = laneid % 4;

        // Map row4idx to actual rows in the 16-row tile
        // Register tile layout has rows interleaved in a specific pattern
        // See ThunderKittens documentation for register tile layout details
        if (row4idx % 2 == 0 && laneid < 16) {  // rows 0~3 or 8~11
            if (row4idx / 2 == 0) {             // rows 0~3
                for (int j = 0; j < src.width; j++) {
                    U2 tmp[2];
                    tmp[0] = base_types::convertor<U2, T2>::convert(
                        src.tiles[0][j].data[0]);
                    tmp[1] = base_types::convertor<U2, T2>::convert(
                        src.tiles[0][j].data[2]);  // note 2, not 1
                    int col_idx = local_col_idx * 2 + j * 16;
                    move<U2>::sts(dst_ptr[local_row_idx] + sizeof(U) * col_idx,
                                  tmp[0]);
                    move<U2>::sts(dst_ptr[local_row_idx] +
                                      sizeof(U) * (col_idx + 8),
                                  tmp[1]);
                }
            } else {  // rows 8~11
                for (int j = 0; j < src.width; j++) {
                    U2 tmp[2];
                    tmp[0] = base_types::convertor<U2, T2>::convert(
                        src.tiles[0][j].data[1]);
                    tmp[1] = base_types::convertor<U2, T2>::convert(
                        src.tiles[0][j].data[3]);
                    int col_idx = local_col_idx * 2 + j * 16;
                    move<U2>::sts(dst_ptr[local_row_idx] + sizeof(U) * col_idx,
                                  tmp[0]);
                    move<U2>::sts(dst_ptr[local_row_idx] +
                                      sizeof(U) * (col_idx + 8),
                                  tmp[1]);
                }
            }
        } else if (row4idx % 2 == 1 && laneid >= 16) {  // rows 4~7 or 12~15
            if (row4idx / 2 == 0) {                     // rows 4~7
                for (int j = 0; j < src.width; j++) {
                    U2 tmp[2];
                    tmp[0] = base_types::convertor<U2, T2>::convert(
                        src.tiles[0][j].data[0]);
                    tmp[1] = base_types::convertor<U2, T2>::convert(
                        src.tiles[0][j].data[2]);  // note 2, not 1
                    int col_idx = local_col_idx * 2 + j * 16;
                    move<U2>::sts(dst_ptr[local_row_idx] + sizeof(U) * col_idx,
                                  tmp[0]);
                    move<U2>::sts(dst_ptr[local_row_idx] +
                                      sizeof(U) * (col_idx + 8),
                                  tmp[1]);
                }
            } else {  // rows 12~15
                for (int j = 0; j < src.width; j++) {
                    U2 tmp[2];
                    tmp[0] = base_types::convertor<U2, T2>::convert(
                        src.tiles[0][j].data[1]);
                    tmp[1] = base_types::convertor<U2, T2>::convert(
                        src.tiles[0][j].data[3]);
                    int col_idx = local_col_idx * 2 + j * 16;
                    move<U2>::sts(dst_ptr[local_row_idx] + sizeof(U) * col_idx,
                                  tmp[0]);
                    move<U2>::sts(dst_ptr[local_row_idx] +
                                      sizeof(U) * (col_idx + 8),
                                  tmp[1]);
                }
            }
        }
    }

    // ========================================================================
    // UTILITY: RIGHT FILL (CAUSAL MASKING)
    // ========================================================================
    // Fill register tile with value starting from col_idx to the right
    // Used for causal masking: set future positions to -infinity
    //
    // Example: seq_len=100, processing block 64-127
    //   Only positions 64-99 are valid, 100-127 should be -inf
    //   right_fill(attn, attn, 36, -999999.f)
    //
    // Parameters:
    //   dst: Output register tile
    //   src: Input register tile
    //   col_idx: Starting column to fill
    //   val: Fill value (default 0, typically -inf for masking)

    template <ducks::rt::row_layout RT>
    __device__ static inline void right_fill(
        RT &dst, const RT &src, const int col_idx,
        const typename base_types::packing<typename RT::dtype>::unpacked_type
            &val = 0) {
        if (col_idx >= dst.cols)
            return;
#pragma unroll
        for (int i = 0; i < dst.height; i++) {
#pragma unroll
            for (int j = 0; j < dst.width; j++) {
#pragma unroll
                for (int k = 0; k < dst.packed_per_tile; k++) {
                    const int col_idx_x = (j * dst.tile_size_col) +
                                          ((k / 2) * 8) +
                                          ((kittens::warp::laneid() % 4) * 2);
                    const int col_idx_y = (j * dst.tile_size_col) +
                                          ((k / 2) * 8) +
                                          ((kittens::warp::laneid() % 4) * 2) + 1;
                    if (col_idx_x >= col_idx) {
                        dst.tiles[i][j].data[k].x = val;
                    } else {
                        dst.tiles[i][j].data[k].x = src.tiles[i][j].data[k].x;
                    }
                    if (col_idx_y >= col_idx) {
                        dst.tiles[i][j].data[k].y = val;
                    } else {
                        dst.tiles[i][j].data[k].y = src.tiles[i][j].data[k].y;
                    }
                }
            }
        }
    }

    // ========================================================================
    // UTILITY: LOAD Q ASYNC
    // ========================================================================
    // Specialized Q loading function for single-warp execution
    //
    // Why specialized?
    //   - Q has global shape [32 heads, 64 dims] but we only load 4 heads
    //   - Standard TMA would load full row, wasting bandwidth
    //   - Custom load: only fetch the 4 heads we need
    //
    // Parameters:
    //   dst: Shared memory tile (16×64, only first 4 rows used)
    //   src: Global memory activations
    //   q_head_start_idx: Starting Q head index (0, 4, 8, ...)
    //
    // Constraints:
    //   - LLAMA_1B_HEAD_DIM must be 64
    //   - GQA_RATIO must be 4
    //   - Single warp execution only

    __device__ static inline void
    load_Q_async(q_st &dst, const globals::activations_t &src,
                 const int q_head_start_idx /*0, 4, 8, ...*/) {
        static_assert(LLAMA_1B_HEAD_DIM == 64 && GQA_RATIO == 4,
                      "Fix this function.");
        using T = typename q_st::dtype;
        constexpr int elem_per_memcpy =
            sizeof(float4) / sizeof(typename q_st::dtype);                   // 8
        constexpr int memcpy_per_row = LLAMA_1B_HEAD_DIM / elem_per_memcpy;  // 8

        // Source: global memory pointer offset to starting head
        typename globals::activations_t::dtype *src_ptr =
            &src.raw_ptr[q_head_start_idx * LLAMA_1B_HEAD_DIM];

        // Destination: shared memory address
        uint32_t dst_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(
            &dst.data[(q_head_start_idx % 16) * LLAMA_1B_HEAD_DIM]));

        int laneid = kittens::warp::laneid();
        int row = laneid / memcpy_per_row;  // 0-3 (4 rows, 8 threads per row)
        int col = (laneid * elem_per_memcpy) % LLAMA_1B_HEAD_DIM;

        // Use cp.async for asynchronous global→shared copy
        // 16 bytes per thread, 32 threads × 16 = 512 bytes = 4 rows × 64 dims × 2 bytes
        asm volatile(
            "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(
                dst.idx(dst_ptr, {row, col})),
            "l"(&src_ptr[row * LLAMA_1B_HEAD_DIM + col])
            : "memory");
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    // ========================================================================
    // CONTROLLER METHODS
    // ========================================================================
    struct controller {
        // Page allocation order for attention_partial
        // Prioritizes pages 2-12, then allocates pages 0-1 last
        // This ensures QOL_PAGE and KV_PAGE are available when needed
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            int ret_order[13] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1};
            return ret_order[query];
        }

        static __device__ int init_semaphores(const globals &g,
                                              megakernel::state<config> &s) {
            // Initialize all semaphores with expect count=1, arrival count=0
            init_semaphore(Q_arrived(s), 0, 1);
            init_semaphore(O_arrived(s), 0, 1);
            init_semaphore(L_arrived(s), 0, 1);

            // K/V semaphores for 3 pipeline stages
            for (int i = 0; i < NUM_STAGES; i++) {
                init_semaphore(K_arrived(s, i), 0, 1);
                init_semaphore(V_arrived(s, i), 0, 1);
                init_semaphore(K_finished(s, i), 0, 1);
                init_semaphore(V_finished(s, i), 0, 1);
            }

            // Return total semaphore count: 3 + 4*NUM_STAGES
            return 3 + 4 * NUM_STAGES;
        }
    };

    // ========================================================================
    // LOADER WORKER
    // ========================================================================
    // Loader is not used for this operation - all loading done by launcher
    // Just release unused pages
    struct loader {
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            auto laneid = kittens::warp::laneid();
            // Release pages 2-12 (not needed for attention)
            if (laneid >= 2 && laneid < config::NUM_PAGES) {
                int unused_page = s.pid(laneid);
                s.wait_page_ready(unused_page);
                s.finish_page(unused_page, config::NUM_CONSUMER_WARPS);
            }
        }
    };

    // ========================================================================
    // LAUNCHER WORKER
    // ========================================================================
    // Launcher loads K/V blocks from cache in a pipelined manner
    struct launcher {
        // Wait for QKV projection to complete for this KV head
        static __device__ void wait_for_kv(const globals &g, megakernel::state<config> &s,
                                           parsed_instruction &inst) {
            s.record(megakernel::TEVENT_AT_GMEM_WAIT);

            // Wait for K cache to be ready (barrier for K blocks)
            // Operation 1 (QKV projection) writes to barriers based on head indices
            // Each KV head requires 4 blocks (64 dims / 16 = 4)
            while (*(volatile int *)&g.Bar[{
                       inst.layer_idx, OPCODE_RMS_QKV_MatVecRopeAppend - 1,
                       LLAMA_1B_NUM_ATTENTION_HEADS + inst.kv_head_idx}] < 4) {
                __nanosleep(config::GMEM_SPIN_LOOP_SLEEP_NANOS);
            }

            // Wait for V cache to be ready (barrier for V blocks)
            while (
                *(volatile int *)&g
                     .Bar[{inst.layer_idx, OPCODE_RMS_QKV_MatVecRopeAppend - 1,
                           LLAMA_1B_NUM_ATTENTION_HEADS +
                               LLAMA_1B_NUM_KV_HEADS + inst.kv_head_idx}] < 4) {
                __nanosleep(config::GMEM_SPIN_LOOP_SLEEP_NANOS);
            }

            s.record(megakernel::TEVENT_DONE_GMEM_WAIT);
        }

        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::warp::laneid() == 0) {
#ifdef KITTENS_BLACKWELL
                // Blackwell: Wait for tensor memory readiness
                s.wait_tensor_ready();
                arrive(s.tensor_finished, config::NUM_CONSUMER_WARPS);
#endif

                // ============================================================
                // SETUP: DETERMINE SEQUENCE RANGE TO PROCESS
                // ============================================================
                parsed_instruction inst{s};
                int seq_len = g.pos_id + 1;  // Current sequence length

                // Total K/V blocks for this sequence
                int total_attn_blocks = (seq_len + LLAMA_1B_KV_BLOCK_SIZE - 1) /
                                        LLAMA_1B_KV_BLOCK_SIZE;

                // Blocks per partial (distributed across SMs)
                int blocks_per_partial =
                    (total_attn_blocks + inst.num_partials - 1) /
                    inst.num_partials;

                // This partial's range: [start_blk_idx, end_blk_idx)
                int start_blk_idx = inst.partial_idx * blocks_per_partial;
                int end_blk_idx =
                    min(start_blk_idx + blocks_per_partial, total_attn_blocks);

                // ============================================================
                // WAIT FOR KV PAGE
                // ============================================================
                wait_KV_page(s);

                // Edge case: no blocks to process (partial index too high)
                if (start_blk_idx >= end_blk_idx)
                    finish_KV_page(s);

                // ============================================================
                // PIPELINE LOOP: LOAD K/V BLOCKS
                // ============================================================
                // 3-stage pipeline:
                //   Stage 0: Load block i
                //   Stage 1: Load block i+1, compute block i
                //   Stage 2: Load block i+2, compute block i+1
                //   ...

                for (int i = 0; i + start_blk_idx < end_blk_idx; ++i) {
                    auto cur_blk_idx = start_blk_idx + i;
                    int stage = cur_blk_idx % NUM_STAGES;
                    kv_st &K_smem = get_K_smem(s, stage);
                    kv_st &V_smem = get_V_smem(s, stage);

                    // Wait for consumer to finish with this stage
                    // (if we've looped around in the 3-stage rotation)
                    if (i >= NUM_STAGES) {
                        kittens::wait(K_finished(s, stage), (i / NUM_STAGES - 1) % 2);
                        kittens::wait(V_finished(s, stage), (i / NUM_STAGES - 1) % 2);
                    }

                    // On last block, wait for QKV projection to complete
                    if (cur_blk_idx == end_blk_idx - 1 &&
                        inst.partial_idx == inst.num_partials - 1) {
                        wait_for_kv(g, s, inst);
                    }

                    // Load K block from cache
                    kittens::tma::expect(K_arrived(s, stage), K_smem);
                    kittens::tma::load_async<dim::DEPTH, cache_policy::EVICT_FIRST>(
                        K_smem, g.k_cache,
                        {inst.layer_idx, cur_blk_idx, inst.kv_head_idx, 0},
                        K_arrived(s, stage));

                    // Load V block from cache
                    kittens::tma::expect(V_arrived(s, stage), V_smem);
                    kittens::tma::load_async<dim::DEPTH, cache_policy::EVICT_FIRST>(
                        V_smem, g.v_cache,
                        {inst.layer_idx, cur_blk_idx, inst.kv_head_idx, 0},
                        V_arrived(s, stage));
                }
            }
        }
    };

    // ========================================================================
    // CONSUMER WORKER
    // ========================================================================
    // Consumer computes attention using online softmax algorithm
    struct consumer {
        static __device__ void run(const globals &g, megakernel::state<config> &s) {

            // Only warp 0 performs attention computation
            // (Single warp is sufficient for 4 Q heads × 64 dims)
            if (kittens::warpid() == 0) {
                parsed_instruction inst{s};
                int q_head_start_idx = inst.kv_head_idx * GQA_RATIO;  // 0, 4, 8, ...

                // ============================================================
                // WAIT FOR Q TO BE READY
                // ============================================================
                // Wait for operation 1 to complete Q projection for all 4 heads
                if (kittens::laneid() == 0) {
                    for (int head_offset = 0; head_offset < GQA_RATIO;
                         head_offset++) {
                        while (*(volatile int *)&g
                                    .Bar[{inst.layer_idx,
                                          OPCODE_RMS_QKV_MatVecRopeAppend - 1,
                                          q_head_start_idx + head_offset}] <
                               4) {
                            __nanosleep(config::GMEM_SPIN_LOOP_SLEEP_NANOS);
                        }
                    }
                }
                kittens::warp::sync();

                // ============================================================
                // SETUP: ALLOCATE REGISTERS AND INITIALIZE
                // ============================================================
                int q_head_local_idx =
                    (q_head_start_idx % q_rt::tile_size_row) / 4;
                int seq_len = g.pos_id + 1;
                int total_attn_blocks = (seq_len + LLAMA_1B_KV_BLOCK_SIZE - 1) /
                                        LLAMA_1B_KV_BLOCK_SIZE;
                int blocks_per_partial =
                    (total_attn_blocks + inst.num_partials - 1) /
                    inst.num_partials;
                int start_blk_idx = inst.partial_idx * blocks_per_partial;
                int end_blk_idx =
                    min(start_blk_idx + blocks_per_partial, total_attn_blocks);

                // Softmax temperature: 1 / (√head_dim * ln(2))
                // Pre-multiplied for exp2 (base-2 exponential)
                float softmax_temp =
                    g.attn_scale * 1.44269504089f;  // 1 / (sqrt(64) * ln(2))

                // Allocate register tiles
                q_rt Q_reg;
                k_rt K_reg;
                v_rt V_reg;
                l_rv L_reg;                  // Log-sum-exp
                o_rt O_reg;                  // Output accumulator
                attn_fl_rt attn_fl_reg;      // Attention scores (float)
                attn_bf_rt attn_bf_reg;      // Attention scores (bf16)
                max_vec_rv max_vec_reg;      // Running maximum
                max_vec_rv scaled_max_vec_reg;       // Scaled maximum
                max_vec_rv last_scaled_max_vec_reg;  // Previous iteration's max
                max_vec_rv diff_scaled_max_vec_reg;  // Difference for rescaling
                norm_vec_rv norm_vec_reg;            // Running normalizer

                // Initialize accumulators
                kittens::warp::neg_infty(max_vec_reg);  // Start with -inf
                kittens::warp::zero(last_scaled_max_vec_reg);
                kittens::warp::zero(norm_vec_reg);
                kittens::warp::zero(O_reg);

                // Get shared memory pointers
                o_sv(&O_smem)[4] = get_O_smem(s);
                l_sv &L_smem = get_L_smem(s);

                // ============================================================
                // LOAD Q (QUERY)
                // ============================================================
                wait_QOL_page(s);
                q_st &Q_smem = get_Q_smem(s);
                load_Q_async(Q_smem, g.q_post_rope, q_head_start_idx);
                kittens::warp::load_async_wait();  // Wait for Q to arrive
                kittens::warp::load(Q_reg, Q_smem);  // Load to registers

                // ============================================================
                // ONLINE SOFTMAX LOOP: PROCESS K/V BLOCKS
                // ============================================================
                // FlashAttention algorithm:
                //   For each block i:
                //     1. Compute S_i = Q @ K_i^T
                //     2. Update m = max(m_prev, max(S_i))
                //     3. Rescale O: O = O * exp(m_prev - m)
                //     4. Compute P_i = exp(S_i - m)
                //     5. Update O: O = O + P_i @ V_i
                //     6. Update l: l = l * exp(m_prev - m) + sum(P_i)
                //
                //   Final: O = O / l, LSE = log(l) + m

                for (int i = 0; i + start_blk_idx < end_blk_idx; ++i) {
                    int stage = i % NUM_STAGES;
                    kv_st &K_smem = get_K_smem(s, stage);
                    kv_st &V_smem = get_V_smem(s, stage);

                    // ========================================================
                    // STEP 1: COMPUTE ATTENTION SCORES Q @ K^T
                    // ========================================================
                    kittens::warp::zero(attn_fl_reg);
                    kittens::warp::wait(K_arrived(s, stage), (i / NUM_STAGES) % 2);

                    kittens::warp::load(K_reg, K_smem);
                    kittens::warp::mma_ABt(attn_fl_reg, Q_reg, K_reg, attn_fl_reg);
                    kittens::warp::sync();
                    kittens::warp::arrive(K_finished(s, stage));

                    // ========================================================
                    // STEP 2: APPLY CAUSAL MASK
                    // ========================================================
                    // Mask out future positions beyond current sequence length
                    // Example: seq_len=100, processing block 64-127
                    //   Valid: 64-99, Invalid (masked): 100-127
                    if ((i + start_blk_idx + 1) * LLAMA_1B_KV_BLOCK_SIZE >
                        seq_len)
                        right_fill(attn_fl_reg, attn_fl_reg,
                                   seq_len % LLAMA_1B_KV_BLOCK_SIZE,
                                   -999999999999.f);  // Fill with -inf

                    // ========================================================
                    // STEP 3: UPDATE RUNNING MAXIMUM
                    // ========================================================
                    // Compute max per row (per Q head)
                    kittens::warp::row_max(max_vec_reg, attn_fl_reg,
                                  max_vec_reg);  // max(prev_max, block_max)

                    // ========================================================
                    // STEP 4: SCALE BY ATTENTION TEMPERATURE
                    // ========================================================
                    // Divide by √head_dim and convert to base-2 for exp2
                    kittens::warp::mul(attn_fl_reg, attn_fl_reg, softmax_temp);
                    kittens::warp::mul(scaled_max_vec_reg, max_vec_reg, softmax_temp);

                    // ========================================================
                    // STEP 5: COMPUTE SOFTMAX NUMERATOR
                    // ========================================================
                    // exp2(S - m) where m is scaled maximum
                    kittens::warp::sub_row(attn_fl_reg, attn_fl_reg, scaled_max_vec_reg);
                    kittens::warp::exp2(attn_fl_reg, attn_fl_reg);

                    // ========================================================
                    // STEP 6: RESCALE PREVIOUS OUTPUT
                    // ========================================================
                    // O_old * exp(m_prev - m_new)
                    kittens::warp::sub(diff_scaled_max_vec_reg, last_scaled_max_vec_reg,
                              scaled_max_vec_reg);
                    kittens::warp::exp2(diff_scaled_max_vec_reg,
                               diff_scaled_max_vec_reg);

                    // ========================================================
                    // STEP 7: ACCUMULATE ATTENTION OUTPUT
                    // ========================================================
                    // Rescale previous output
                    kittens::warp::mul_row(O_reg, O_reg, diff_scaled_max_vec_reg);

                    // Load V and compute: O += exp(S - m) @ V
                    kittens::warp::wait(V_arrived(s, stage), (i / NUM_STAGES) % 2);
                    kittens::warp::load(V_reg, V_smem);
                    kittens::warp::copy(attn_bf_reg,
                               attn_fl_reg);  // Convert to bf16 for MMA
                    kittens::warp::mma_AB(O_reg, attn_bf_reg, V_reg, O_reg);
                    kittens::warp::sync();
                    kittens::warp::arrive(V_finished(s, stage));

                    // ========================================================
                    // STEP 8: UPDATE NORMALIZER
                    // ========================================================
                    // l = l * exp(m_prev - m) + sum(exp(S - m))
                    kittens::warp::mul(norm_vec_reg, norm_vec_reg,
                              diff_scaled_max_vec_reg);
                    kittens::warp::row_sum(norm_vec_reg, attn_fl_reg, norm_vec_reg);

                    // Save current max for next iteration
                    kittens::warp::copy(last_scaled_max_vec_reg, scaled_max_vec_reg);
                }

                // ============================================================
                // FINALIZE: NORMALIZE AND COMPUTE LSE
                // ============================================================
                kittens::warp::sync();

                if (start_blk_idx < end_blk_idx) {
                    finish_KV_page(s);

                    // Normalize output: O = O / l
                    kittens::warp::div_row(O_reg, O_reg, norm_vec_reg);

                    // Compute LSE (log-sum-exp): log2(l) + m
                    kittens::warp::log2(L_reg, norm_vec_reg);
                    kittens::warp::add(
                        L_reg, L_reg,
                        last_scaled_max_vec_reg);  // LSE = log2(l) + m
                } else {
                    // Edge case: no blocks processed
                    // Set LSE to -inf so reduction ignores this partial
                    kittens::warp::neg_infty(L_reg);
                }

                // ============================================================
                // STORE RESULTS TO SHARED MEMORY
                // ============================================================
                // Store output (4 heads × 64 dims)
                store_4_rows(O_smem, O_reg, q_head_local_idx);
                kittens::warp::sync();
                kittens::warp::arrive(O_arrived(s));

                // Store LSE
                kittens::warp::store(L_smem, L_reg);
                kittens::warp::sync();
                kittens::warp::arrive(L_arrived(s));
            }
        }
    };

    // ========================================================================
    // STORER WORKER
    // ========================================================================
    // Storer writes attention output and LSE to global memory
    struct storer {

        // Store output when skipping reduction (single partial case)
        static inline __device__ void
        store_o_skip(const globals &g, megakernel::state<config> &s, int q_head_start_idx) {
            auto O_smem = get_O_smem(s);

            if (kittens::laneid() == 0) {
                kittens::wait(O_arrived(s), 0);
                s.record(megakernel::TEVENT_OUTPUT_READY);
            }
            kittens::warp::sync();

            // Convert float to bf16 and store
            kittens::rv_bf<globals::head_dim> O_bf;
            for (int head_offset = 0; head_offset < GQA_RATIO; head_offset++) {
                auto &smem_fl = O_smem[head_offset];
                auto &smem_bf = *reinterpret_cast<o_sv_bf *>(&smem_fl);

                kittens::warp::load(O_bf, smem_fl);
                kittens::warp::sync();
                kittens::warp::store(smem_bf, O_bf);
                kittens::warp::sync();
            }

            // Write to final attention output
            if (kittens::laneid() == 0) {
                for (int head_offset = 0; head_offset < GQA_RATIO;
                     head_offset++) {
                    auto &smem_bf =
                        *reinterpret_cast<o_sv_bf *>(&O_smem[head_offset]);
                    kittens::tma::store_async<cache_policy::EVICT_LAST>(
                        g.attn_out, smem_bf, {q_head_start_idx + head_offset});
                }
            }
        }

        // Store output when reduction is needed (multiple partials)
        static inline __device__ void
        store_o_no_skip(const globals &g, megakernel::state<config> &s,
                        int q_head_start_idx, parsed_instruction &inst) {
            int laneid = kittens::warp::laneid();

            // Store partial attention output to intermediate buffer
            if (laneid == 0) {
                o_sv(&O_smem)[GQA_RATIO] = get_O_smem(s);
                kittens::wait(O_arrived(s), 0);
                s.record(megakernel::TEVENT_OUTPUT_READY);

                for (int head_offset = 0; head_offset < GQA_RATIO;
                     head_offset++) {
                    kittens::tma::store_async<cache_policy::EVICT_LAST>(
                        g.attn_out_intermediates, O_smem[head_offset],
                        {0, q_head_start_idx + head_offset, inst.partial_idx,
                         0});
                }
            }
        }

        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            parsed_instruction inst{s};
            int laneid = kittens::warp::laneid();
            int q_head_start_idx =
                inst.kv_head_idx * GQA_RATIO;  // 0, 4, 8, 12, 16, 20, 24, 28
            int q_head_vec_start_idx = q_head_start_idx % 16;

            auto skip_attn_reduction = g.skip_attn_reduction;

            // ================================================================
            // STORE ATTENTION OUTPUT
            // ================================================================
            if (skip_attn_reduction) {
                // Direct output (no reduction needed)
                store_o_skip(g, s, q_head_start_idx);
            } else {
                // Store partial for later reduction
                store_o_no_skip(g, s, q_head_start_idx, inst);
            }

            // ================================================================
            // STORE LSE (LOG-SUM-EXP)
            // ================================================================
            // Only needed when reduction is required
            if (laneid < GQA_RATIO && !skip_attn_reduction) {
                l_sv &L_smem = get_L_smem(s);
                kittens::wait(L_arrived(s), 0);

                // Manual load/store for 4 scattered values
                float tmp;
                uint32_t src_ptr =
                    static_cast<uint32_t>(__cvta_generic_to_shared(
                        &L_smem.data[q_head_vec_start_idx + laneid]));
                float *dst_ptr =
                    (float *)&g.attn_lse_intermediates
                        .raw_ptr[(q_head_start_idx + laneid) *
                                     g.attn_lse_intermediates.cols() +
                                 inst.partial_idx];
                asm volatile("ld.shared.f32 %0, [%1];\n"
                             : "=f"(tmp)
                             : "r"(src_ptr));
                asm volatile("st.global.f32 [%0], %1;\n"
                             :
                             : "l"(dst_ptr), "f"(tmp));
            }

            kittens::warp::sync();  // Ensure all writes committed

            // ================================================================
            // WAIT FOR STORES AND FINISH PAGE
            // ================================================================
            kittens::tma::store_async_wait();
            if (laneid == 0) {
                s.record(123 + laneid);
                finish_QOL_page(s);
            }

            // ================================================================
            // UPDATE BARRIER FOR NEXT OPERATION
            // ================================================================
            if (laneid < GQA_RATIO) {
                if (laneid == 0) {
                    s.record(megakernel::TEVENT_AT_GMEM_STORE);
                }

                if (skip_attn_reduction) {
                    // Signal operation 4 (o_proj) directly
                    atomicAdd(&g.Bar[{inst.layer_idx,
                                      OPCODE_AttentionReduction - 1, 0}],
                              1);
                } else {
                    // Signal operation 3 (attention_reduction)
                    atomicAdd(&g.Bar[{inst.layer_idx, opcode - 1,
                                      q_head_start_idx + laneid}],
                              1);
                }

                if (laneid == 0) {
                    s.record(megakernel::TEVENT_DONE_GMEM_STORE);
                }
            }
        }
    };
};

// ============================================================================
// USAGE IN LLAMA FORWARD PASS
// ============================================================================
//
// Operation 2: Partial attention computation
//
//   For each layer:
//     1. rms_qkv_rope_append: Compute Q, K, V and append to cache
//     2. attention_partial ← This operation ★
//        - Load Q for current token
//        - Stream K/V from cache
//        - Compute attention with online softmax
//        - Store partial results (O, LSE)
//     3. attention_reduction: Combine partials (if needed)
//     4. o_proj: Project attention output
//
// Distributed execution:
//   - For short sequences: single partial (skip_attn_reduction=true)
//   - For long sequences: multiple partials in parallel
//
// Example: 8 KV heads, 3 partials per head → 24 concurrent instructions
//
// ============================================================================
// FLASHATTENTION ALGORITHM DETAILS
// ============================================================================
//
// Standard attention (naïve):
//   S = Q @ K^T                     # (seq_len × seq_len)
//   P = softmax(S / √d)             # Row-wise softmax
//   O = P @ V                       # (seq_len × head_dim)
//
//   Memory: O(seq_len²) for S and P
//   For seq_len=2048: 16MB per head!
//
// FlashAttention (online softmax):
//   Partition K/V into blocks of size 64
//   For each block i:
//     1. Load K_i, compute S_i = Q @ K_i^T
//     2. Update m = max(m_prev, row_max(S_i))
//     3. Rescale: O *= exp(m_prev - m)
//     4. Compute P_i = exp(S_i - m)
//     5. Load V_i, accumulate O += P_i @ V_i
//     6. Update l = l * exp(m_prev - m) + row_sum(P_i)
//
//   Final: O /= l
//
//   Memory: O(seq_len) for O and l
//   For seq_len=2048: 64KB per head (256× reduction!)
//
// Why this works:
//   Softmax is invariant to adding constants:
//     softmax(x) = softmax(x + c)
//
//   By tracking running max (m), we can:
//     1. Subtract max before exp (numerical stability)
//     2. Rescale previous blocks when max increases
//     3. Normalize at the end
//
// LSE (log-sum-exp) for reduction:
//   LSE = log(sum(exp(x_i)))
//       = log(l) + m
//
//   Used to combine partials in attention_reduction
//
// ============================================================================
// PERFORMANCE CHARACTERISTICS
// ============================================================================
//
// Computational cost (single token, full sequence):
//   For seq_len=2048, 8 KV heads, head_dim=64:
//
//   Per KV head:
//     - Q @ K^T: 4 Q heads × (2048 tokens × 64 dims) = 524K multiply-adds
//     - Softmax: 2048 tokens × (exp + div) = ~200K cycles
//     - Attn @ V: 4 heads × (2048 tokens × 64 dims) = 524K multiply-adds
//     Total: ~1M FLOPs + 200K cycles overhead
//
//   All 8 heads: ~8M FLOPs
//
//   Latency (single partial):
//     - K/V loading: (2048 × 64 × 2 bytes × 2) / 3 TB/s = 175 μs
//     - Compute: 8M FLOPs / 1000 TFLOPS = 0.008 μs
//     - Overhead: ~25 μs (softmax, synchronization)
//     Total: ~200 μs
//
//   With 4 partials in parallel:
//     - Each processes 512 tokens → 50 μs
//     - Reduction overhead: ~10 μs
//     - Total: ~60 μs (3.3× speedup)
//
// Memory bandwidth:
//   - Q: 4 heads × 64 dims × 2 bytes = 512 bytes
//   - K cache: 2048 tokens × 64 dims × 2 bytes = 256KB
//   - V cache: 2048 tokens × 64 dims × 2 bytes = 256KB
//   - Output: 4 heads × 64 dims × 4 bytes = 1KB
//   Total: ~512KB per KV head
//
// Bottleneck: K/V cache loading from HBM
//   - 512KB / 3 TB/s = 171 μs (ideal)
//   - Actual: ~200 μs (includes compute and overhead)
//
// ============================================================================
// OPTIMIZATION OPPORTUNITIES
// ============================================================================
//
// 1. Fused K/V loading:
//    - Currently: separate TMA for K and V
//    - Better: single TMA loading both (2× fewer transactions)
//
// 2. Quantized KV cache:
//    - Store K/V in int8 instead of bf16
//    - Dequantize on load
//    - 2× bandwidth reduction, 2× cache capacity
//
// 3. Sparse attention:
//    - Only attend to subset of tokens (e.g., sliding window)
//    - Reduces O(n²) to O(n)
//
// 4. Multi-query attention (MQA):
//    - 1 KV head shared across all Q heads
//    - 8× smaller KV cache than GQA
//    - Slightly lower quality
//
// 5. Paged attention:
//    - Non-contiguous KV cache blocks
//    - Better memory utilization for batching
//    - Slight overhead for indirection
//
// ============================================================================
// CORRECTNESS NOTES
// ============================================================================
//
// Critical implementation details:
//
// 1. Causal masking (line 478):
//    - Must mask future positions to -inf
//    - Prevents attending to tokens not yet generated
//    - Applied before softmax
//
// 2. Online softmax rescaling:
//    - Previous O must be rescaled when max increases
//    - Formula: O *= exp(m_prev - m_new)
//    - Critical for numerical stability
//
// 3. LSE computation:
//    - LSE = log2(normalizer) + scaled_max
//    - Used by reduction to combine partials
//    - Must handle edge case of no blocks processed (-inf)
//
// 4. Synchronization:
//    - K/V pipeline stages must not overlap
//    - K_finished/V_finished ensure consumer is done before reuse
//    - Barrier updates signal next operation
//
// 5. GQA head mapping:
//    - KV head i shared by Q heads [i*4, i*4+1, i*4+2, i*4+3]
//    - Must load correct 4 Q heads for each KV head
//
// ============================================================================

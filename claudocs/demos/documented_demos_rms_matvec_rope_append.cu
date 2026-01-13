// ============================================================================
// RMS + QKV PROJECTION + ROPE + KV CACHE APPEND - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file implements Operation 1 of the LLaMA forward pass:
//   Attention block input processing
//
// ALGORITHM:
//   1. RMS normalization of hidden states
//   2. QKV projection: hidden (2048) → Q (2048) + K (512) + V (512)
//   3. RoPE (Rotary Position Embedding) application to Q and K
//   4. Append K and V to KV cache for autoregressive generation
//   5. Store Q for attention computation
//
// PURPOSE:
//   This is the first operation in each transformer layer. It prepares the
//   Query, Key, and Value tensors needed for multi-head attention.
//
// WHY QKV PROJECTION?
//   Attention mechanism: Attention(Q, K, V) = softmax(Q·K^T / √d) · V
//   - Query (Q): "What am I looking for?"
//   - Key (K): "What do I contain?"
//   - Value (V): "What information do I have?"
//
//   The projection learns different representations for each role.
//
// GROUPED QUERY ATTENTION (GQA):
//   LLaMA 1B uses GQA with 32 Q heads but only 8 KV heads:
//   - Q: 32 heads × 64 dims = 2048 elements
//   - K: 8 heads × 64 dims = 512 elements
//   - V: 8 heads × 64 dims = 512 elements
//
//   Each KV head is shared across 4 Q heads (32/8 = 4)
//   This reduces KV cache size by 4x compared to standard multi-head attention
//
// ROTARY POSITION EMBEDDINGS (RoPE):
//   Instead of adding position embeddings, RoPE rotates the Q and K vectors
//   based on their position in the sequence:
//
//   For each pair of dimensions (i, i+1):
//     x'[i]   = x[i] * cos(θ) - x[i+1] * sin(θ)
//     x'[i+1] = x[i] * sin(θ) + x[i+1] * cos(θ)
//
//   Where θ depends on position and dimension index.
//
//   Benefits:
//   - Naturally encodes relative positions
//   - Works for any sequence length (extrapolates)
//   - More efficient than learned positional embeddings
//
// KV CACHE:
//   For autoregressive generation, we cache K and V from previous tokens:
//   - Generation step 0: compute K,V for token 0, cache them
//   - Generation step 1: compute K,V for token 1, append to cache
//   - Generation step 2: compute K,V for token 2, append to cache
//   - ...
//
//   This avoids recomputing K,V for all previous tokens at each step.
//   Cache size grows linearly with sequence length.
//
// MEMORY LAYOUT:
//   QKV weight matrix: (2048 + 512 + 512) × 2048 = 3072 × 2048
//
//   Block indexing (16 elements per block):
//   - Q blocks: 0-127 (2048 / 16 = 128 blocks)
//   - K blocks: 128-159 (512 / 16 = 32 blocks)
//   - V blocks: 160-191 (512 / 16 = 32 blocks)
//
// ============================================================================

#include "llama.cuh"
#include "utils.cuh"
#include "matvec_pipeline.cuh"

using namespace kittens;
using namespace megakernel;

using globals = llama_1b_globals;

// ============================================================================
// RMS + QKV + ROPE + KV CACHE OPERATION
// ============================================================================
template <typename Config, typename Globals> struct rms_qkv_rope_append {
    static constexpr int opcode = OPCODE_RMS_QKV_MatVecRopeAppend;  // Opcode 1

    // ========================================================================
    // BLOCK INDEX BOUNDARIES
    // ========================================================================
    // The QKV weight matrix produces 3072 elements (2048 Q + 512 K + 512 V)
    // We process in 16-element blocks (matvec_block_size = 16)
    //
    // Total blocks: 3072 / 16 = 192 blocks
    //
    // Block ranges:
    //   Q: blocks 0-127     (indices 0-2047)
    //   K: blocks 128-159   (indices 2048-2559)
    //   V: blocks 160-191   (indices 2560-3071)

    // K starts at block 128 (2048 / 16)
    static constexpr int K_BLK_START = 2048 / Globals::matvec_block_size;

    // V starts at block 160 (2560 / 16)
    static constexpr int V_BLK_START = 2560 / Globals::matvec_block_size;

    // Expected arrivals from previous operation
    // For layer 0: No wait needed (first operation)
    // For layer 1+: Wait for previous layer's downproj
    static constexpr int EXPECTED_ARRIVAL_COUNT = 512;

    // ========================================================================
    // ROPE STORAGE IN SCRATCH SPACE
    // ========================================================================
    // RoPE cos/sin tables are 64 dims (head_dim) × 2 (cos + sin) = 128 floats
    // We store them at the end of scratch space to avoid conflicts with
    // pipeline scratch usage
    //
    // Layout:
    //   rope_cos: last 512 bytes (128 floats = 512 bytes)
    //   rope_sin: next-to-last 256 bytes (64 floats = 256 bytes)

    using rope_t = kittens::sv_fl<Globals::head_dim>;  // 64-element float vector

    // Get pointer to RoPE cosine table in scratch space
    __device__ static inline uint8_t *get_rope_cos_ptr(megakernel::state<Config> &s) {
        return (uint8_t *)s.scratch() + Config::SCRATCH_BYTES - 512;
    }

    // Get pointer to RoPE sine table in scratch space
    __device__ static inline uint8_t *get_rope_sin_ptr(megakernel::state<Config> &s) {
        return (uint8_t *)s.scratch() + Config::SCRATCH_BYTES - 256;
    }

    // Get reference to RoPE cosine vector
    __device__ static inline rope_t &get_rope_cos(megakernel::state<Config> &s) {
        return *reinterpret_cast<rope_t *>(get_rope_cos_ptr(s));
    }

    // Get reference to RoPE sine vector
    __device__ static inline rope_t &get_rope_sin(megakernel::state<Config> &s) {
        return *reinterpret_cast<rope_t *>(get_rope_sin_ptr(s));
    }

    // ========================================================================
    // INSTRUCTION PARSER
    // ========================================================================
    // Instruction format:
    //   instruction[0] = opcode (1)
    //   instruction[1] = layer_idx (0-15)
    //   instruction[2] = start_block_idx (which QKV block to start from)
    //   instruction[3] = end_block_idx (which QKV block to end at)

    struct parsed_instruction {
        int layer_idx, start_block_idx, end_block_idx, iters;

        __device__ inline parsed_instruction(
            typename Config::instruction_t &instruction) {
            layer_idx = instruction[1];          // Layer index (0-15)
            start_block_idx = instruction[2];    // Start block (0-191)
            end_block_idx = instruction[3];      // End block (0-191)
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
        // For layer 0: No wait needed (first layer uses input embeddings)
        // For layer 1+: Wait for previous layer's downproj to complete

        static __device__ inline void gmem_wait(const Globals &g,
                                                megakernel::state<Config> &s) {
            parsed_instruction inst{s};

            if (inst.layer_idx > 0) {
                // Wait for previous layer's downproj (operation 6)
                // OPCODE_DownProjResidual - 1 = 5 (downproj's barrier index)
                while (
                    *(volatile int *)&g.Bar[{inst.layer_idx - 1,
                                             OPCODE_DownProjResidual - 1, 0}] <
                    EXPECTED_ARRIVAL_COUNT) {
                    __nanosleep(Config::GMEM_SPIN_LOOP_SLEEP_NANOS);
                }
            }
        }

        // ====================================================================
        // LOAD QKV WEIGHTS
        // ====================================================================
        // Load weights for QKV projection
        //
        // Weight matrix: 3072 × 2048 (qkv_dim × hidden_dim)
        // We load in 16×512 chunks, iterating over qkv dimension

        static __device__ inline void
        load_iter(megakernel::state<Config> &s, const globals &g,
                  parsed_instruction &inst, int iter, int col_idx,
                  kittens::st_bf<16, 512> &weight_chunk,
                  kittens::semaphore &sem) {
            auto block_idx = inst.start_block_idx + iter;

            // Load QKV weight chunk: 16 output dims × 512 input dims
            // layer_idx: which transformer layer
            // block_idx: which 16-element output block (0-191 for full QKV)
            // col_idx: which 512-column chunk (0-3 for 2048 total columns)
            kittens::tma::load_async<dim::ROW, cache_policy::EVICT_FIRST>(
                weight_chunk, g.qkv_weights,
                {inst.layer_idx, block_idx, col_idx}, sem);
        }

        // ====================================================================
        // STORE WITH ROPE AND KV CACHE APPEND
        // ====================================================================
        // For each output block:
        //   1. Reduce partial results across warps
        //   2. Apply RoPE to Q and K (not V)
        //   3. Store Q to q_post_rope
        //   4. Append K and V to KV cache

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

            // Final output in bf16 format
            kittens::sv_bf<16> &qkv_proj_smem_bf =
                *reinterpret_cast<kittens::sv_bf<16> *>(output_scratch_start);

            kittens::rv_fl<16> qkv_proj, rope_cos, rope_sin;

            // ================================================================
            // STEP 2: REDUCE ACROSS WARPS
            // ================================================================
            // Sum partial results from all 16 consumer warps
            matvec_reduce<Config, kittens::sv_fl<16>, kittens::rv_fl<16>,
                          pipeline::SCRATCH_BYTES_PER_WARP>(
                output_scratch_start, qkv_proj);

            // ================================================================
            // STEP 3: WAIT FOR ROPE TABLES AND LOAD THEM
            // ================================================================
            // RoPE tables are loaded once by the loader
            // We wait for them to be ready, then load the appropriate slice
            kittens::wait(rope_arrived(s), 0);

            // Which head chunk are we processing?
            // Each head is 64 dims = 4 blocks of 16 elements
            // head_chunk ranges 0-3 (which 16-element slice within the 64-dim head)
            auto head_chunk = block_idx % 4;

            // Load the appropriate 16-element slice of cos/sin tables
            // Each slice is 16 floats = 64 bytes
            kittens::sv_fl<16> &rope_cos_sv = *reinterpret_cast<kittens::sv_fl<16> *>(
                get_rope_cos_ptr(s) + head_chunk * 64);
            kittens::sv_fl<16> &rope_sin_sv = *reinterpret_cast<kittens::sv_fl<16> *>(
                get_rope_sin_ptr(s) + head_chunk * 64);

            // Load RoPE cos/sin values into registers
            kittens::warp::load(rope_cos, rope_cos_sv);
            kittens::warp::load(rope_sin, rope_sin_sv);

            // ================================================================
            // STEP 4: APPLY ROPE (ONLY FOR Q AND K)
            // ================================================================
            // RoPE rotates pairs of dimensions:
            //   x'[i]   = x[i] * cos(θ) - x[i+1] * sin(θ)
            //   x'[i+1] = x[i] * sin(θ) + x[i+1] * cos(θ)
            //
            // Implementation:
            //   - Pair even lanes with odd lanes (0↔1, 2↔3, 4↔5, ...)
            //   - Use warp shuffle to exchange values between pairs
            //   - Apply rotation formula

            if (block_idx < V_BLK_START) {  // Only Q & K need RoPE (not V)

                // ============================================================
                // PAIR NEIGHBORS FOR ROTATION
                // ============================================================
                // For RoPE, we rotate pairs: (dim 0, dim 1), (dim 2, dim 3), ...
                //
                // Lane IDs:     0  1  2  3  4  5  ...
                // Pairs:       (0,1) (2,3) (4,5) ...
                //
                // For even lanes: fetch neighbor from lane+1
                // For odd lanes:  fetch neighbor from lane-1

                // Determine offset: +1 for even lanes, -1 for odd lanes
                int mod = (kittens::laneid() & 0b1) ? -1 : 1;

                kittens::warp::sync();

                // Shuffle to get pair neighbor's value
                // Even lanes get odd neighbor, odd lanes get even neighbor
                float pair_val =
                    __shfl_sync(MASK_ALL, qkv_proj[0][0], kittens::laneid() + mod);

                // ============================================================
                // COMPUTE ROPE ROTATION
                // ============================================================
                // RoPE formula for dimension pairs (i, i+1):
                //   even (i):   x[i]   * cos - x[i+1] * sin
                //   odd  (i+1): x[i]   * sin + x[i+1] * cos
                //
                // Unified formula:
                //   result = x[self] * cos + sign * x[pair] * sin
                //   where sign = -1 for even, +1 for odd

                if (kittens::laneid() < 16) {
                    // Apply rotation:
                    //   self * cos + (-mod) * pair * sin
                    //
                    // For even lanes (mod=+1): self*cos - pair*sin ✓
                    // For odd lanes  (mod=-1): self*cos + pair*sin ✓
                    qkv_proj[0][0] =
                        float(qkv_proj[0][0]) * rope_cos[0][0] +
                        float(-1 * mod) * float(pair_val) * rope_sin[0][0];
                }
            }

            // ================================================================
            // STEP 5: CONVERT TO BF16 AND WRITE TO SHARED MEMORY
            // ================================================================
            kittens::warp::sync();
            kittens::warp::store(qkv_proj_smem_bf, qkv_proj);
            kittens::warp::sync();

            // ================================================================
            // STEP 6: ROUTE OUTPUT TO CORRECT DESTINATION
            // ================================================================
            // Based on block_idx, determine if this is Q, K, or V
            // and store to appropriate location

            if (kittens::laneid() == 0) {

                if (block_idx < K_BLK_START) {
                    // ========================================================
                    // Q BLOCKS (0-127): Store to q_post_rope
                    // ========================================================
                    // Q is used immediately by attention_partial (operation 2)
                    // Layout: [batch, head, seq, block]
                    //         {0, 0, 0, block_idx}
                    kittens::tma::store_async<cache_policy::EVICT_LAST>(
                        g.q_post_rope, qkv_proj_smem_bf, {0, 0, 0, block_idx});

                } else if (block_idx < V_BLK_START) {
                    // ========================================================
                    // K BLOCKS (128-159): Append to KV cache
                    // ========================================================
                    // K cache layout: [layer, seq_pos, head, dim_block]
                    //
                    // Convert block_idx to (head, dim_block):
                    //   base_index = (block_idx - 128) * 16
                    //                = absolute index within K (0-511)
                    //   head_idx = base_index / 64 (8 heads)
                    //   dim_idx = (base_index % 64) / 16 (4 blocks per head)

                    int base_index =
                        (block_idx - K_BLK_START) * Globals::matvec_block_size;
                    int head_idx = base_index / Globals::head_dim;
                    int dim_idx = (base_index % Globals::head_dim) /
                                  Globals::matvec_block_size;

                    // Store to K cache at current position
                    kittens::tma::store_async<cache_policy::EVICT_LAST>(
                        g.k_cache, qkv_proj_smem_bf,
                        {inst.layer_idx, static_cast<int>(g.pos_id), head_idx,
                         dim_idx});

                } else {
                    // ========================================================
                    // V BLOCKS (160-191): Append to KV cache
                    // ========================================================
                    // V cache layout: [layer, seq_pos, head, dim_block]
                    //
                    // Same indexing as K but offset by V_BLK_START

                    int base_index =
                        (block_idx - V_BLK_START) * Globals::matvec_block_size;
                    int head_idx = base_index / Globals::head_dim;
                    int dim_idx = (base_index % Globals::head_dim) /
                                  Globals::matvec_block_size;

                    // Store to V cache at current position
                    kittens::tma::store_async<cache_policy::EVICT_LAST>(
                        g.v_cache, qkv_proj_smem_bf,
                        {inst.layer_idx, static_cast<int>(g.pos_id), head_idx,
                         dim_idx});
                }

                s.record(megakernel::TEVENT_AT_GMEM_STORE);

                // ============================================================
                // CRITICAL: FULL STORE WAIT
                // ============================================================
                // Must use full store_async_wait (not just read wait)
                // because attention_partial will read this data on other SMs
                //
                // We need GPU-wide visibility, not just local SM visibility
                kittens::tma::store_async_wait();

                // Potential fence for sequential consistency (commented out)
                // asm volatile("fence.acq_rel.gpu;\n");

                // ============================================================
                // STEP 7: UPDATE BARRIER FOR NEXT OPERATION
                // ============================================================
                // Signal that this block is complete
                // Note: barrier granularity is per 4 blocks (block_idx / 4)
                atomicAdd(&g.Bar[{inst.layer_idx, opcode - 1, block_idx / 4}],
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
                            &Globals::hidden_states,       // Input: hidden states
                            &Globals::attn_norm_weights>;  // RMSNorm weights

    // ========================================================================
    // ROPE SEMAPHORE ACCESSOR
    // ========================================================================
    // Additional semaphore beyond pipeline's semaphores
    // Used to signal when RoPE cos/sin tables have been loaded
    __device__ static inline kittens::semaphore &rope_arrived(megakernel::state<Config> &s) {
        return s.semaphores()[pipeline::SEM_COUNT];
    }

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
            // Initialize pipeline semaphores
            pipeline::init_semaphores(s);

            // Initialize additional RoPE semaphore
            // Expects 1 arrival (the RoPE table load)
            init_semaphore(rope_arrived(s), 1);

            // Return total semaphore count
            return pipeline::SEM_COUNT + 1;
        }
    };

    // ========================================================================
    // LOADER WORKER
    // ========================================================================
    struct loader {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            // ================================================================
            // LOAD ROPE TABLES (ONCE PER INSTRUCTION)
            // ================================================================
            // Only lane 0 loads RoPE tables to avoid redundant TMA requests
            if (kittens::laneid() == 0) {
                auto &rope_cos = get_rope_cos(s);
                auto &rope_sin = get_rope_sin(s);

                auto &sem = rope_arrived(s);

                // Tell semaphore to expect 2 loads (cos + sin)
                kittens::tma::expect(sem, rope_cos, rope_sin);

                // Load cosine table for current position
                // RoPE tables indexed by position: g.pos_id
                // Layout: [batch, head, seq_pos, dim]
                kittens::tma::load_async<cache_policy::EVICT_LAST>(
                    rope_cos, g.rope_cos, {0, 0, static_cast<int>(g.pos_id), 0},
                    sem);

                // Load sine table for current position
                kittens::tma::load_async<cache_policy::EVICT_LAST>(
                    rope_sin, g.rope_sin, {0, 0, static_cast<int>(g.pos_id), 0},
                    sem);
            }

            // ================================================================
            // LOAD QKV WEIGHTS
            // ================================================================
            parsed_instruction inst{s};
            // Pipeline loader handles QKV weight loading and RMS weights
            pipeline::loader_loop(s, g, inst.layer_idx);
        }
    };

    // ========================================================================
    // LAUNCHER WORKER
    // ========================================================================
    struct launcher {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            parsed_instruction inst{s};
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
            // 3. Matrix-vector product (hidden × qkv_weights)
            pipeline::consumer_loop(s, g);
        }
    };

    // ========================================================================
    // STORER WORKER
    // ========================================================================
    struct storer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            // Uses 4 full pages for outputs (Q + K + V)
            // Standard storing loop with RoPE application and cache append
            pipeline::storer_loop(s, g);
        }
    };
};

// ============================================================================
// USAGE IN LLAMA FORWARD PASS
// ============================================================================
//
// This is Operation 1, the first operation in each transformer layer:
//
//   For each layer (0-15):
//     1. rms_qkv_rope_append ← This operation ★
//        - RMSNorm(hidden_states)
//        - Q, K, V = QKV_proj(hidden_norm)
//        - Q_rope = RoPE(Q, pos)
//        - K_rope = RoPE(K, pos)
//        - Append K_rope, V to KV cache
//        - Store Q_rope for attention
//
//     2. attention_partial
//        - Compute attention scores using Q and cached K
//
//     3. attention_reduction
//        - Reduce attention and multiply by V
//
//     4. o_proj (+ residual)
//        - Project attention output back to hidden dim
//
//     5-6. MLP block
//        - Feed-forward network
//
// ============================================================================
// GROUPED QUERY ATTENTION (GQA) DETAILS
// ============================================================================
//
// Standard Multi-Head Attention (MHA):
//   - 32 Q heads × 64 dims = 2048
//   - 32 K heads × 64 dims = 2048
//   - 32 V heads × 64 dims = 2048
//   Total KV: 4096 elements per token
//
// Grouped Query Attention (GQA):
//   - 32 Q heads × 64 dims = 2048
//   - 8 K heads × 64 dims = 512
//   - 8 V heads × 64 dims = 512
//   Total KV: 1024 elements per token (4x reduction!)
//
// How it works:
//   - Group Q heads: [0-3] use KV head 0, [4-7] use KV head 1, ...
//   - Each KV head is shared across 4 Q heads
//   - Attention still computed per Q head, but with shared K/V
//
// Benefits:
//   - 4x smaller KV cache → 4x longer context for same memory
//   - Minimal quality degradation (empirically verified)
//   - Critical for long-context LLMs
//
// LLaMA 1B KV cache size (sequence length 2048):
//   - Per token: 1024 bf16 elements = 2KB
//   - Per layer: 2048 tokens × 2KB = 4MB
//   - All 16 layers: 16 × 4MB = 64MB
//
//   (Compare to MHA: 256MB for same context!)
//
// ============================================================================
// ROPE MATHEMATICS
// ============================================================================
//
// Rotary Position Embedding (RoPE) encodes position by rotating the
// representation in a 2D subspace.
//
// For each pair of dimensions (2i, 2i+1):
//
//   θ_i = pos / (10000^(2i/d))
//
//   [x'_{2i}  ]   [cos(θ_i)  -sin(θ_i)] [x_{2i}  ]
//   [x'_{2i+1}] = [sin(θ_i)   cos(θ_i)] [x_{2i+1}]
//
// Where:
//   - pos: Token position in sequence (0, 1, 2, ...)
//   - i: Dimension pair index (0, 1, 2, ..., 31 for 64-dim head)
//   - d: Head dimension (64)
//   - θ_i: Rotation angle (varies by position and dimension)
//
// Precomputed tables:
//   - cos_table[pos][i] = cos(θ_i)
//   - sin_table[pos][i] = sin(θ_i)
//
// Why RoPE works for relative position:
//   - Dot product after RoPE depends only on relative distance
//   - q(pos_q) · k(pos_k) is a function of (pos_q - pos_k)
//   - Naturally decays with distance (like Gaussian kernel)
//
// ============================================================================
// IMPLEMENTATION DETAILS
// ============================================================================
//
// Pair Rotation Logic:
//   The RoPE implementation uses warp shuffle for efficiency:
//
//   1. Each thread holds one dimension value
//   2. Threads are paired: (0,1), (2,3), (4,5), ...
//   3. Shuffle exchanges values between pairs
//   4. Each thread computes rotated value using pair neighbor
//
//   Example for threads 0 and 1:
//     Thread 0 (even):
//       - Has x[0], receives x[1] via shuffle
//       - Computes: x'[0] = x[0]*cos - x[1]*sin
//
//     Thread 1 (odd):
//       - Has x[1], receives x[0] via shuffle
//       - Computes: x'[1] = x[0]*sin + x[1]*cos
//
// V doesn't need RoPE:
//   - Only Q and K need positional information for attention scores
//   - V represents content, not queries or keys
//   - Applying RoPE to V would be wasteful
//
// ============================================================================
// KV CACHE MANAGEMENT
// ============================================================================
//
// Cache layout: [num_layers, max_seq_len, num_kv_heads, head_dim]
//              [16, 2048, 8, 64] for LLaMA 1B
//
// Indexing:
//   - layer_idx: Which transformer layer (0-15)
//   - pos_id: Current sequence position (0, 1, 2, ...)
//   - head_idx: Which KV head (0-7)
//   - dim_idx: Which dimension block within head
//
// Autoregressive generation:
//   Step 0 (prompt): Process all prompt tokens, fill cache
//   Step 1: Generate token 1, append to cache at pos_id=N
//   Step 2: Generate token 2, append to cache at pos_id=N+1
//   ...
//
// Cache reuse:
//   - Attention reads: K[:pos_id+1], V[:pos_id+1]
//   - No recomputation of previous tokens
//   - Critical for inference efficiency
//
// ============================================================================
// PERFORMANCE CHARACTERISTICS
// ============================================================================
//
// Computational cost (single token):
//   - RMSNorm: 2048 elements → ~100 cycles
//   - QKV projection: 2048 × 3072 = 6.3M multiply-adds → ~12.6M FLOPs
//   - RoPE: 2560 rotations (Q+K) → ~20K cycles
//   - Total: ~12.6M FLOPs + overhead
//
// Memory cost:
//   - QKV weights: 3072 × 2048 × 2 bytes = 12.6MB
//   - Hidden states: 2048 × 2 bytes = 4KB
//   - QKV output: 3072 × 2 bytes = 6KB
//   - RoPE tables: 64 × 2 × 4 bytes = 512 bytes
//
// Bottleneck: Weight loading from HBM
//   - 12.6MB / 3 TB/s = 4.2 μs (ideal)
//   - Actual: ~5-6 μs (includes overhead)
//   - Compute time: ~1 μs (if fully utilizing tensor cores)
//
// Optimization opportunities:
//   1. Fused QKV loading: Load all QKV weights in one TMA
//   2. Overlapped RoPE: Apply RoPE while loading next blocks
//   3. Quantized weights: int8 QKV weights → 2x bandwidth reduction
//   4. Cached RoPE: Precompute for common sequence positions
//
// ============================================================================
// CORRECTNESS NOTES
// ============================================================================
//
// Critical synchronization points:
//
// 1. RoPE table wait (line 94):
//    - Must wait for RoPE cos/sin before applying rotation
//    - Semaphore ensures loader has completed TMA
//
// 2. Warp sync before shuffle (line 110):
//    - __shfl_sync requires all threads in warp to participate
//    - Ensures pair values are ready
//
// 3. Full store wait (line 156):
//    - Must use store_async_wait(), not store_async_read_wait()
//    - Other SMs will read this data in attention_partial
//    - Need GPU-wide visibility guarantee
//
// 4. Barrier update (line 161):
//    - Atomic add signals completion to next operation
//    - Granularity: per 4 blocks (reduces contention)
//
// ============================================================================

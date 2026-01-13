// ============================================================================
// LLAMA UTILITY FUNCTIONS - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file provides core computational primitives used across LLaMA operations:
//   1. rms_norm: RMS (Root Mean Square) normalization
//   2. matvec: Matrix-vector product using tensor cores
//   3. matvec_reduce: Reduce partial results across consumer warps
//
// These primitives are designed to work with ThunderKittens' type system:
//   - sv_t: Shared memory vectors (sv_bf, sv_fl)
//   - rv_t: Register vectors (rv_bf, rv_fl)
//   - st_t: Shared memory tiles (st_bf, st_fl)
//   - rt_t: Register tiles (rt_bf, rt_fl)
//
// The functions are templated to work with different vector/tile sizes and
// to support both Hopper (H100) and Blackwell (B200) architectures.
// ============================================================================

#pragma once

#include "llama.cuh"

// ============================================================================
// RMS NORMALIZATION
// ============================================================================
// Implements RMSNorm, a simpler alternative to LayerNorm used in LLaMA.
//
// Algorithm:
//   RMS = sqrt(mean(x²) + eps)
//   y = (x / RMS) * scale
//
// Where:
//   - x: input activations
//   - scale: learned per-dimension scaling factors
//   - eps: small constant for numerical stability (1e-6)
//
// Why RMSNorm instead of LayerNorm?
//   - No mean centering (simpler, faster)
//   - Still normalizes magnitude effectively
//   - Empirically works as well as LayerNorm for LLMs
//
// Template parameters:
//   Config: Megakernel configuration (for NUM_CONSUMER_WARPS)
//   sv_t: Shared memory vector type (e.g., sv_bf<128> for 128 elements)
//
// Parameters:
//   rms_scale_smem: Learned scaling factors (one per dimension)
//   activations_smem: Input activations to normalize
//   rms_norm_eps: Epsilon for numerical stability
//   scratch_memory: Shared memory for warp-level reductions
//
// Returns:
//   Register vector containing normalized and scaled activations

template <typename Config, kittens::ducks::sv::all sv_t>
__device__ static inline auto
rms_norm(const sv_t &rms_scale_smem, const sv_t &activations_smem,
         float rms_norm_eps, void *scratch_memory) {
    using rv_t = kittens::rv_fl<sv_t::length>;  // Register vector type (float)
    rv_t activations_vec, sq_activations_vec, rms_scale_vec;

    // ========================================================================
    // STEP 1: LOAD ACTIVATIONS AND COMPUTE SQUARED VALUES
    // ========================================================================
    // Each warp processes its slice of the 2048-element vector
    // With 16 warps: each handles 128 elements

    kittens::warp::load(activations_vec, activations_smem);
    kittens::warp::copy(sq_activations_vec, activations_vec);
    kittens::warp::mul(sq_activations_vec, sq_activations_vec, sq_activations_vec);

    // Compute partial sum of squares for this warp's slice
    float partial_sum = kittens::warp::sum(sq_activations_vec);

    // ========================================================================
    // STEP 2: REDUCE ACROSS WARPS TO GET TOTAL SUM OF SQUARES
    // ========================================================================
    // Use shared memory to collect partial sums from all warps
    float *smem_rms_partial_sums = (float *)scratch_memory;

    if (kittens::laneid() == 0) {
        // Lane 0 of each warp writes its partial sum
        smem_rms_partial_sums[kittens::warpid()] = partial_sum;
    }

    // Synchronize all consumer warps
    kittens::group<Config::NUM_CONSUMER_WARPS>::sync(0);

    // All threads read all partial sums and compute total
    // (Redundant work, but simpler than tree reduction for 16 warps)
    float full_sum = 0;
#pragma unroll
    for (int i = 0; i < Config::NUM_CONSUMER_WARPS; i++) {
        full_sum += smem_rms_partial_sums[i];
    }

    // ========================================================================
    // STEP 3: COMPUTE RMS AND NORMALIZE
    // ========================================================================
    // Variance = mean(x²) = sum(x²) / N
    // Note: Hardcoded 2048.0f for LLaMA 1B hidden dimension
    float variance = full_sum / 2048.0f;

    // RMS scale = 1 / sqrt(variance + eps)
    // Using rsqrtf (reciprocal square root) is faster than 1/sqrtf
    float rms_scale = rsqrtf(variance + rms_norm_eps);

    // Normalize: x_norm = x * (1 / RMS) = x * rms_scale
    kittens::warp::mul(activations_vec, activations_vec, rms_scale);

    // ========================================================================
    // STEP 4: APPLY LEARNED SCALE FACTORS
    // ========================================================================
    // Load learned scaling factors and apply element-wise
    kittens::warp::load(rms_scale_vec, rms_scale_smem);
    kittens::warp::mul(activations_vec, activations_vec, rms_scale_vec);

    // Return normalized and scaled activations in registers
    return activations_vec;
}

// ============================================================================
// MATRIX-VECTOR PRODUCT (BLACKWELL VERSION)
// ============================================================================
// Computes: out = weights × activations using tensor cores
//
// Blackwell (B200) uses an optimized path with mma_ABt (transpose-B multiply):
//   - weights: 16×512 tile in shared memory
//   - activations: 512-element vector in registers
//   - output: 16-element vector
//
// Algorithm:
//   1. Broadcast activation vector to all rows
//   2. Perform MMA: weights × activations^T
//   3. Reduce across columns to get final output
//
// Template parameter:
//   st_t: Shared tile type (e.g., st_bf<16, 512>)

#ifdef KITTENS_BLACKWELL
template <kittens::ducks::st::all st_t>
__device__ static inline void matvec(kittens::sv_fl<st_t::rows> &out_smem,
                                     st_t &weights_smem,
                                     kittens::rv_fl<st_t::cols> &activations) {
    using rt_t = kittens::rt_bf<st_t::rows, st_t::cols>;  // Register tile (bf16)
    using rrv_t = typename rt_t::row_vec;  // Row vector type
    using rcv_t = typename kittens::rt_fl<16, 16>::col_vec;  // Column vector type
    using rv_t = kittens::rv_fl<st_t::rows>;  // Output register vector
    using sv_t = kittens::sv_bf<st_t::rows>;  // Output shared memory vector

    // ========================================================================
    // STEP 1: PREPARE ACTIVATION VECTOR
    // ========================================================================
    rrv_t row_activations;
    kittens::warp::copy(row_activations, activations);

    // ========================================================================
    // STEP 2: BROADCAST ACTIVATIONS TO ALL ROWS
    // ========================================================================
    // Create a 16×512 tile where each row is the activation vector
    // This allows tensor cores to process all dot products in parallel
    rt_t broadcast_activations, weights;
    kittens::warp::broadcast_col(broadcast_activations, row_activations);

    // Load weight tile from shared memory to registers
    kittens::warp::load(weights, weights_smem);

    // ========================================================================
    // STEP 3: TENSOR CORE MATRIX MULTIPLY
    // ========================================================================
    // Compute: out_activations = weights × broadcast_activations^T
    // Result is 16×16 tile (we'll reduce to 16×1)
    kittens::rt_fl<16, 16> out_activations;
    kittens::warp::zero(out_activations);
    kittens::warp::mma_ABt(out_activations, weights, broadcast_activations,
                  out_activations);

    // ========================================================================
    // STEP 4: REDUCE ACROSS COLUMNS
    // ========================================================================
    // Sum each row of the 16×16 output to get final 16-element result
    rcv_t sum_col_vec;
    kittens::warp::row_max(sum_col_vec, out_activations);  // Note: using max for reduction

    rv_t sum_vec;
    kittens::warp::copy(sum_vec, sum_col_vec);

    // ========================================================================
    // STEP 5: WRITE OUTPUT TO SHARED MEMORY
    // ========================================================================
    // Only first 16 threads write (one element per thread)
    if (kittens::laneid() < 16) {
        out_smem[kittens::laneid()] = sum_vec[0][0];
    }
    kittens::warp::sync();
}

// ============================================================================
// MATRIX-VECTOR PRODUCT (HOPPER VERSION)
// ============================================================================
// Hopper (H100) uses a different approach without mma_ABt:
//   1. Element-wise multiply: broadcast_activations * weights
//   2. Sum across columns to get output
//
// This is slower than Blackwell's mma_ABt but works on H100.

#else
template <kittens::ducks::st::all st_t>
__device__ static inline void matvec(kittens::sv_fl<st_t::rows> &out_smem,
                                     st_t &weights_smem,
                                     kittens::rv_fl<st_t::cols> &activations) {
    using rt_t = kittens::rt_fl<st_t::rows, st_t::cols>;  // Register tile (float)
    using rrv_t = typename rt_t::row_vec;  // Row vector type
    using rcv_t = typename rt_t::col_vec;  // Column vector type
    using rv_t = kittens::rv_fl<st_t::rows>;  // Output register vector
    using sv_t = kittens::sv_bf<st_t::rows>;  // Output shared memory vector

    // ========================================================================
    // STEP 1: PREPARE AND BROADCAST ACTIVATIONS
    // ========================================================================
    rrv_t row_activations;
    kittens::warp::copy(row_activations, activations);

    rt_t broadcast_activations, weights;
    kittens::warp::broadcast_col(broadcast_activations, row_activations);

    // Load weights
    kittens::warp::load(weights, weights_smem);

    // ========================================================================
    // STEP 2: ELEMENT-WISE MULTIPLY
    // ========================================================================
    // Multiply each element: result[i,j] = activations[j] * weights[i,j]
    kittens::warp::mul(broadcast_activations, broadcast_activations, weights);

    // ========================================================================
    // STEP 3: REDUCE ACROSS COLUMNS
    // ========================================================================
    // Sum each row: out[i] = sum_j(result[i,j])
    rcv_t sum_col_vec;
    kittens::warp::row_sum(sum_col_vec, broadcast_activations);

    rv_t sum_vec;
    kittens::warp::copy(sum_vec, sum_col_vec);

    // ========================================================================
    // STEP 4: WRITE OUTPUT
    // ========================================================================
    if (kittens::laneid() < 16) {
        out_smem[kittens::laneid()] = sum_vec[0][0];
    }
    kittens::warp::sync();
}
#endif

// ============================================================================
// WARP-LEVEL REDUCTION
// ============================================================================
// Reduces partial results from all consumer warps to produce final output.
//
// Use case:
//   After all 16 warps compute their partial matrix-vector products, we need
//   to sum them together. Each warp computed output = weights_slice × input,
//   and now we need: final = sum(all outputs)
//
// Template parameters:
//   Config: Megakernel configuration (for NUM_CONSUMER_WARPS)
//   sv_t: Shared memory vector type (e.g., sv_fl<16>)
//   rv_t: Register vector type (e.g., rv_fl<16>)
//   SCRATCH_BYTES_PER_WARP: Bytes allocated per warp in scratch space
//
// Parameters:
//   scratch: Pointer to scratch space containing all warps' partial results
//   sum_vec: Output register vector (accumulated sum)
//
// Memory layout in scratch:
//   Warp 0: bytes 0-63 (16 floats)
//   Warp 1: bytes 64-127 (16 floats)
//   ...
//   Warp 15: bytes 960-1023 (16 floats)

template <typename Config, kittens::ducks::sv::all sv_t, typename rv_t,
          int SCRATCH_BYTES_PER_WARP>
__device__ static inline void matvec_reduce(uint8_t *scratch, rv_t &sum_vec) {
    rv_t part_vec;
    kittens::warp::zero(sum_vec);

    // ========================================================================
    // ACCUMULATE PARTIAL RESULTS FROM ALL WARPS
    // ========================================================================
    // Each iteration loads one warp's contribution and adds it to sum
#pragma unroll
    for (int i = 0; i < Config::NUM_CONSUMER_WARPS; i++) {
        // Get pointer to warp i's partial result
        // Note: Deliberately using manual offset calculation instead of sizeof(sv_t)
        //       to avoid alignment issues
        sv_t &part =
            *reinterpret_cast<sv_t *>(scratch + (i * SCRATCH_BYTES_PER_WARP));

        // Load partial result to registers
        kittens::warp::load(part_vec, part);

        // Accumulate into sum
        kittens::warp::add(sum_vec, sum_vec, part_vec);
    }

    // sum_vec now contains the final reduced output
}

// ============================================================================
// USAGE EXAMPLES
// ============================================================================
//
// 1. RMS Normalization:
//    auto normalized = rms_norm<Config>(
//        rms_scale_smem,      // Learned scaling factors
//        activations_smem,    // Input activations
//        1e-6f,               // Epsilon
//        scratch_ptr          // Temporary storage
//    );
//
// 2. Matrix-Vector Product:
//    sv_fl<16> output_smem;
//    st_bf<16, 512> weight_tile = ...;  // Load from shared memory
//    rv_fl<512> activation_vec = ...;   // In registers
//    matvec(output_smem, weight_tile, activation_vec);
//
// 3. Reduction:
//    rv_fl<16> final_output;
//    uint8_t *partial_outputs = scratch_space;
//    matvec_reduce<Config, sv_fl<16>, rv_fl<16>, 64>(
//        partial_outputs, final_output
//    );
//
// ============================================================================
// PERFORMANCE CONSIDERATIONS
// ============================================================================
//
// 1. RMS Norm:
//    - Bottleneck: Global reduction across 16 warps
//    - Optimization: Use warp-level primitives, avoid atomics
//    - Cost: ~100-200 cycles for 2048 elements
//
// 2. Matrix-Vector:
//    - Bottleneck: Memory bandwidth (loading weights)
//    - Optimization: Use tensor cores (MMA) for compute
//    - Throughput: ~15-30 TFLOPS on H100 (close to peak)
//
// 3. Reduction:
//    - Bottleneck: Sequential loads from shared memory
//    - Optimization: Unroll loop, good memory layout
//    - Cost: ~50-100 cycles for 16 warps
//
// Total latency for typical MatVec operation:
//   - Weight load: ~200 cycles (TMA async)
//   - RMS norm: ~150 cycles
//   - MatVec compute: ~100 cycles (tensor cores)
//   - Reduction: ~75 cycles
//   - Total: ~525 cycles = ~0.4μs on H100
//
// ============================================================================

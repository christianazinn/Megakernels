// Copied from demos/low-latency-llama/utils.cuh
// Utilities for RMSNorm, matvec operations, and warp-level reductions

#pragma once

#include "rwkv7.cuh"

template <typename Config, kittens::ducks::sv::all sv_t>
__device__ static inline auto
rms_norm(const sv_t &rms_scale_smem, const sv_t &activations_smem,
         float rms_norm_eps, void *scratch_memory) {
    using rv_t = kittens::rv_fl<sv_t::length>;
    rv_t activations_vec, sq_activations_vec, rms_scale_vec;

    kittens::warp::load(activations_vec, activations_smem);
    kittens::warp::copy(sq_activations_vec, activations_vec);
    kittens::warp::mul(sq_activations_vec, sq_activations_vec, sq_activations_vec);
    float partial_sum = kittens::warp::sum(sq_activations_vec);

    float *smem_rms_partial_sums = (float *)scratch_memory;
    if (kittens::laneid() == 0) {
        smem_rms_partial_sums[kittens::warpid()] = partial_sum;
    }
    kittens::group<Config::NUM_CONSUMER_WARPS>::sync(0);

    float full_sum = 0;
#pragma unroll
    for (int i = 0; i < Config::NUM_CONSUMER_WARPS; i++) {
        full_sum += smem_rms_partial_sums[i];
    }

    float variance = full_sum / 2048.0f;
    float rms_scale = rsqrtf(variance + rms_norm_eps);

    kittens::warp::mul(activations_vec, activations_vec, rms_scale);
    kittens::warp::load(rms_scale_vec, rms_scale_smem);
    kittens::warp::mul(activations_vec, activations_vec, rms_scale_vec);

    return activations_vec;
}

#ifdef KITTENS_BLACKWELL
template <kittens::ducks::st::all st_t>
__device__ static inline void matvec(kittens::sv_fl<st_t::rows> &out_smem,
                                     st_t &weights_smem,
                                     kittens::rv_fl<st_t::cols> &activations) {
    using rt_t = kittens::rt_bf<st_t::rows, st_t::cols>;
    using rrv_t = typename rt_t::row_vec;
    using rcv_t = typename kittens::rt_fl<16, 16>::col_vec;
    using rv_t = kittens::rv_fl<st_t::rows>;
    using sv_t = kittens::sv_bf<st_t::rows>;

    rrv_t row_activations;
    kittens::warp::copy(row_activations, activations);

    rt_t broadcast_activations, weights;
    kittens::warp::broadcast_col(broadcast_activations, row_activations);
    kittens::warp::load(weights, weights_smem);
    kittens::rt_fl<16, 16> out_activations;
    kittens::warp::zero(out_activations);
    kittens::warp::mma_ABt(out_activations, weights, broadcast_activations,
                  out_activations);
    rcv_t sum_col_vec;
    kittens::warp::row_max(sum_col_vec, out_activations);

    rv_t sum_vec;
    kittens::warp::copy(sum_vec, sum_col_vec);

    if (kittens::laneid() < 16) {
        out_smem[kittens::laneid()] = sum_vec[0][0];
    }
    kittens::warp::sync();
}
#else
template <kittens::ducks::st::all st_t>
__device__ static inline void matvec(kittens::sv_fl<st_t::rows> &out_smem,
                                     st_t &weights_smem,
                                     kittens::rv_fl<st_t::cols> &activations) {
    using rt_t = kittens::rt_fl<st_t::rows, st_t::cols>;
    using rrv_t = typename rt_t::row_vec;
    using rcv_t = typename rt_t::col_vec;
    using rv_t = kittens::rv_fl<st_t::rows>;
    using sv_t = kittens::sv_bf<st_t::rows>;

    rrv_t row_activations;
    kittens::warp::copy(row_activations, activations);

    rt_t broadcast_activations, weights;
    kittens::warp::broadcast_col(broadcast_activations, row_activations);
    kittens::warp::load(weights, weights_smem);
    kittens::warp::mul(broadcast_activations, broadcast_activations, weights);
    rcv_t sum_col_vec;
    kittens::warp::row_sum(sum_col_vec, broadcast_activations);

    rv_t sum_vec;
    kittens::warp::copy(sum_vec, sum_col_vec);

    if (kittens::laneid() < 16) {
        out_smem[kittens::laneid()] = sum_vec[0][0];
    }
    kittens::warp::sync();
}
#endif

template <typename Config, kittens::ducks::sv::all sv_t, typename rv_t,
          int SCRATCH_BYTES_PER_WARP>
__device__ static inline void matvec_reduce(uint8_t *scratch, rv_t &sum_vec) {
    rv_t part_vec;
    kittens::warp::zero(sum_vec);

#pragma unroll
    for (int i = 0; i < Config::NUM_CONSUMER_WARPS; i++) {
        sv_t &part =
            *reinterpret_cast<sv_t *>(scratch + (i * SCRATCH_BYTES_PER_WARP));

        kittens::warp::load(part_vec, part);
        kittens::warp::add(sum_vec, sum_vec, part_vec);
    }
}

// ============================================================================
// LAYER NORMALIZATION
// ============================================================================
// LayerNorm differs from RMSNorm by requiring TWO reduction passes:
//   1. First pass: compute mean
//   2. Second pass: compute variance around that mean
//   3. Then normalize: (x - mean) / sqrt(variance + eps) * scale + bias
//
// PARALLELIZATION STRATEGY (for hidden_dim=2048, 16 consumer warps):
//   - Each warp handles 128 elements (2048 / 16)
//   - Each thread handles 4 elements (128 / 32)
//
//   Pass 1: Compute Mean
//     [Per-warp] Each warp sums its 128 elements → partial_sum
//     [Sync] Lane 0 writes partial_sum to shared memory
//     [Barrier] Wait for all 16 warps
//     [Broadcast] All threads compute full_sum / hidden_dim = mean
//
//   Pass 2: Compute Variance
//     [Per-warp] Each warp computes sum((x - mean)^2) over its 128 elements
//     [Sync] Lane 0 writes partial_variance_sum to shared memory
//     [Barrier] Wait for all 16 warps
//     [Broadcast] All threads compute variance = full_variance_sum / hidden_dim
//
//   Normalize:
//     [Per-warp] Each warp normalizes its 128 elements in parallel
//
// SCRATCH MEMORY LAYOUT:
//   scratch[0..15]:    partial sums for mean reduction (pass 1)
//   scratch[16..31]:   partial variance sums (pass 2)
//   Total: 32 floats = 128 bytes
//
// PERFORMANCE NOTES:
//   - 2× more barriers than RMSNorm (but same total work)
//   - Second reduction reuses activations already in registers
//   - More expensive than RMSNorm but required for some architectures
// ============================================================================

template <typename Config, kittens::ducks::sv::all sv_t>
__device__ static inline auto
layer_norm(const sv_t &scale_smem, const sv_t &bias_smem,
           const sv_t &activations_smem, float layer_norm_eps,
           void *scratch_memory, int hidden_dim) {
    using rv_t = kittens::rv_fl<sv_t::length>;
    rv_t activations_vec, centered_vec, variance_vec, scale_vec, bias_vec;

    // ========================================================================
    // PASS 1: COMPUTE MEAN
    // ========================================================================
    // Each warp loads its slice of the input vector
    // For hidden_dim=2048, 16 warps: each warp gets 128 elements

    kittens::warp::load(activations_vec, activations_smem);

    // Warp-level reduction: sum 128 elements → 1 scalar per warp
    // Uses shuffle-based tree reduction (log2(128) = 7 rounds)
    float partial_sum = kittens::warp::sum(activations_vec);

    // Lane 0 of each warp writes to shared memory
    float *smem_partial_sums = (float *)scratch_memory;
    if (kittens::laneid() == 0) {
        smem_partial_sums[kittens::warpid()] = partial_sum;
    }

    // Barrier: wait for all consumer warps to finish pass 1
    kittens::group<Config::NUM_CONSUMER_WARPS>::sync(0);

    // Cross-warp reduction: all threads sum the 16 partial sums
    // This is broadcast (redundant computation) because 16 adds is trivial
    float full_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < Config::NUM_CONSUMER_WARPS; i++) {
        full_sum += smem_partial_sums[i];
    }

    // Compute mean (broadcast to all threads)
    float mean = full_sum / static_cast<float>(hidden_dim);

    // ========================================================================
    // PASS 2: COMPUTE VARIANCE
    // ========================================================================
    // Center the activations: x_centered = x - mean
    // activations_vec is still in registers from pass 1!
    kittens::warp::copy(centered_vec, activations_vec);
    kittens::warp::sub(centered_vec, centered_vec, mean);  // x - mean

    // Compute squared differences
    kittens::warp::copy(variance_vec, centered_vec);
    kittens::warp::mul(variance_vec, variance_vec, variance_vec);  // (x - mean)^2

    // Warp-level reduction: sum 128 squared differences → 1 scalar per warp
    float partial_variance_sum = kittens::warp::sum(variance_vec);

    // Lane 0 writes to second half of shared memory scratch
    float *smem_partial_variances = smem_partial_sums + Config::NUM_CONSUMER_WARPS;
    if (kittens::laneid() == 0) {
        smem_partial_variances[kittens::warpid()] = partial_variance_sum;
    }

    // Barrier: wait for all consumer warps to finish pass 2
    kittens::group<Config::NUM_CONSUMER_WARPS>::sync(0);

    // Cross-warp reduction: all threads sum the 16 partial variances
    float full_variance_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < Config::NUM_CONSUMER_WARPS; i++) {
        full_variance_sum += smem_partial_variances[i];
    }

    // Compute variance and normalization scale
    float variance = full_variance_sum / static_cast<float>(hidden_dim);
    float norm_scale = rsqrtf(variance + layer_norm_eps);  // 1 / sqrt(variance + eps)

    // ========================================================================
    // NORMALIZE
    // ========================================================================
    // Apply normalization: (x - mean) / sqrt(variance + eps)
    // centered_vec already has (x - mean), so just scale it
    kittens::warp::mul(centered_vec, centered_vec, norm_scale);

    // Apply learned affine transformation: y = scale * x_norm + bias
    kittens::warp::load(scale_vec, scale_smem);
    kittens::warp::load(bias_vec, bias_smem);

    kittens::warp::mul(centered_vec, centered_vec, scale_vec);  // scale * x_norm
    kittens::warp::add(centered_vec, centered_vec, bias_vec);   // + bias

    return centered_vec;
}

// ============================================================================
// WORK BREAKDOWN COMPARISON: RMSNorm vs LayerNorm
// ============================================================================
//
// For hidden_dim=2048, 16 consumer warps, 32 threads/warp:
//
// RMSNorm:
//   Per-thread work:
//     - Load 4 elements
//     - Square 4 elements
//     - Accumulate 4 values
//     - Shuffle reduction (7 rounds)
//     - Add 16 partial sums
//     - Compute rsqrt(variance + eps)
//     - Normalize 4 elements
//     - Scale by learned weight (4 muls)
//   Total: ~40 ops/thread
//   Barriers: 1
//
// LayerNorm:
//   Per-thread work:
//     - Load 4 elements
//     - Accumulate 4 values (mean pass)
//     - Shuffle reduction (7 rounds)
//     - Add 16 partial sums
//     - Subtract mean from 4 elements
//     - Square 4 centered values
//     - Accumulate 4 squared values
//     - Shuffle reduction (7 rounds)
//     - Add 16 partial variances
//     - Compute rsqrt(variance + eps)
//     - Normalize 4 elements
//     - Scale and bias (4 muls + 4 adds)
//   Total: ~60 ops/thread (50% more than RMSNorm)
//   Barriers: 2 (2× synchronization overhead)
//
// PERFORMANCE IMPACT:
//   LayerNorm is ~1.5-2× slower than RMSNorm due to:
//     - Extra reduction pass (doubles barrier overhead)
//     - Additional arithmetic (centering, bias)
//     - No benefit from skipping mean computation
//
// ============================================================================

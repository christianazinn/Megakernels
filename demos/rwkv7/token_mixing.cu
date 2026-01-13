// ============================================================================
// RWKV TOKEN MIXING OPERATION
// ============================================================================
//
// This operation implements RWKV's token mixing mechanism:
//   For each parameter (r, w, k, v, a, g):
//     xx = x_prev - x_curr
//     out = x_curr + xx * param
//
// This creates a learnable interpolation between current and previous tokens,
// allowing the model to control information flow across time.
//
// MEGAKERNEL INTEGRATION:
//   - Uses all 16 consumer warps to process different dimensions in parallel
//   - Element-wise operations map directly to ThunderKittens warp primitives
//   - No shared memory staging needed (direct register computation)
//   - Storer signals completion via barrier for next operation
// ============================================================================

#include "rwkv7.cuh"
#include "utils.cuh"

using namespace kittens;
using namespace megakernel;

using globals = rwkv7_1b5_globals;

template <typename Config, typename Globals>
struct rwkv_token_mixing {
    static constexpr int opcode = OPCODE_TOKEN_MIXING;

    // Each consumer warp processes a slice of the hidden dimension
    static constexpr int DIM_PER_WARP = Globals::hidden_dim / Config::NUM_CONSUMER_WARPS;

    // ========================================================================
    // INSTRUCTION PARSING
    // ========================================================================
    // Extract operation-specific parameters from the 128-byte instruction

    struct parsed_instruction {
        int layer_idx;    // Which layer (0 to num_layers-1)
        int timestep;     // Current position in sequence

        __device__ inline parsed_instruction(
            typename Config::instruction_t &instruction) {
            layer_idx = instruction[1];
            timestep = instruction[2];
        }

        __device__ inline parsed_instruction(megakernel::state<Config> &s)
            : parsed_instruction(s.instruction()) {}
    };

    // ========================================================================
    // CONTROLLER
    // ========================================================================
    // Manages page allocation and semaphore initialization

    struct controller {
        // Page allocation: return identity mapping (no pages needed for pure compute)
        static __device__ int release_lid(
            const Globals &g,
            typename Config::instruction_t &instruction,
            int &query) {
            return query;  // Identity: logical page = physical page
        }

        // No custom semaphores needed for this operation
        static __device__ int init_semaphores(
            const Globals &g,
            megakernel::state<Config> &s) {
            return 0;  // Return number of semaphores used
        }
    };

    // ========================================================================
    // LOADER
    // ========================================================================
    // Typically loads data from global to shared memory
    // Token mixing doesn't need staging, so just release pages immediately

    struct loader {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            // No TMA loads needed - consumer loads directly to registers
            // Release all pages immediately so they can be used by other operations
            if (laneid() < Config::NUM_PAGES) {
                auto pid = s.pid(laneid());
                s.wait_page_ready(pid);
                s.finish_page(pid, Config::NUM_CONSUMER_WARPS);
            }
        }
    };

    // ========================================================================
    // LAUNCHER
    // ========================================================================
    // Coordinates tensor core operations (not needed for element-wise ops)

    struct launcher {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
#ifdef KITTENS_BLACKWELL
            // Signal tensor cores ready (required on Blackwell even if not using them)
            if (laneid() == 0) {
                s.wait_tensor_ready();
                arrive(s.tensor_finished, Config::NUM_CONSUMER_WARPS);
            }
#endif
        }
    };

    // ========================================================================
    // CONSUMER
    // ========================================================================
    // The core computation: performs token mixing in parallel across warps

    struct consumer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            parsed_instruction inst{s};

            // Each warp handles a different slice of the hidden dimension
            // Warp 0: dims [0, DIM_PER_WARP)
            // Warp 1: dims [DIM_PER_WARP, 2*DIM_PER_WARP)
            // ...
            int warp_id = warpid();
            int dim_offset = warp_id * DIM_PER_WARP;

            // Define register vector types for this warp's slice
            using rv_t = rv_fl<DIM_PER_WARP>;
            rv_t x_curr, x_prev_vec;

            // ================================================================
            // STEP 1: LOAD CURRENT INPUT (x_curr)
            // ================================================================
            // Load current token's activations from global memory to registers
            // This is a single-token vector: [hidden_dim]
            // Each warp loads its slice: [DIM_PER_WARP]

            kittens::warp::load(x_curr, g.x, {0, 0, 0, dim_offset});

            // ================================================================
            // STEP 2: LOAD PREVIOUS TIMESTEP (x_prev)
            // ================================================================
            // RWKV is recurrent: current token depends on previous token
            // For timestep 0, use stored x_prev state
            // For later timesteps, use previous position from current sequence

            if (inst.timestep == 0) {
                // First timestep: load from recurrent state buffer
                kittens::warp::load(x_prev_vec, g.x_prev, {inst.layer_idx, 0, 0, dim_offset});
            } else {
                // Later timesteps: would load from previous position
                // (In decode mode, we process one token at a time, so this branch
                //  would load from a sequence buffer if we had multi-token batches)
                // For now, assume we update x_prev between calls
                kittens::warp::load(x_prev_vec, g.x_prev, {inst.layer_idx, 0, 0, dim_offset});
            }

            // ================================================================
            // STEP 3: LOAD LEARNED PARAMETERS
            // ================================================================
            // Token mixing uses 6 learned parameter vectors per layer
            // Each controls how much to interpolate between x_prev and x_curr

            rv_t r, w, k, v, a, g_param;

            kittens::warp::load(r, g.tmix_r, {inst.layer_idx, 0, 0, dim_offset});
            kittens::warp::load(w, g.tmix_w, {inst.layer_idx, 0, 0, dim_offset});
            kittens::warp::load(k, g.tmix_k, {inst.layer_idx, 0, 0, dim_offset});
            kittens::warp::load(v, g.tmix_v, {inst.layer_idx, 0, 0, dim_offset});
            kittens::warp::load(a, g.tmix_a, {inst.layer_idx, 0, 0, dim_offset});
            kittens::warp::load(g_param, g.tmix_g, {inst.layer_idx, 0, 0, dim_offset});

            // ================================================================
            // STEP 4: COMPUTE TOKEN MIXING
            // ================================================================
            // Core RWKV token mixing algorithm:
            //   xx = x_prev - x_curr
            //   out = x_curr + xx * param
            //
            // This is equivalent to:
            //   out = x_curr * (1 - param) + x_prev * param
            //
            // Each parameter creates a different interpolated view of the input

            rv_t xx;
            kittens::warp::sub(xx, x_prev_vec, x_curr);  // xx = x_prev - x_curr

            // Compute all 6 outputs using the same xx but different parameters
            rv_t out_r, out_w, out_k, out_v, out_a, out_g;

            // out_r = x_curr + xx * r
            kittens::warp::mul(out_r, xx, r);
            kittens::warp::add(out_r, x_curr, out_r);

            // out_w = x_curr + xx * w
            kittens::warp::mul(out_w, xx, w);
            kittens::warp::add(out_w, x_curr, out_w);

            // out_k = x_curr + xx * k
            kittens::warp::mul(out_k, xx, k);
            kittens::warp::add(out_k, x_curr, out_k);

            // out_v = x_curr + xx * v
            kittens::warp::mul(out_v, xx, v);
            kittens::warp::add(out_v, x_curr, out_v);

            // out_a = x_curr + xx * a
            kittens::warp::mul(out_a, xx, a);
            kittens::warp::add(out_a, x_curr, out_a);

            // out_g = x_curr + xx * g
            kittens::warp::mul(out_g, xx, g_param);
            kittens::warp::add(out_g, x_curr, out_g);

            // ================================================================
            // STEP 5: STORE OUTPUTS TO GLOBAL MEMORY
            // ================================================================
            // Write all 6 output vectors back to global memory
            // These will be used by subsequent channel mixing or attention ops
            //
            // NOTE: In a full RWKV implementation, these outputs would typically
            // be combined (e.g., via attention mechanism) before channel mixing.
            // For now, we store them separately for modularity.

            // For demonstration, we'll just write to tmix_out
            // In full implementation, these would go to separate buffers or be
            // combined into a single attention-like operation
            kittens::warp::store(g.tmix_out, out_r, {0, 0, 0, dim_offset});

            // Additional outputs would be stored to their respective buffers
            // (Omitted for brevity - add as needed for your full architecture)
        }
    };

    // ========================================================================
    // STORER
    // ========================================================================
    // Signals operation completion and updates recurrent state

    struct storer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s) {
            parsed_instruction inst{s};

            // Update x_prev state for next iteration
            // This is typically done after processing the last token in a sequence
            // (Implementation depends on your batching strategy)

            // Signal completion via barrier
            // Next operation (e.g., channel mixing) will wait on this
            if (laneid() == 0) {
                atomicAdd(&g.Bar[{inst.layer_idx, opcode - 1, 0}], 1);
            }
        }
    };
};

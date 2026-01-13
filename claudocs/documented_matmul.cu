// ============================================================================
// THUNDERKITTENS MATMUL KERNEL - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This kernel implements matrix multiplication (C = A * B) using ThunderKittens'
// LCSF (Load-Compute-Store-Finish) template with producer-consumer parallelism.
//
// KEY CONCEPTS:
// - Tiles: 64x64 matrices that fit nicely with GPU tensor cores (16x16 base units)
// - Producer warps: Load data from HBM (slow global memory) to shared memory (fast)
// - Consumer warps: Compute on data in shared memory and registers (fastest)
// - Asynchronous execution: Producers and consumers work in parallel
// ============================================================================

#include "kittens.cuh"      // Main ThunderKittens library (tile ops, memory management)
#include "prototype.cuh"     // Template framework for producer-consumer patterns

using namespace kittens;
using namespace kittens::prototype;
using namespace kittens::prototype::lcf;  // Load-Compute-Finish template namespace

// ============================================================================
// LAYOUT DEFINITION
// ============================================================================
// This struct defines the memory organization and data structures used by the kernel.
// Think of it as the "schema" that describes how data flows through the kernel.

template<int M_BLOCK, int N_BLOCK>  // M_BLOCK = # of 64x64 tiles vertically, N_BLOCK = horizontally
struct matmul_layout {
    // Base tile: 64x64 elements in bfloat16 format
    // - 64x64 is chosen because it maps efficiently to tensor cores
    // - bf16 (bfloat16) is a 16-bit floating point format good for ML workloads
    using base_tile = st_bf<64, 64>;  // st = shared memory tile, bf = bfloat16
    
    // Global layout: Describes how PyTorch tensors map to GPU memory
    // Template parameters: <datatype, batch_dim, head_dim, height_dim, width_dim, tile_type>
    // - "1" means compile-time dimension of 1 (no batching/heads for this GEMM)
    // - "-1" means runtime-determined dimension (M and N are set at runtime)
    using global_layout = gl<bf16, 1, 1, -1, -1, base_tile>;
    
    // Global tensors: The three matrices in C = A * B
    struct globals { 
        global_layout A, B, C;  // Input matrices A, B and output matrix C
    };
    
    // Input block: Shared memory buffer for tiles loaded by producers
    // - Producers load M_BLOCK tiles from A and N_BLOCK tiles from B
    // - These tiles stay in shared memory for consumers to access quickly
    struct input_block { 
        base_tile a[M_BLOCK],      // Array of A tiles (one per M dimension)
                  b[N_BLOCK];      // Array of B tiles (one per N dimension)
    };
    
    // Finish block: Shared memory for final output tiles before storing to HBM
    // - Stores M_BLOCK x N_BLOCK result tiles (full output block)
    struct finish_block { 
        base_tile c[M_BLOCK][N_BLOCK];  // 2D array of output tiles
    };
    
    // Common state: Data shared between producers and consumers
    // - coord tracks which block of the output matrix this thread block computes
    struct common_state { 
        int2 coord;  // {row_block, col_block} position in output matrix
    };
    
    // Consumer state: Register memory used by compute workers
    // - Accumulators store partial results across K dimension
    // - rt_fl = register tile in float32 (higher precision for accumulation)
    // - 16 rows x (N_BLOCK * 64) columns to hold all partial products
    struct consumer_state { 
        rt_fl<16, N_BLOCK*base_tile::cols> accum;  // Accumulator in registers
    };
};

// ============================================================================
// KERNEL TEMPLATE DEFINITION
// ============================================================================
// This template encapsulates the entire matrix multiply logic using the
// LCSF (Load-Compute-Store-Finish) pattern for asynchronous execution.

template<int _M_BLOCK=2, int _N_BLOCK=4, int _SUPER_M=12>
struct matmul_template {
    // Template parameters control tile blocking:
    // - M_BLOCK=2: Process 2 tiles (128 rows) of A at once
    // - N_BLOCK=4: Process 4 tiles (256 cols) of B at once  
    // - SUPER_M=12: Advanced scheduling parameter for L2 cache reuse
    static constexpr int M_BLOCK = _M_BLOCK, N_BLOCK = _N_BLOCK, SUPER_M = _SUPER_M;
    
    using layout = matmul_layout<M_BLOCK, N_BLOCK>;
    
    // Wide tile: Concatenates N_BLOCK tiles horizontally for efficient MMA
    // - Used to treat B tiles as one contiguous block for matrix multiply
    using wide_tile = st_bf<64, 64*N_BLOCK>;
    
    // Worker configuration:
    // - NUM_CONSUMER_WARPS: M_BLOCK*4 warps compute results (4 warps per warpgroup)
    //   Each warpgroup computes one row of output tiles
    // - INPUT_PIPE_STAGES: 4-stage pipeline depth for overlapping loads with compute
    //   More stages = more memory buffering = better latency hiding
    // - PRODUCER_BARRIER_ARRIVALS: 1 producer warpgroup manages all loads
    static constexpr int NUM_CONSUMER_WARPS=M_BLOCK*4, 
                         INPUT_PIPE_STAGES=4, 
                         PRODUCER_BARRIER_ARRIVALS=1;
    
    // ========================================================================
    // GRID CONFIGURATION
    // ========================================================================
    // Determines how many CUDA thread blocks to launch
    template<bool PERISISTENT_GRID=true> 
    __host__ static inline dim3 grid(int M, int N, int K) {
        // PERSISTENT_GRID=true: Use fixed 132 blocks that stay resident on GPU
        //   - Persistent blocks reduce kernel launch overhead
        //   - Each block repeatedly picks up new work until done
        //   - 132 is chosen to fully occupy the GPU
        // PERSISTENT_GRID=false: Launch one block per output tile
        //   - Traditional approach, simpler but more overhead
        return dim3(PERISISTENT_GRID ? 132 : M*N/(M_BLOCK*N_BLOCK*layout::base_tile::num_elements));
    }
    
    // ========================================================================
    // COMMON SETUP - Runs once per thread block
    // ========================================================================
    // Assigns work to each thread block and computes its coordinate in output matrix
    __device__ static inline void common_setup(common_setup_args<layout> args) {
        // Calculate how many tile blocks fit in each dimension
        int Rblocks = args.globals.C.rows / (M_BLOCK*64),   // Row blocks
            Cblocks = args.globals.C.cols / (N_BLOCK*64);   // Column blocks
        
        // SUPER_M scheduling for L2 cache reuse:
        // - Groups SUPER_M consecutive row blocks together
        // - Processes all columns for those rows before moving to next group
        // - Improves L2 cache hit rate by reusing loaded data
        int super_rows = (Rblocks/SUPER_M)*SUPER_M,  // Blocks in "super" groups
            final_rows = Rblocks - super_rows,        // Remaining blocks
            super_repeat = SUPER_M*Cblocks;           // Tiles per super-group
        
        // Compute global task ID for this block
        // - task_iter allows persistent blocks to process multiple tasks
        int task_id = args.task_iter*gridDim.x + blockIdx.x;
        
        // Assign coordinate based on task_id using SUPER_M scheduling
        if (task_id < super_rows * Cblocks) {
            // Within super-groups: interleave rows for better L2 reuse
            args.common.coord = { SUPER_M*(task_id/super_repeat) + task_id%SUPER_M,
                                 (task_id%super_repeat)/SUPER_M };
        }
        else if (task_id < Rblocks*Cblocks) {
            // Handle remaining rows with simple assignment
            int remainder_id = task_id - super_rows*Cblocks;
            args.common.coord = { super_rows + (remainder_id%final_rows), 
                                 remainder_id/final_rows };
        }
        else { 
            // No more work for this block
            args.num_iters = -1;  // Signal no work
            return;
        }
        
        // Set number of iterations = number of K-dimension tiles to process
        args.num_iters = args.globals.A.cols/64;
        
        // Adjust coordinate for individual warpgroup within block
        // - Producer (warpgroup 2) uses id=0, consumers use their actual warpgroup id
        int id = warpgroup::groupid() == NUM_CONSUMER_WARPS/4 ? 0 : warpgroup::groupid();
        args.common.coord = { args.common.coord.x*M_BLOCK + id,  // Row offset
                             args.common.coord.y*N_BLOCK };      // Col offset
    }
    
    // ========================================================================
    // PRODUCER WORKERS - Load data from HBM to shared memory
    // ========================================================================
    struct producer {
        // Setup: Called once before any loads
        __device__ static void setup(producer_setup_args<layout> args) {
            // Decrease registers for producers (they don't need many)
            // - Frees up register file space for consumers to use
            // - Producers mainly coordinate memory transfers, not compute
            warpgroup::decrease_registers<40>();
        }
        
        // Load: Called each iteration to load new input tiles
        __device__ static void load(producer_load_args<layout> args) {
            // Only first warp in producer warpgroup does TMA loads
            // - TMA = Tensor Memory Accelerator (H100 hardware feature)
            // - Asynchronously copies entire tiles with minimal CPU involvement
            if(warpgroup::warpid() == 0) {
                // Set up barrier: expect enough bytes for all A and B tiles
                tma::expect(args.inputs_arrived, args.input);
                
                // Load M_BLOCK tiles from matrix A (rows of output)
                // - Each tile is 64x64 from position {row, k_tile}
                // - Loads happen asynchronously; GPU continues executing
                for(int i = 0; i < M_BLOCK; i++)
                    tma::load_async(args.input.a[i],              // Destination in shared mem
                                   args.globals.A,                // Source in HBM
                                   {args.common.coord.x+i,        // Row index
                                    args.iter},                   // Column (K) index
                                   args.inputs_arrived);          // Barrier to signal when done
                
                // Load N_BLOCK tiles from matrix B (columns of output)
                for(int i = 0; i < N_BLOCK; i++)
                    tma::load_async(args.input.b[i],              // Destination in shared mem
                                   args.globals.B,                // Source in HBM
                                   {args.iter,                    // Row (K) index  
                                    args.common.coord.y+i},       // Column index
                                   args.inputs_arrived);          // Barrier to signal when done
            }
        }
    };
    
    // ========================================================================
    // CONSUMER WORKERS - Compute on data in shared/register memory
    // ========================================================================
    struct consumer {
        // Setup: Initialize accumulator registers
        __device__ static void setup(consumer_setup_args<layout> args) {
            // Increase registers for consumers (they need lots for accumulators)
            // - Takes registers freed up by producers
            // - More registers = larger tiles = better tensor core utilization
            warpgroup::increase_registers<232>();
            
            // Zero out accumulator registers
            // - Accumulator will store sum of A[i,:] * B[:,j] across all K tiles
            zero(args.state.accum);
        }
        
        // Compute: Core matrix multiply - called each iteration
        __device__ static void compute(consumer_compute_args<layout> args) {
            // Matrix multiply using tensor cores:
            // accum += A_tile * B_tiles
            warpgroup::mma_AB(
                args.state.accum,  // Destination: accumulator registers (updated in-place)
                args.input.a[warpgroup::groupid()],  // A tile for this warpgroup's row
                reinterpret_cast<wide_tile&>(args.input.b)  // All B tiles as one wide tile
            );
            // Note: mma_AB is asynchronous on H100 - compute happens in background
            
            // Wait for async matrix multiply to complete
            warpgroup::mma_async_wait();
            
            // Signal that we're done with input tiles for this iteration
            // - Allows producers to reuse shared memory for next tiles
            if(laneid() == 0) arrive(args.inputs_finished);
        }
        
        // Finish: Write results back to HBM after all iterations complete
        __device__ static void finish(consumer_finish_args<layout> args) {
            // Store accumulator from registers to shared memory
            // - Convert from wide format (all columns) to individual tiles
            // - Needed because TMA can only store from shared memory
            warpgroup::store(
                reinterpret_cast<wide_tile&>(args.finish.c[warpgroup::groupid()]),
                args.state.accum
            );
            
            // Synchronize within warpgroup+4 (includes producer warpgroup)
            // - Ensures all consumer warpgroups finish storing before producer starts writing
            warpgroup::sync(warpgroup::groupid()+4);
            
            // First warp in warpgroup stores tiles to HBM using TMA
            if(warpgroup::warpid() == 0) {
                for(int i = 0; i < N_BLOCK; i++) {
                    // Async store: copy tile from shared memory to output in HBM
                    tma::store_async(args.globals.C,                    // Destination in HBM
                                   args.finish.c[warpgroup::groupid()][i],  // Source in shared mem
                                   {args.common.coord.x,                // Row index
                                    args.common.coord.y+i});            // Column index
                    
                    // Wait for store to complete before reusing shared memory
                    // - Prevents corruption if next iteration overwrites data
                    tma::store_async_read_wait();
                }
            }
            
            // Reset accumulator for next task (in persistent grid mode)
            zero(args.state.accum);
            
            // Signal that finish is complete
            if(laneid() == 0) arrive(args.finish_finished);
        }
    };
};

// ============================================================================
// BENCHMARK AND TEST HARNESS
// ============================================================================
// The code below is standard CUDA/C++ code to test and benchmark the kernel

constexpr bool NCU = false;  // Set to true when profiling with NVIDIA Nsight Compute

#include <iostream>
#include <random>
#include <cuda_bf16.h>
#include <omp.h>

// CPU reference implementation for correctness checking
void cpu_gemm(float* a, float* b, float* c, int M, int N, int K) {
    #pragma omp parallel for collapse(2)  // Parallelize to avoid forever-long waits
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += a[i * K + k] * b[k * N + j];
            }
            c[i * N + j] = sum;
        }
    }
}

// Kernel launch wrapper - sets up global layouts and launches TK kernel
template<typename mmt>
void inner_run(bf16 *d_A, bf16 *d_B, bf16 *d_C, size_t M, size_t N, size_t K, 
               dim3 grid, dim3 block) {
    // Create global layout objects wrapping device pointers
    using global_layout = typename mmt::layout::global_layout;
    using globals  = typename mmt::layout::globals;
    global_layout Ag{d_A, nullptr, nullptr, M, K};  // A matrix: M x K
    global_layout Bg{d_B, nullptr, nullptr, K, N};  // B matrix: K x N
    global_layout Cg{d_C, nullptr, nullptr, M, N};  // C matrix: M x N
    globals G{Ag, Bg, Cg};
    
    // Launch ThunderKittens kernel using LCF template
    // - MAX_SHARED_MEMORY-1024: reserve near-max shared memory
    prototype::lcf::kernel<mmt><<<grid, block, MAX_SHARED_MEMORY-1024>>>(G);
}

// Main benchmark function - tests kernel correctness and measures performance
template<typename mmt>
int run_benchmark(size_t M, size_t N, size_t K) {
    cudaError_t cudaStatus;

    std::cout << "--------------------  M=" << M << " N=" << N << " K=" << K 
              << "  --------------------\n";
    std::cout << "Block size: " << mmt::M_BLOCK*64 << "x" << mmt::N_BLOCK*64 << "\n";

    // Allocate and initialize host memory with random values
    float *h_A = new float[M * K];
    float *h_B = new float[K * N];
    float *h_C = new float[M * N];
    float *h_C_ref = new float[M * N];  // CPU reference for checking

    std::cout << "Allocated host memory" << std::endl;

    std::random_device rd;
    std::mt19937 gen(42);  // Fixed seed for reproducibility
    std::uniform_real_distribution<> dis(-0.5, 0.5);

    for (int i = 0; i < M * K; ++i) h_A[i] = dis(gen);
    for (int i = 0; i < K * N; ++i) h_B[i] = dis(gen);

    std::cout << "Initialized matrices" << std::endl;

    // Compute CPU reference for correctness checking
    if(true) cpu_gemm(h_A, h_B, h_C_ref, M, N, K);

    std::cout << "Performed CPU matrix multiplication" << std::endl;

    // Allocate device memory
    __nv_bfloat16 *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M*K*sizeof(__nv_bfloat16));
    cudaMalloc(&d_B, K*N*sizeof(__nv_bfloat16));
    cudaMalloc(&d_C, M*N*sizeof(__nv_bfloat16));

    cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(cudaStatus) << std::endl;
        return -1;
    }

    std::cout << "Allocated device memory" << std::endl;

    // Convert float32 to bfloat16 and copy to device
    __nv_bfloat16 *h_A_bf16 = new __nv_bfloat16[M * K];
    __nv_bfloat16 *h_B_bf16 = new __nv_bfloat16[K * N];
    for (int i = 0; i < M * K; ++i) h_A_bf16[i] = __float2bfloat16(h_A[i]);
    for (int i = 0; i < K * N; ++i) h_B_bf16[i] = __float2bfloat16(h_B[i]);

    cudaMemcpy(d_A, h_A_bf16, M*K*2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B_bf16, K*N*2, cudaMemcpyHostToDevice);

    std::cout << "Copied matrices to device" << std::endl;

    // Configure kernel launch parameters
    unsigned long mem_size = MAX_SHARED_MEMORY - 1024;
    cudaFuncSetAttribute(prototype::lcf::kernel<mmt>, 
                        cudaFuncAttributeMaxDynamicSharedMemorySize, mem_size);

    dim3 grid(mmt::grid(M, N, K));
    dim3 block(kittens::prototype::detail::NUM_THREADS_v<mmt>);
    
    // Warmup runs
    std::cout << "Launching warmup kernel with grid (" << grid.x << ", " << grid.y 
              << "), block (" << block.x << ")\n";
    for(int i = 0; i < (NCU ? 0 : 2); i++) {
        inner_run<mmt>(d_A, d_B, d_C, M, N, K, grid, block);
    }

    // Timed benchmark runs
    cudaDeviceSynchronize();
    std::cout << "Launching kernel with grid (" << grid.x << ", " << grid.y 
              << "), block (" << block.x << ")\n";
    auto start = std::chrono::high_resolution_clock::now();

    constexpr int ITERS = (NCU ? 1 : 10);
    for(int i = 0; i < ITERS; i++) {
        inner_run<mmt>(d_A, d_B, d_C, M, N, K, grid, block);
    }
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();

    // Calculate and report performance
    std::chrono::duration<double> diff = end - start;
    double useconds = diff.count() * 1e6 / ITERS;
    double flops = double(2.0) * M * N * K;  // 2 FLOPs per multiply-add
    double tflops = (flops / useconds) / 1e6;

    std::cout << "Avg Kernel execution time: " << useconds << " us\n";
    std::cout << "Achieved performance: " << tflops << " TFLOPs\n";
    
    cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(cudaStatus) << std::endl;
        return -1;
    }

    // Copy result back and check correctness
    __nv_bfloat16 *h_C_bf16 = new __nv_bfloat16[M * N];
    cudaMemcpy(h_C_bf16, d_C, M*N*2, cudaMemcpyDeviceToHost);

    std::cout << "Copied result back to host" << std::endl;

    for (int i = 0; i < M * N; ++i) h_C[i] = __bfloat162float(h_C_bf16[i]);

    std::cout << "Converted result back to float" << std::endl;

    // Check result against CPU reference
    float max_error = 0.0f;
    int error_count = 0;
    for (int i = 0; i < M * N; ++i) {
        float error = std::abs(h_C[i] - h_C_ref[i]);
        if(error > 1.0) {  // Large threshold due to bf16 vs fp32 precision differences
            if(error_count < 20) 
                std::cout << "Error at row " << i / N << " col " << i % N << ": " 
                         << h_C[i] << " != " << h_C_ref[i] << " (ref)" << std::endl;
            else if(error_count == 21) 
                std::cout << "Too many errors to show them all.\n";
            error_count++;
        }
        max_error = std::max(max_error, error);
    }

    std::cout << "Max error: " << max_error << std::endl;
    std::cout << "Error count: " << error_count << std::endl;

    // Cleanup
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_C_ref;
    delete[] h_A_bf16;
    delete[] h_B_bf16;
    delete[] h_C_bf16;
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}

int main() {
    int N;
    N = 4096;
    // Run 4096x4096x4096 matmul with:
    // - M_BLOCK=2 (2 tiles = 128 rows per block)
    // - N_BLOCK=4 (4 tiles = 256 cols per block)  
    // - SUPER_M=8 (group 8 row blocks for L2 reuse)
    run_benchmark<matmul_template<2,4,8>>(N, N, N);
    
    return 0;
}

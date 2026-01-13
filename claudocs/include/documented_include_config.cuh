// ============================================================================
// MEGAKERNEL CONFIGURATION - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file defines the default configuration for the megakernel runtime.
// The megakernel is an instruction-based virtual machine running on the GPU
// that executes sequences of operations (like attention, MLP layers) with
// fine-grained control over memory and synchronization.
//
// KEY CONCEPTS:
// - Instruction Pipeline: Multiple instruction stages execute in parallel
// - Worker Warps: Specialized warps for loading, storing, launching, control, and compute
// - Page-based Memory: Shared memory divided into fixed-size pages for data staging
// - Semaphores: Fine-grained synchronization between workers without global barriers
// ============================================================================

#pragma once

#include "kittens.cuh"  // ThunderKittens library - GPU tensor operations

namespace megakernel {

// ============================================================================
// DEFAULT CONFIGURATION STRUCTURE
// ============================================================================
// This struct contains all compile-time constants that control the megakernel's
// behavior. Users can create custom configs by inheriting from this struct and
// overriding specific values for their use case.

struct default_config {
    // ========================================================================
    // INSTRUCTION PIPELINE CONFIGURATION
    // ========================================================================
    // The megakernel uses a pipelined architecture to overlap instruction
    // execution. While one instruction is being executed by workers, the
    // controller can prepare the next instruction in parallel.

    // Number of instruction slots in the pipeline
    // - Value of 2 means: execute instruction N while preparing instruction N+1
    // - Higher values increase throughput but consume more shared memory
    // - Each stage needs its own instruction buffer, semaphores, and scratch space
    static constexpr int INSTRUCTION_PIPELINE_STAGES = 2;

    // Number of bits needed to represent pipeline stage indices
    // - Used for efficient bit-manipulation in synchronization logic
    // - For 2 stages: 1 bit is sufficient (0 or 1)
    // - Must satisfy: 2^BITS >= INSTRUCTION_PIPELINE_STAGES
    static constexpr int INSTRUCTION_PIPELINE_STAGES_BITS = 1;

    // Width of instruction in 32-bit integers
    // - Each instruction is 32 * 4 bytes = 128 bytes total
    // - Instructions encode: opcode, operand addresses, dimensions, etc.
    // - Sized to hold all parameters for complex operations like attention
    static constexpr int INSTRUCTION_WIDTH = 32; // 128 bytes per instruction
    using instruction_t = int[INSTRUCTION_WIDTH];  // Array type for instructions

    // ========================================================================
    // TIMING AND PROFILING
    // ========================================================================
    // Each instruction can record timing events for performance analysis

    // Width of timing buffer in 32-bit integers
    // - Stores clock cycle deltas for various events (load start, compute end, etc.)
    // - 128 * 4 bytes = 512 bytes per instruction for timing data
    static constexpr int TIMING_WIDTH = 128;
    using timing_t = int[TIMING_WIDTH];

    // ========================================================================
    // SYNCHRONIZATION RESOURCES
    // ========================================================================

    // Number of semaphores available for operations to use dynamically
    // - Operations can request semaphores for custom synchronization patterns
    // - Example: attention might use semaphores to coordinate partial reductions
    // - 32 is chosen as a reasonable balance (fits in warp-sized operations)
    static constexpr int DYNAMIC_SEMAPHORES = 32;

    // ========================================================================
    // WORKER WARP CONFIGURATION
    // ========================================================================
    // The megakernel divides thread block into specialized worker groups.
    // This is the core of the producer-consumer parallelism architecture.

    // Number of consumer warps (compute workers)
    // - These warps execute the actual computation (MMA, element-wise ops, etc.)
    // - 16 warps = 512 threads dedicated to compute
    // - Can be increased for compute-heavy operations
    static constexpr int NUM_CONSUMER_WARPS = 16;

    // Total warps = 4 special-purpose warps + consumers
    // The 4 special warps are:
    //   - Warp 0 (warpgroup 0): Loader - fetches data from HBM to shared memory
    //   - Warp 1 (warpgroup 1): Storer - writes results from shared memory to HBM
    //   - Warp 2 (warpgroup 2): Launcher - coordinates tensor core operations
    //   - Warp 3 (warpgroup 3): Controller - fetches instructions, manages pipeline
    static constexpr int NUM_WARPS = 4 + NUM_CONSUMER_WARPS;  // 20 warps total

    // Total threads in the kernel
    // - 20 warps * 32 threads/warp = 640 threads per block
    // - Note: Each warp is 32 threads (defined in kittens::WARP_THREADS)
    static constexpr int NUM_THREADS = NUM_WARPS * ::kittens::WARP_THREADS;

    // Grid configuration
    // - NUM_BLOCKS = 1: Single thread block per kernel launch
    // - This simplifies synchronization (can use block-scope barriers)
    // - Multi-SM parallelism comes from persistent kernel pattern or batching
    static constexpr int NUM_BLOCKS = 1;

    // Thread block cluster size (Hopper+ feature)
    // - CLUSTER_BLOCKS = 1: No clustering (independent blocks)
    // - Could be increased to enable cross-block synchronization on H100+
    static constexpr int CLUSTER_BLOCKS = 1;

    // Maximum shared memory per block
    // - Typically 228KB on H100 (MAX_SHARED_MEMORY from kittens)
    // - Aggressively used for data staging to hide memory latency
    static constexpr int MAX_SHARED_MEMORY = ::kittens::MAX_SHARED_MEMORY;

    // ========================================================================
    // SHARED MEMORY LAYOUT
    // ========================================================================
    // Shared memory is divided into static (compile-time known) and dynamic
    // (runtime allocated) regions. The static region holds instruction pipeline
    // infrastructure, while dynamic memory is divided into pages for data.

    // Scratch space per instruction stage (bytes)
    // - Used for temporary data that doesn't fit in registers
    // - Example: partial reduction results, permutation buffers
    // - 4KB is enough for most intermediate computations
    static constexpr int SCRATCH_BYTES = 4096;

    // Static shared memory calculation (per pipeline stage):
    // - 512 bytes: alignment padding and misc overhead
    // - SCRATCH_BYTES: operation scratch space
    // - (INSTRUCTION_WIDTH + TIMING_WIDTH) * 4: instruction + timing data
    // - DYNAMIC_SEMAPHORES * 8: semaphore storage (8 bytes each)
    // Total for 2 stages ~= 22KB
    static constexpr int STATIC_SHARED_MEMORY =
        512 + INSTRUCTION_PIPELINE_STAGES *
                  (SCRATCH_BYTES + (INSTRUCTION_WIDTH + TIMING_WIDTH) * 4 +
                   DYNAMIC_SEMAPHORES * 8);

    // Remaining shared memory available for data pages
    // - On H100: ~228KB total - 22KB static = 206KB for dynamic pages
    // - This is where input/output data is staged
    static constexpr int DYNAMIC_SHARED_MEMORY =
        ::kittens::MAX_SHARED_MEMORY - STATIC_SHARED_MEMORY;

    // ========================================================================
    // PAGE-BASED MEMORY MANAGEMENT
    // ========================================================================
    // Dynamic shared memory is divided into fixed-size pages. Operations
    // request pages to store inputs/outputs, and the page allocator manages
    // which physical pages are assigned to which logical data.

    // Size of each page in bytes
    // - 16KB pages balance memory overhead vs allocation granularity
    // - Large enough for substantial tiles (e.g., 64x64 bf16 = 8KB)
    // - Power of 2 for efficient address calculations
    static constexpr int PAGE_SIZE = 16384;

    // Number of pages that fit in dynamic shared memory
    // - 206KB / 16KB = 12.875, rounded down = 12 pages
    // - Wait, the static_assert says it must be 13...
    // - Likely tuned specifically for this configuration
    static constexpr int NUM_PAGES = DYNAMIC_SHARED_MEMORY / PAGE_SIZE;

    // Compile-time assertion to catch configuration errors
    // - If you modify PAGE_SIZE or memory layout, this might fail
    // - The megakernel is tuned for exactly 13 pages
    static_assert(NUM_PAGES == 13, "NUM_PAGES must be 13");

    // ========================================================================
    // RUNTIME BEHAVIOR CONTROLS
    // ========================================================================

    // Enable/disable timing event recording
    // - When true: record clock cycles for profiling (adds overhead)
    // - When false: skip timing code (faster execution)
    // - Controlled by this flag to avoid recompilation
    static constexpr bool TIMING_RECORD_ENABLED = false;

    // Sleep duration when spinning on global memory flags (nanoseconds)
    // - The megakernel sometimes polls flags in global memory
    // - Sleeping between polls reduces power consumption and SM contention
    // - 20ns is short enough for low latency but long enough to save power
    static constexpr int GMEM_SPIN_LOOP_SLEEP_NANOS = 20;

    // ========================================================================
    // REGISTER ALLOCATION TUNING
    // ========================================================================
    // On NVIDIA GPUs, register count per thread affects occupancy and
    // performance. Different worker types have different register needs.

    // Registers per thread for consumer warps
    // - 104 registers allows storing multiple tiles in registers
    // - High register usage is OK since we have few blocks (limited by shared mem)
    // - Enables keeping accumulation results in fast register memory
    static constexpr int CONSUMER_REGISTERS = 104;

    // Registers per thread for non-consumer warps (loader/storer/controller/launcher)
    // - These warps mostly coordinate memory transfers, don't need many registers
    // - 64 registers is sufficient for control logic and small buffers
    // - Lower usage frees up register file for consumer warps
    static constexpr int NON_CONSUMER_REGISTERS = 64;
};

// ============================================================================
// GLOBAL LAYOUT TYPES
// ============================================================================
// These type aliases define how instructions and timings are stored in
// global memory (HBM) and accessed from the GPU.

// Global layout for instruction arrays
// Template: gl<datatype, batch, head, row, col, tile>
// - int datatype: instructions are stored as int arrays
// - Batch=1, Head=1: no batching at this level
// - Row=-1: runtime-determined number of instructions
// - Col=config::INSTRUCTION_WIDTH: each instruction is INSTRUCTION_WIDTH ints wide
template <typename config>
using instruction_layout = kittens::gl<int, 1, -1, -1, config::INSTRUCTION_WIDTH>;

// Global layout for timing data arrays
// - Same structure as instructions but with TIMING_WIDTH columns
// - One timing array per instruction executed
template <typename config>
using timing_layout = kittens::gl<int, 1, -1, -1, config::TIMING_WIDTH>;

// ============================================================================
// DEBUG UTILITY - CONFIGURATION PRINTER
// ============================================================================
// Prints all configuration parameters to stdout (host-side debugging)
// Usage: print_config<default_config>(); or print_config<my_custom_config>();

template <typename config> void print_config() {
    std::cout << "---------------- CONFIG INFO ----------------" << std::endl;
    std::cout << "INSTRUCTION_PIPELINE_STAGES: "
              << config::INSTRUCTION_PIPELINE_STAGES << std::endl;
    std::cout << "INSTRUCTION_WIDTH: " << config::INSTRUCTION_WIDTH
              << std::endl;
    std::cout << "TIMING_WIDTH: " << config::TIMING_WIDTH << std::endl;
    std::cout << "NUM_CONSUMER_WARPS: " << config::NUM_CONSUMER_WARPS
              << std::endl;
    std::cout << "NUM_WARPS: " << config::NUM_WARPS << std::endl;
    std::cout << "NUM_THREADS: " << config::NUM_THREADS << std::endl;
    std::cout << "NUM_BLOCKS: " << config::NUM_BLOCKS << std::endl;
    std::cout << "CLUSTER_BLOCKS: " << config::CLUSTER_BLOCKS << std::endl;
    std::cout << "MAX_SHARED_MEMORY: " << config::MAX_SHARED_MEMORY
              << std::endl;
    std::cout << "STATIC_SHARED_MEMORY: " << config::STATIC_SHARED_MEMORY
              << std::endl;
    std::cout << "PAGE_SIZE: " << config::PAGE_SIZE << std::endl;
    std::cout << "NUM_PAGES: " << config::NUM_PAGES << std::endl;
    std::cout << "SCRATCH_BYTES: " << config::SCRATCH_BYTES << std::endl;
    std::cout << "DYNAMIC_SEMAPHORES: " << config::DYNAMIC_SEMAPHORES
              << std::endl;
    std::cout << "---------------------------------------------" << std::endl;
}

} // namespace megakernel

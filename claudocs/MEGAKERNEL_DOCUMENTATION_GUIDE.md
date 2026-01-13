# ThunderKittens Megakernel Documentation Guide

This guide provides a structured path for learning how to design and implement megakernels using the ThunderKittens framework. The documentation is organized to take you from foundational concepts to implementing complete model inference kernels.

## Table of Contents

1. [Overview](#overview)
2. [What Are Megakernels?](#what-are-megakernels)
3. [Documentation Structure](#documentation-structure)
4. [Learning Path](#learning-path)
5. [Quick Start](#quick-start)
6. [Architecture Deep Dive](#architecture-deep-dive)
7. [Implementing Your Own Megakernel](#implementing-your-own-megakernel)
8. [Performance Optimization](#performance-optimization)

## Overview

**Megakernels** are persistent GPU kernels that execute complete model forward passes as sequences of fused operations, eliminating kernel launch overhead and enabling fine-grained scheduling. This approach is particularly effective for low-latency inference scenarios like LLM decoding (batch size 1).

### Key Benefits

- **10-100x reduction in kernel launches**: One kernel instead of 100+ per forward pass
- **Explicit scheduling control**: Python-side instruction generation optimizes operation order
- **Memory reuse**: Shared memory pages recycled across operations within single kernel
- **Cache efficiency**: Operations ordered to maximize L2 cache hits

## What Are Megakernels?

### Traditional Approach (PyTorch/CUDA)
```
Forward Pass = 100+ kernel launches
├── RMSNorm (kernel 1)
├── MatMul QKV (kernel 2)
├── RoPE (kernel 3)
├── Attention (kernels 4-20)
├── Output Proj (kernel 21)
└── ...
```
**Problem**: Each kernel launch has ~1-10μs overhead. At batch size 1, this dominates latency.

### Megakernel Approach
```
Single Persistent Kernel
├── Controller: Fetches instructions, allocates pages
├── Loader: Streams data HBM → Shared Memory
├── Consumers: Compute on shared memory data
├── Storer: Writes results Shared Memory → HBM
└── Launcher: Coordinates tensor cores
```
**Solution**: Workers execute asynchronously via semaphores, overlapping memory and compute.

## Documentation Structure

### Core Framework (`./documented_include_*.cuh`)

1. **`documented_include_config.cuh`** - Configuration System
   - Memory layout (static vs dynamic shared memory)
   - Worker configuration (16 consumers + 4 special warps)
   - Pipeline parameters (2-stage instruction pipeline)
   - Register allocation tuning

2. **`documented_include_util.cuh`** - State Management & Utilities
   - `instruction_state_t`: Per-instruction storage
   - `state<config>`: Runtime state for all workers
   - `dispatch_op`: Template-based operation routing
   - `MAKE_WORKER`: Code generation macro for workers
   - Page management (physical vs logical IDs)

3. **`documented_include_megakernel.cuh`** - Main Kernel Entry Point
   - Initialization sequence
   - Worker dispatch logic
   - Shared memory layout
   - Synchronization setup

4. **`documented_include_workers.cuh`** - Worker Implementations
   - Loader: HBM → Shared Memory (TMA async loads)
   - Storer: Shared Memory → HBM (TMA async stores)
   - Launcher: Tensor core coordination
   - Consumer: Computation workers

5. **`documented_include_noop.cuh`** - Operation Template
   - Reference implementation showing all required methods
   - Controller: Page allocation + semaphore initialization
   - Loader/Storer/Launcher/Consumer: Worker methods
   - Includes detailed implementation guidelines

6. **`documented_include_controller.cuh`** - Controller System
   - Instruction fetching from global memory
   - Page allocation (physical → logical mapping)
   - Semaphore initialization for custom synchronization
   - Timing data collection and storage

### LLaMA Implementation (`./documented_demos_llama.cuh`)

7. **`documented_demos_llama.cuh`** - Complete LLaMA 1B Megakernel
   - 7 fused operations covering full transformer
   - Global memory layout (weights, activations, KV cache)
   - Model configuration (16 layers, 2048 hidden dim, GQA)
   - Detailed architecture explanation

### Reference Example

8. **`./documented_matmul.cu`** - Matrix Multiplication Tutorial
   - Producer-consumer parallelism example
   - LCSF (Load-Compute-Store-Finish) pattern
   - Detailed line-by-line annotations

## Learning Path

### Phase 1: Understand the Framework (2-3 hours)

**Goal**: Grasp the megakernel architecture and execution model.

1. **Read**: `documented_include_megakernel.cuh` (main kernel)
   - Focus on: Worker types, initialization, dispatch logic
   - Understand: Why 20 warps? What does each do?

2. **Read**: `documented_include_config.cuh` (configuration)
   - Focus on: Memory layout, why 13 pages?
   - Understand: Static vs dynamic shared memory

3. **Read**: `documented_include_util.cuh` (state management)
   - Focus on: `instruction_state_t`, `state<config>`, page lifecycle
   - Understand: Physical vs logical pages, instruction pipeline

4. **Read**: `./documented_matmul.cu` (reference example)
   - Focus on: Producer-consumer pattern, pipeline stages
   - Understand: How TMA loads overlap with MMA compute

**Self-Check Questions**:
- What are the 5 worker types and what does each do?
- Why use logical page IDs instead of directly accessing physical pages?
- How does the 2-stage instruction pipeline work?
- What's the difference between `instruction_arrived` and `instruction_finished` semaphores?

### Phase 2: Understand Operations (2-3 hours)

**Goal**: Learn how to implement a megakernel operation.

1. **Read**: `documented_include_noop.cuh` (operation template)
   - Focus on: Required methods, controller/loader/consumer/storer/launcher
   - Understand: How operations integrate with framework

2. **Read**: `documented_include_workers.cuh` (worker details)
   - Focus on: `MAKE_WORKER` macro, main_loop generation
   - Understand: How instructions dispatch to operations

3. **Read**: `documented_include_controller.cuh` (orchestration)
   - Focus on: Page allocator, semaphore constructor
   - Understand: How controller prepares instructions for workers

4. **Study**: LLaMA operation in `demos/low-latency-llama/upgate.cu`
   - Focus on: Instruction parsing, pipeline stages, weight loading
   - Understand: How RMS norm + MatVec + SiLU fuse into one operation

**Self-Check Questions**:
- What are the 5 required structs for any operation?
- When should `release_lid` return -1 vs a logical ID?
- What does `init_semaphores` return and why?
- How do consumers coordinate via `page_finished` semaphores?

### Phase 3: Study LLaMA Implementation (3-4 hours)

**Goal**: See how a complete model maps to megakernel operations.

1. **Read**: `documented_demos_llama.cuh` (global layout)
   - Focus on: 7 operation types, memory layout, model config
   - Understand: How transformer layers map to opcodes

2. **Study**: LLaMA operations in `demos/low-latency-llama/`
   - `rms_matvec_rope_append.cu`: Attention input processing
   - `attention_partial.cu`: Distributed attention computation
   - `attention_reduction.cu`: Reducing partial attention results
   - `matvec_adds.cu`: Simple MatVec + residual
   - `upgate.cu`: MLP up/gate projection
   - `rms_lm_head.cu`: Final vocabulary projection

3. **Trace**: Full forward pass instruction sequence
   - Layer 0: OPCODE 1 → 2 → 3 → 4 → 5 → 6
   - Layer 1: OPCODE 1 → 2 → 3 → 4 → 5 → 6
   - ...
   - Final: OPCODE 7 (LM head)

**Self-Check Questions**:
- Why is attention split into "partial" and "reduction" operations?
- What is GQA (Grouped Query Attention) and how does it affect KV cache?
- How does RoPE (Rotary Position Embedding) work?
- What data lives in shared memory pages vs registers vs HBM?

### Phase 4: Implement Your Own Megakernel (4-8 hours)

**Goal**: Design and implement a megakernel for a new model architecture.

Choose one of:
- **Simpler**: RNN-based model (e.g., RWKV)
- **Moderate**: BERT-style encoder
- **Advanced**: Multi-modal model (vision + language)

Follow the implementation guide below.

## Quick Start

### Prerequisites

```bash
# Clone repository with submodules
git clone --recursive https://github.com/hazyresearch/megakernels.git
cd megakernels

# Initialize ThunderKittens submodule
git submodule update --init --recursive

# Install Python dependencies
pip install torch transformers
```

### Running LLaMA 1B Example

```bash
# Compile the megakernel
cd demos/low-latency-llama
make GPU_TARGET=HOPPER  # or BLACKWELL

# Run interactive REPL
cd ../../megakernels
python scripts/llama_repl.py --model_id meta-llama/Llama-3.2-1B-Instruct

# Generate with scheduling options
python scripts/generate.py \
    --model meta-llama/Llama-3.2-1B-Instruct \
    --prompt "Explain megakernels in one sentence:" \
    --mode latency  # or 'throughput'
```

### Profiling and Benchmarking

```bash
# Collect timing data
python scripts/generate.py --model ... --profile --output timings.json

# Compare against PyTorch
python scripts/bench_engines.py --model ... --batch_sizes 1 2 4 8

# Profile with NVIDIA Nsight Compute
ncu --set full -o profile.ncu-rep python scripts/generate.py ...
```

## Architecture Deep Dive

### Memory Hierarchy

```
┌─────────────────────────────────────────────────────────┐
│ HBM (Global Memory): ~80 GB                             │
│ - Model weights (read-only)                             │
│ - KV cache (read/write per layer)                       │
│ - Activations (ping-pong buffers)                       │
│ Bandwidth: ~3 TB/s (H100)                               │
└─────────────────────────────────────────────────────────┘
                        ↕ TMA (Tensor Memory Accelerator)
┌─────────────────────────────────────────────────────────┐
│ Shared Memory (per SM): 228 KB                          │
│ ├── Static (22 KB): Instructions, semaphores, scratch   │
│ └── Dynamic (206 KB): 13 pages × 16 KB                  │
│     Pages hold: Input tiles, weight tiles, outputs      │
│ Bandwidth: ~15 TB/s (intra-SM)                          │
└─────────────────────────────────────────────────────────┘
                        ↕ Load/Store Instructions
┌─────────────────────────────────────────────────────────┐
│ Registers (per SM): 64K registers × 32-bit              │
│ - Consumers: 104 regs/thread (accumulators, tiles)      │
│ - Others: 64 regs/thread (control logic)                │
│ Bandwidth: ~100s TB/s (warp-local)                      │
└─────────────────────────────────────────────────────────┘
```

### Execution Timeline (Single Instruction)

```
Time →
┌──────────┬──────────┬──────────┬──────────┬──────────┐
│Controller│  Loader  │ Launcher │Consumer  │  Storer  │
├──────────┼──────────┼──────────┼──────────┼──────────┤
│Fetch     │          │          │          │          │
│Instr N   │          │          │          │          │
├──────────┤          │          │          │          │
│Allocate  │          │          │          │          │
│Pages     │          │          │          │          │
├──────────┤          │          │          │          │
│Init Sems │          │          │          │          │
├──────────┼──────────┤          │          │          │
│Signal →  │Load      │          │          │          │
│Ready     │Inputs    │          │          │          │
│          │(TMA)     │          │          │          │
│          ├──────────┼──────────┤          │          │
│          │Signal →  │Prepare   │          │          │
│          │Loaded    │Tensor    │          │          │
│          │          │Cores     │          │          │
│          │          ├──────────┼──────────┤          │
│          │          │Signal →  │Compute   │          │
│          │          │Ready     │(MMA)     │          │
│          │          │          ├──────────┼──────────┤
│          │          │          │Signal →  │Store     │
│          │          │          │Done      │Outputs   │
│          │          │          │          │(TMA)     │
├──────────┤          │          │          ├──────────┤
│Fetch     │          │          │          │Signal →  │
│Instr N+1 │          │          │          │Written   │
│(overlap!)│          │          │          │          │
└──────────┴──────────┴──────────┴──────────┴──────────┘
```

### Page Lifecycle Example

```
Instruction 0: Load activations
  Allocation: lid 0 → pid 0 (activations)

Instruction 1: RMSNorm + MatMul (QKV projection)
  Allocation: lid 0 → pid 0 (activations, reused)
              lid 1 → pid 1 (weights)
              lid 2 → pid 2 (output Q)
              lid 3 → pid 3 (output K)
              lid 4 → pid 4 (output V)
  release_lid: Keep lid 0, 2, 3, 4 (needed next); free lid 1 (weights done)

Instruction 2: Attention
  Allocation: lid 0 → pid 2 (Q, from before)
              lid 1 → pid 3 (K, from before)
              lid 2 → pid 4 (V, from before)
              lid 3 → pid 1 (output, reused freed page!)
  release_lid: Free lid 0, 1, 2 (QKV done); keep lid 3 (output)
```

## Implementing Your Own Megakernel

### Step-by-Step Guide

#### Step 1: Define Model Architecture

Create a header file similar to `llama.cuh`:

```cpp
// my_model.cuh
#pragma once
#include "kittens.cuh"
#include "megakernel.cuh"

// Define opcodes for your model's operations
#define OPCODE_MY_OP_1 1
#define OPCODE_MY_OP_2 2
// ...

// Define model dimensions
#define MY_MODEL_HIDDEN_DIM 1024
#define MY_MODEL_NUM_LAYERS 12
// ...

// Define global memory layout
template<...> struct my_model_globals {
    using weights_t = kittens::gl<bf16, ...>;
    using activations_t = kittens::gl<bf16, ...>;

    // Megakernel infrastructure
    instruction_layout instructions;
    timing_layout timings;

    // Model-specific tensors
    weights_t my_weights;
    activations_t my_activations;
    // ...
};
```

#### Step 2: Implement Operations

For each operation, create a `.cu` file following the `NoOp` template:

```cpp
// my_operation.cu
#include "my_model.cuh"
using namespace kittens;
using namespace megakernel;

template<typename Config, typename Globals>
struct my_operation {
    static constexpr int opcode = OPCODE_MY_OP_1;

    struct controller {
        // Define page allocation policy
        static __device__ int release_lid(
            const Globals &g,
            typename Config::instruction_t &inst,
            int &query) {
            // Return lid to free, or -1 to keep
            // Example: Free input page, keep output
            if (query == pid_of_input) return lid_of_input;
            return query;  // Keep others
        }

        // Initialize custom semaphores if needed
        static __device__ int init_semaphores(
            const Globals &g,
            state<Config> &s) {
            // Example: Set up reduction semaphore
            if (laneid() == 0) {
                init_semaphore(s.semaphores()[0], NUM_CONSUMERS);
            }
            return 1;  // Initialized 1 semaphore
        }
    };

    struct loader {
        static __device__ void run(
            const Globals &g,
            state<Config> &s) {
            // Parse instruction
            int layer = s.instruction()[1];
            int input_lid = s.instruction()[2];
            int weight_lid = s.instruction()[3];

            // Map logical to physical pages
            int input_pid = s.pid(input_lid);
            int weight_pid = s.pid(weight_lid);

            // Wait for pages to be available
            s.wait_page_ready(input_pid);
            s.wait_page_ready(weight_pid);

            // Load data using TMA
            if (warpid() == 0 && laneid() == 0) {
                auto &input_page = s.pages[input_pid];
                tma::load_async(input_page.ptr(), g.inputs, {layer}, sem);
            }

            // Signal pages loaded
            s.finish_page(input_pid, NUM_CONSUMER_WARPS);
            s.finish_page(weight_pid, NUM_CONSUMER_WARPS);
        }
    };

    struct launcher {
        static __device__ void run(
            const Globals &g,
            state<Config> &s) {
            #ifdef KITTENS_BLACKWELL
            s.wait_tensor_ready();
            // Allocate tensor memory...
            if (laneid() == 0)
                arrive(s.tensor_finished, NUM_CONSUMER_WARPS);
            #endif
        }
    };

    struct consumer {
        static __device__ void run(
            const Globals &g,
            state<Config> &s) {
            // Get this warp's slice of work
            int warp_id = warpid();  // 0-15

            // Parse instruction
            int input_lid = s.instruction()[2];
            int output_lid = s.instruction()[4];

            // Map to physical pages
            int input_pid = s.pid(input_lid);
            int output_pid = s.pid(output_lid);

            // Load tiles to registers
            auto &input_tile = *reinterpret_cast<st_bf<64,64>*>(
                s.pages[input_pid].ptr(warp_id * tile_bytes));
            rt_fl<16, 64> reg_tile;
            warpgroup::load(reg_tile, input_tile);

            // Compute (example: element-wise operation)
            warpgroup::mul(reg_tile, reg_tile, 2.0f);

            // Store results
            auto &output_tile = *reinterpret_cast<st_bf<64,64>*>(
                s.pages[output_pid].ptr(warp_id * tile_bytes));
            warpgroup::store(output_tile, reg_tile);

            // Signal done with input page
            if (laneid() == 0) {
                s.finish_page(input_pid, 1);
            }
        }
    };

    struct storer {
        static __device__ void run(
            const Globals &g,
            state<Config> &s) {
            int output_lid = s.instruction()[4];
            int output_pid = s.pid(output_lid);

            // Wait for consumers to finish (implicit via page semaphores)
            s.wait_page_ready(output_pid);

            // Store to HBM
            if (warpid() == 0 && laneid() == 0) {
                auto &output_page = s.pages[output_pid];
                tma::store_async(g.outputs, output_page.ptr(), {layer});
                tma::store_async_wait();
            }
        }
    };
};
```

#### Step 3: Integrate with Python

Create Python instruction generator:

```python
# my_model_mk.py
from megakernels.mk import MK_Interpreter
from megakernels.instructions import BaseGlobals
import torch

class MyModelGlobals(BaseGlobals):
    def __init__(self, model, device):
        super().__init__()
        # Map PyTorch model to megakernel globals
        self.my_weights = model.weight.to(device)
        self.my_activations = torch.zeros(...)
        # ...

class MyModelInterpreter(MK_Interpreter):
    def __init__(self, model_path):
        # Load compiled megakernel .so
        self.mk_module = self._load_module("my_model_mk.so")
        # Initialize globals
        self.globals = MyModelGlobals(model, "cuda")

    def generate_instructions(self, input_ids):
        """Generate instruction stream for forward pass"""
        instructions = []
        for layer in range(NUM_LAYERS):
            instructions.append([OPCODE_MY_OP_1, layer, ...])
            instructions.append([OPCODE_MY_OP_2, layer, ...])
        return torch.tensor(instructions, dtype=torch.int32)

    def forward(self, input_ids):
        # Generate instructions
        insts = self.generate_instructions(input_ids)
        self.globals.instructions = insts

        # Launch megakernel
        self.mk_module.run(self.globals)

        # Read output
        return self.globals.outputs
```

#### Step 4: Compile and Test

```bash
# Create Makefile (see demos/low-latency-llama/Makefile)
make GPU_TARGET=HOPPER

# Test your megakernel
python test_my_model.py
```

### Common Patterns

#### Pattern 1: Matrix-Vector Product with Tiling

```cpp
// Distribute columns across warps
int cols_per_warp = total_cols / NUM_CONSUMER_WARPS;
int col_start = warpid() * cols_per_warp;

// Each warp loads its weight tile and multiplies
st_bf<rows, 512> weight_tile;
load(weight_tile, g.weights, {layer, col_start/512});
rt_fl<16, 512> activations_broadcast;
broadcast_row(activations_broadcast, input_vector);
rt_fl<16, 512> result;
mma_ABt(result, weight_tile, activations_broadcast);

// Reduce across warps to get final output
row_sum(partial_result, result);
// Use semaphores to coordinate reduction...
```

#### Pattern 2: Distributed Attention

```cpp
// Split sequence across SMs (not warps!)
int sm_id = get_smid();
int seq_per_sm = total_seq_len / NUM_SMS;
int seq_start = sm_id * seq_per_sm;

// Each SM computes partial attention
compute_attention_partial(seq_start, seq_per_sm);

// Store intermediate results
atomic_store(g.attn_intermediates, sm_id, partial_output);
atomic_store(g.lse_intermediates, sm_id, log_sum_exp);

// Separate reduction operation combines results
// (Use barriers in global memory for inter-SM sync)
```

#### Pattern 3: Fused Operations

```cpp
consumer {
    // Load input
    load(activations, input_page);

    // RMS normalization
    auto rms = sqrt(sum_squares(activations) / dim);
    activations = activations / (rms + eps);

    // Matrix multiply
    load(weights, weight_page);
    auto output = matmul(weights, activations);

    // Activation function
    output = silu(output);

    // Store (all fused in one operation!)
    store(output_page, output);
}
```

## Performance Optimization

### Memory Access Patterns

1. **Coalesced Loads**: Ensure adjacent threads access adjacent memory
   ```cpp
   // Good: coalesced
   for (int i = laneid(); i < N; i += 32) {
       data[i] = ...;
   }

   // Bad: strided
   for (int i = laneid() * stride; i < N; i++) {
       data[i] = ...;
   }
   ```

2. **TMA for Bulk Transfers**: Use Tensor Memory Accelerator for 16+ KB moves
   ```cpp
   // Efficient for large tiles
   tma::load_async(tile_64x64, global_tensor, {row, col}, sem);

   // Less efficient for small data
   for (int i = 0; i < 64; i++) {
       tile[i] = global_data[i];  // Use TMA instead
   }
   ```

3. **Shared Memory Bank Conflicts**: Pad to avoid 32-way conflicts
   ```cpp
   // Bad: every thread accesses same bank
   __shared__ float data[32][32];
   float x = data[threadIdx.x][0];  // All threads hit bank 0

   // Good: padding avoids conflicts
   __shared__ float data[32][33];  // Extra column
   float x = data[threadIdx.x][threadIdx.y];  // Spread across banks
   ```

### Compute Optimization

1. **Maximize Tensor Core Usage**: Keep MMA units fed
   ```cpp
   // Pipeline MMA operations
   mma_async(accum, a_tile_0, b_tile_0);  // Issue
   load_async(a_tile_1, ...);              // Overlap load
   mma_async_wait();                       // Wait for first
   mma_async(accum, a_tile_1, b_tile_1);  // Issue next
   ```

2. **Register Pressure**: Balance tiles vs occupancy
   ```cpp
   // High register usage (104/thread) for few blocks
   rt_fl<64, 128> large_accum[4];  // Holds many tiles

   // Lower register usage for more occupancy
   rt_fl<16, 64> small_accum;      // Process tiles sequentially
   ```

3. **Instruction-Level Parallelism**: Interleave independent ops
   ```cpp
   // Poor ILP
   auto a = compute_a();
   auto b = compute_b(a);  // Depends on a, can't overlap

   // Good ILP
   auto a = compute_a();
   auto c = compute_c();  // Independent, overlaps with a
   auto b = compute_b(a);
   ```

### Synchronization

1. **Minimize Synchronization**: Only sync when necessary
   ```cpp
   // Bad: excessive sync
   __syncthreads();
   compute_warp_local();
   __syncthreads();  // Unnecessary if warp-local

   // Good: sync only when needed
   compute_warp_local();
   __syncwarp();  // Warp-level sync is cheaper
   ```

2. **Pipeline Depth**: Increase for memory-bound ops
   ```cpp
   // Shallow pipeline: low latency, low throughput
   constexpr int STAGES = 2;

   // Deep pipeline: higher latency, higher throughput
   constexpr int STAGES = 8;  // Hide more memory latency
   ```

3. **Semaphore Usage**: Prefer semaphores to global barriers
   ```cpp
   // Bad: global barrier blocks all threads
   __syncthreads();

   // Good: semaphore allows producer/consumer overlap
   arrive(sem);  // Producer signals
   // ... do other work ...
   wait(sem);    // Consumer waits only when needed
   ```

### Profiling Tools

```bash
# NVIDIA Nsight Compute
ncu --set full --target-processes all -o profile.ncu-rep <command>

# Look for:
# - SM utilization (target >80%)
# - Memory throughput (target >70% of peak)
# - Warp stalls (reduce synchronization if high)
# - Register spills (reduce register usage if present)

# NVIDIA Nsight Systems
nsys profile -o timeline.nsys-rep <command>

# Look for:
# - Kernel gaps (megakernels should be persistent, minimal gaps)
# - Memory copy overhead (should be minimal)
# - CPU overhead (instruction generation should be <5% of runtime)
```

## Additional Resources

### Papers and Blog Posts

- **ThunderKittens**: [Hazy Research Blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- **FlashAttention**: [arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
- **CUDA Best Practices**: [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

### Example Projects

- LLaMA 1B (this repo): Low-latency autoregressive generation
- BERT (exercises): Encoder-only architecture
- Vision Transformer (exercises): Image understanding

### Community

- **Issues**: [github.com/hazyresearch/megakernels/issues](https://github.com/hazyresearch/megakernels/issues)
- **Discussions**: [github.com/hazyresearch/megakernels/discussions](https://github.com/hazyresearch/megakernels/discussions)

---

## Appendix: File Organization

```
Megakernels/
├── documented_matmul.cu                    # Reference: Simple matmul example
├── documented_include_config.cuh           # Configuration system
├── documented_include_util.cuh             # State management
├── documented_include_megakernel.cuh       # Main kernel
├── documented_include_workers.cuh          # Worker implementations
├── documented_include_noop.cuh             # Operation template
├── documented_include_controller.cuh       # Controller system
├── documented_demos_llama.cuh              # LLaMA header
├── MEGAKERNEL_DOCUMENTATION_GUIDE.md       # This file
│
├── include/                                # Original framework headers
│   ├── config.cuh
│   ├── megakernel.cuh
│   ├── util.cuh
│   ├── loader.cuh
│   ├── storer.cuh
│   ├── consumer.cuh
│   ├── launcher.cuh
│   ├── noop.cuh
│   └── controller/
│       ├── controller.cuh
│       ├── instruction_fetch.cuh
│       ├── page_allocator.cuh
│       ├── semaphore_constructor.cuh
│       └── timings_store.cuh
│
├── demos/low-latency-llama/                # LLaMA implementation
│   ├── llama.cuh                           # Model header
│   ├── llama.cu                            # PyBind11 entry point
│   ├── rms_matvec_rope_append.cu          # Op 1: QKV projection
│   ├── attention_partial.cu                # Op 2: Attention computation
│   ├── attention_reduction.cu              # Op 3: Attention reduction
│   ├── matvec_adds.cu                      # Op 4: Output projection
│   ├── upgate.cu                           # Op 5: MLP up/gate
│   ├── rms_lm_head.cu                      # Op 7: Final projection
│   ├── utils.cuh                           # Helper functions
│   ├── matvec_pipeline.cuh                 # MatVec infrastructure
│   └── Makefile                            # Compilation
│
├── megakernels/                            # Python orchestration
│   ├── mk.py                               # Base interpreter
│   ├── instructions.py                     # Instruction definitions
│   ├── scheduler.py                        # DAG scheduling
│   ├── generators.py                       # Generation loops
│   └── scripts/
│       ├── llama_repl.py                   # Interactive chat
│       ├── generate.py                     # Batch generation
│       └── bench_engines.py                # Benchmarking
│
└── ThunderKittens/                         # Submodule (primitives)
    └── (don't modify)
```

---

**Happy megakernel hacking!** If you get stuck, refer to the documented files or open an issue on GitHub.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains **ThunderKittens Megakernels** - a framework for building persistent GPU kernels that execute entire model forward passes as fused instruction sequences. The primary implementation is a low-latency LLaMA 1B inference kernel optimized for batch-size-1 autoregressive decoding.

**Key Concept**: Megakernels eliminate kernel launch overhead by running a single persistent kernel with 20 warps (16 consumer warps + 4 specialized warps) that execute operations asynchronously via semaphores and shared memory pages.

## Build System

### Environment Setup

Required environment variables before building:
```bash
export THUNDERKITTENS_ROOT=$(pwd)/ThunderKittens
export MEGAKERNELS_ROOT=$(pwd)
export PYTHON_VERSION=3.12  # or your Python version
export GPU=H100  # Options: {H100, B200}, defaults to B200
```

### Initial Setup
```bash
git submodule update --init --recursive
pip install uv
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
```

### Building Megakernels

**LLaMA Demo:**
```bash
cd demos/low-latency-llama
make  # Compiles mk_llama.so Python module
make clean
```

The Makefile produces a PyBind11-wrapped CUDA kernel (`.so` file) that can be imported from Python.

### Running Inference

**Interactive REPL:**
```bash
python megakernels/scripts/llama_repl.py
```

**Single Generation:**
```bash
python megakernels/scripts/generate.py mode=mk prompt="your prompt" ntok=100
```

**Modes:**
- `mode=mk` - Megakernel (optimized)
- `mode=pytorch` - Standard PyTorch (baseline)
- `mode=pyvm` - Python-based virtual machine (reference)

**Benchmarking:**
```bash
python megakernels/scripts/bench_engines.py
```

**Differential Testing:**
```bash
python megakernels/scripts/diff_test.py  # Compare megakernel vs PyTorch outputs
```

## Architecture

### Directory Structure

```
demos/low-latency-llama/     # LLaMA 1B megakernel implementation
├── llama.cuh                # Global memory layout, opcodes, model config
├── llama.cu                 # PyBind entry point
├── *.cu                     # 7 operation implementations
├── utils.cuh                # RMSNorm, matvec utilities
└── matvec_pipeline.cuh      # Reusable pipeline infrastructure

include/                     # Core megakernel framework
├── megakernel.cuh          # Main kernel entry (mk<config, globals, ops...>)
├── config.cuh              # Memory/worker configuration (default_config)
├── util.cuh                # State management, MAKE_WORKER macro
├── controller/             # Instruction fetching, page allocation
├── loader.cuh              # HBM → Shared Memory (warp 16)
├── storer.cuh              # Shared Memory → HBM (warp 17)
├── launcher.cuh            # Tensor core coordination (warp 18)
├── consumer.cuh            # Compute workers (warps 0-15)
└── noop.cuh                # Template for new operations

megakernels/                # Python runtime
├── llama.py                # Model wrapper, instruction generation
├── scheduler.py            # SM assignment, instruction tensorization
├── instructions.py         # Instruction encoding
├── generators.py           # MK_Generator, PyTorchGenerator, PyVM_Generator
├── dispatch.py             # Interpreter creation
└── scripts/                # Entry points for inference/benchmarking

ThunderKittens/             # GPU programming framework (git submodule)
├── include/types/          # gl<>, st<>, sv<>, rt<>, rv<> types
├── include/ops/            # warp::*, tma::*, group::* operations
└── include/types/global/tma.cuh  # TMA descriptor creation

claudocs/                   # Documentation (line-by-line annotated files)
├── MEGAKERNEL_DOCUMENTATION_GUIDE.md  # Learning path
├── DOCUMENTATION_INDEX.md             # File tracking
└── documented_*.cuh                   # Annotated source files
```

### Megakernel Execution Model

**Worker Types (20 warps total):**
1. **Controller** (warp 19): Fetches instructions, allocates pages, initializes semaphores
2. **Loader** (warp 16): TMA async loads from global → shared memory
3. **Storer** (warp 17): TMA async stores from shared → global memory
4. **Launcher** (warp 18): Coordinates tensor core operations
5. **Consumers** (warps 0-15): Perform computation on shared memory tiles/vectors

**Shared Memory Layout:**
- **Static** (~24KB): Instruction state (2 stages × 4KB scratch), semaphores
- **Dynamic** (13 pages × 16KB = 208KB): Recycled across operations via page allocation

**Instruction Pipeline:**
- 2-stage pipeline: Controller prepares next instruction while workers execute current
- Each instruction is 128 bytes (32 ints): `[opcode, layer_idx, arg1, arg2, ...]`
- Instructions terminated by opcode=0

**Synchronization:**
- TMA semaphores for async memory transfers
- Barrier atomics (`g.Bar[layer][opcode][head]`) for cross-operation dependencies
- Page semaphores for producer-consumer coordination

### Operation Implementation Pattern

Every operation must implement 5 worker methods:

```cpp
template<typename Config, typename Globals>
struct my_operation {
    static constexpr int opcode = 1;  // Unique opcode

    struct parsed_instruction {
        int layer_idx, arg1, arg2;
        __device__ parsed_instruction(typename Config::instruction_t &inst) {
            layer_idx = inst[1];
            arg1 = inst[2];
            // ...
        }
    };

    struct controller {
        static __device__ int release_lid(const Globals &g,
            typename Config::instruction_t &inst, int &query);
        static __device__ int init_semaphores(const Globals &g,
            megakernel::state<Config> &s);
    };

    struct loader {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s);
    };

    struct launcher {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s);
    };

    struct consumer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s);
    };

    struct storer {
        static __device__ void run(const Globals &g, megakernel::state<Config> &s);
    };
};
```

See `include/noop.cuh` for a complete template and `demos/low-latency-llama/upgate.cu` for a concrete example.

### ThunderKittens Type System

**Global Memory Layouts (`gl<dtype, batch, depth, rows, cols, ...>`):**
- Encapsulates TMA descriptors for async transfers
- Example: `gl<bf16, 1, -1, -1, 2048, st_bf<16, 512>>` (weights matrix)
- `-1` dimensions are runtime-determined

**Shared Memory:**
- Tiles: `st_bf<rows, cols>` - 2D with swizzling for bank conflict avoidance
- Vectors: `sv_bf<length>` - 1D linear arrays (no swizzling)

**Register Types:**
- Tiles: `rt_fl<rows, cols>` - For tensor core operations
- Vectors: `rv_fl<length>` - For element-wise operations

**Memory Operations:**
- `tma::load_async(dst_smem, src_global, {coords}, semaphore)` - Async load
- `tma::store_async(dst_global, src_smem, {coords})` - Async store
- `warp::load(dst_reg, src_smem)` - Shared → Register
- `warp::store(dst_smem, src_reg)` - Register → Shared

**Vector TMA Details:**
- Vectors are NOT packed into tiles - they use 1D TMA descriptors
- Chunked automatically for lengths >256 elements (hardware limit)
- No swizzling (unlike tiles)
- Example: 2048-element vector → 8 chunks of 256 elements each

### LLaMA Megakernel Specifics

**Scope:** Batch size 1, decode-only (single token autoregressive generation). NOT for prefill or batched inference.

**Operations (7 total):**
1. `OPCODE_RMS_QKV_MatVecRopeAppend` - RMSNorm + QKV projection + RoPE + KV cache append
2. `OPCODE_PartialAttention` - Distributed attention (one partial per SM)
3. `OPCODE_AttentionReduction` - Combine attention partials
4. `OPCODE_O_ProjResidual` - Output projection + residual
5. `OPCODE_RMS_DoubleMatVecSiLU` - MLP: RMSNorm + Up/Gate + SiLU
6. `OPCODE_DownProjResidual` - Down projection + residual
7. `OPCODE_RMS_LM_Head` - Final RMSNorm + vocabulary projection

**Python-Side Instruction Generation:**
```python
# In megakernels/llama.py
for layer_idx in range(num_layers):
    instructions.append([OPCODE_RMS_QKV_MatVecRopeAppend, layer_idx, ...])
    instructions.append([OPCODE_PartialAttention, layer_idx, ...])
    # ... etc
instructions.append([0, 0, 0, ...])  # Terminator
```

**Prefill:** Megakernel handles decode only. Prefill is done separately with standard Flash Attention or GEMM-based kernels, then megakernel takes over for token generation.

## Development Workflow

### Modular Megakernel Development Strategy

The recommended approach is to build and test operations **incrementally** in isolation before integrating them into the full megakernel:

**1. Directory Structure for New Model:**
```
demos/your-model/
├── Makefile                    # Build both megakernel and standalone tests
├── your_model.cuh              # Globals, opcodes, configuration
├── your_model.cu               # Full megakernel PyBind entry
├── test_standalone.cu          # Standalone operation tester
├── test_individual.py          # Python tests for isolated operations
├── test_megakernel.py          # Integration tests
├── operation1.cu               # First operation
├── operation2.cu               # Second operation
└── utils.cuh                   # Shared utilities (can copy from llama)
```

**2. Makefile Pattern:**
```makefile
# Build both full megakernel and standalone tester
all: megakernel standalone

megakernel: your_model.cu your_model.cuh operation1.cu operation2.cu
    $(NVCC) your_model.cu $(NVCCFLAGS) -o mk_your_model$(shell python3-config --extension-suffix)

standalone: test_standalone.cu your_model.cuh operation1.cu
    $(NVCC) test_standalone.cu $(NVCCFLAGS) -o test_standalone$(shell python3-config --extension-suffix)
```

**3. Standalone Test Pattern:**

Create `test_standalone.cu` that wraps a single operation in a minimal kernel:
```cpp
#include "your_model.cuh"
#include "operation1.cu"
#include "pyutils/pyutils.cuh"

template<typename Operation, typename Globals>
__global__ void test_single_op(const __grid_constant__ Globals g) {
    extern __shared__ int shared_mem[];
    megakernel::state<default_config> s(shared_mem);

    // Set up instruction for this operation
    auto& inst = s.instruction();
    inst[0] = Operation::opcode;
    inst[1] = 0;  // layer_idx
    // ... operation-specific args

    // Dispatch to appropriate worker
    if (warpid() < default_config::NUM_CONSUMER_WARPS) {
        Operation::consumer::run(g, s);
    } else {
        switch (warpgroup::warpid()) {
            case 0: Operation::loader::run(g, s); break;
            case 1: Operation::storer::run(g, s); break;
            case 2: Operation::launcher::run(g, s); break;
        }
    }
}

using op1_t = operation1<default_config, your_globals>;

PYBIND11_MODULE(test_standalone, m) {
    py::bind_kernel<test_single_op<op1_t, your_globals>>(
        m, "test_operation1",
        // Only list globals needed by this specific operation
        &your_globals::input, &your_globals::output, &your_globals::weights
    );
}
```

**4. Incremental Development Workflow:**
```
Step 1: Implement operation1.cu
Step 2: Build standalone: make standalone
Step 3: Test in isolation: python test_individual.py
Step 4: Debug/fix until standalone test passes
Step 5: Add to megakernel entry point (your_model.cu)
Step 6: Build full: make megakernel
Step 7: Test integration: python test_megakernel.py
Step 8: Repeat for operation2.cu
```

This approach ensures each operation works correctly before dealing with multi-operation synchronization issues.

### Reusable Patterns: Matvec Pipeline

The LLaMA implementation includes a highly reusable **matvec pipeline** (`demos/low-latency-llama/matvec_pipeline.cuh`) that handles:
- Matrix-vector multiplication (activations @ weights.T)
- Input staging through shared memory
- Multi-stage pipelining
- Optional RMSNorm fusion

**When to use:** Operations that perform `vector @ matrix` where the vector fits in shared memory and can be distributed across consumer warps.

**How to use:**
1. Copy `matvec_pipeline.cuh` and `utils.cuh` from LLaMA demo
2. Define `pipeline_specifics` struct with custom load/store logic
3. Inherit from `matvec_pipeline<Config, Globals, parsed_instruction, pipeline_specifics, ...>`

See `demos/low-latency-llama/matvec_adds.cu` for examples (operations 4 & 6).

### Creating a New Megakernel

**Step 1: Define Globals (`your_model.cuh`)**

```cpp
#pragma once
#include "kittens.cuh"
#include "megakernel.cuh"

using namespace kittens;
using namespace megakernel;

// Define opcodes
enum YOUR_MODEL_OPCODES {
    OPCODE_OPERATION1 = 1,
    OPCODE_OPERATION2 = 2,
    // ...
};

template<int HIDDEN_DIM = 2048, int NUM_LAYERS = 32>
struct your_model_globals {
    // Infrastructure (required)
    megakernel::instruction_layout<default_config> instructions;
    megakernel::timing_layout<default_config> timings;
    gl<uint, 1, -1, -1, 1> Bar;  // Synchronization barriers

    // Model hyperparameters
    static constexpr int hidden_dim = HIDDEN_DIM;
    static constexpr int num_layers = NUM_LAYERS;

    // Memory layouts for activations
    using activations_t = gl<bf16, 1, 1, -1, HIDDEN_DIM, sv_bf<HIDDEN_DIM>>;

    // Memory layouts for weights
    using weight_matrix_t = gl<bf16, -1, -1, HIDDEN_DIM, HIDDEN_DIM>;

    // Actual global memory buffers
    activations_t x, hidden_states;
    weight_matrix_t weights;

    // Scalar parameters
    int pos_id;
    float epsilon;

    // Grid/block configuration
    dim3 grid() { return dim3(132); }  // Num SMs
    dim3 block() { return dim3(default_config::NUM_THREADS); }
    int dynamic_shared_memory() { return default_config::DYNAMIC_SHARED_MEMORY; }
};

using your_model_2b = your_model_globals<2048, 32>;
```

**Step 2: Implement Operations (`operation.cu`)**

Start from `include/noop.cuh` template. Key points:
- **parsed_instruction**: Decode instruction fields
- **controller::release_lid()**: Assign logical→physical page mapping
- **controller::init_semaphores()**: Initialize operation-specific semaphores
- **loader::run()**: Load data from global to shared memory
- **launcher::run()**: Coordinate tensor operations (if using tensor cores)
- **consumer::run()**: Perform actual computation
- **storer::run()**: Write results back to global memory, signal completion

**Step 3: Create Entry Point (`your_model.cu`)**

```cpp
#include "your_model.cuh"
#include "operation1.cu"
#include "operation2.cu"
#include "pyutils/pyutils.cuh"

using namespace kittens;
using namespace megakernel;

using op1_t = operation1<default_config, your_model_2b>;
using op2_t = operation2<default_config, your_model_2b>;

PYBIND11_MODULE(mk_your_model, m) {
    m.doc() = "Your Model Megakernel";

    py::bind_kernel<
        mk<default_config, your_model_2b, op1_t, op2_t>
    >(
        m, "mk_your_model",
        &your_model_2b::Bar,
        &your_model_2b::instructions,
        &your_model_2b::timings,
        &your_model_2b::x,
        &your_model_2b::hidden_states,
        &your_model_2b::weights,
        &your_model_2b::pos_id,
        &your_model_2b::epsilon
        // List ALL globals accessed by ANY operation
    );
}
```

**Step 4: Build and Test**

See "Modular Development Strategy" above for incremental testing approach.

### Memory Layout Best Practices

**Activation Buffers:**
- Use `sv_bf<length>` for vectors (single tokens in decode mode)
- First 3 dimensions typically `[1, 1, 1]` for batch=1, single-token decode
- Example: `gl<bf16, 1, 1, 1, 2048, sv_bf<2048>>`

**Weight Matrices:**
- Use `st_bf<rows, cols>` for tile-based access
- Dimensions: `[num_layers, num_blocks, block_size, hidden_dim]`
- Example: `gl<bf16, 1, -1, -1, 2048, st_bf<16, 512>>` for matvec

**KV Cache (for attention):**
- Dimensions: `[num_layers, seq_len, num_heads, head_dim]`
- Use appropriate tile descriptors for your access pattern
- Example: `gl<bf16, -1, -1, -1, 64, sv_bf<16>, tma::descriptor<st_bf<16, 64>, 1>>`

**Barriers:**
- Size: `[num_layers, num_opcodes, max_heads_or_chunks]`
- Example: `gl<uint, 1, -1, -1, num_heads>`
- Used for cross-operation dependencies (wait on previous op completion)

### Synchronization Patterns

**Barrier Synchronization (Cross-Operation):**
```cpp
// Producer (in storer::run()):
if (laneid() == 0) {
    atomicAdd(&g.Bar[{layer_idx, this_opcode - 1, chunk_idx}], 1);
}

// Consumer (in loader::run() or consumer::run()):
while (*(volatile int*)&g.Bar[{layer_idx, prev_opcode - 1, chunk_idx}] < EXPECTED_COUNT) {
    __nanosleep(config::GMEM_SPIN_LOOP_SLEEP_NANOS);
}
```

**TMA Semaphores (Async Memory):**
```cpp
// In loader:
kittens::semaphore& sem = s.semaphores()[0];
kittens::tma::expect(sem, dst_smem);  // Set expected arrival count
kittens::tma::load_async(..., sem);   // Initiate transfer

// In consumer:
kittens::wait(sem, 0);  // Wait for transfer completion
```

**Page Semaphores (Producer-Consumer):**
```cpp
// Consumer waits for page data:
s.wait_page_ready(s.pid(0));  // Wait for page 0 to be loaded

// Loader signals page ready:
s.finish_page(s.pid(0), config::NUM_CONSUMER_WARPS);  // Release to all consumers
```

### Debugging

**Enable debug output:**
```bash
# In Makefile, add to NVCCFLAGS:
-DMK_DEBUG -lineinfo
```

**Common issues:**
- **Misaligned TMA transfers**: Ensure 128-byte alignment for shared memory
- **Deadlocks**: Check semaphore initialization counts match expects
- **Wrong results**: Verify barrier synchronization between dependent operations
- **Page conflicts**: Check `release_lid()` returns unique pages for concurrent ops
- **Instruction parsing**: Verify `parsed_instruction` extracts correct fields

**Tools:**
```bash
# CUDA errors
cuda-memcheck python script.py

# Profiling
nsys profile -o output python script.py
nsys-ui output.nsys-rep

# Compute sanitizer
compute-sanitizer --tool memcheck python script.py

# Check TMA alignment
compute-sanitizer --tool racecheck python script.py
```

**Print Debugging (Device-Side):**
```cpp
if (warpid() == 0 && laneid() == 0) {
    printf("Op %d: layer=%d, arg1=%d\n", opcode, layer_idx, arg1);
}
```

### Performance Optimization

**Profiling Checklist:**
1. **TMA Utilization**: Are async loads hiding computation latency?
2. **Warp Occupancy**: Are all consumer warps active? Check with `nsys`.
3. **Bank Conflicts**: Shared memory access patterns (use swizzled tiles)
4. **Instruction Overhead**: Minimize cross-operation barriers
5. **Page Recycling**: Reuse pages efficiently (check `release_lid()`)

**Optimization Patterns:**
1. **Overlap TMA with compute**: Start next load while computing current
2. **Multi-stage pipelines**: Load stage N+1 while computing stage N
3. **Fused operations**: Combine RMSNorm + MatVec to save memory bandwidth
4. **Register blocking**: Keep intermediate results in registers when possible
5. **Warp specialization**: Assign different warps to different heads/chunks

## Important Constraints

1. **TMA requires Hopper+ GPUs** (H100, B200). Code will not work on Ampere/Ada.

2. **Shared memory limit**: 232KB total (24KB static + 208KB dynamic pages)
   - Each operation can use subset of 13 pages
   - Pages recycled across operations

3. **Instruction size**: 128 bytes (32 int32s)
   - `inst[0]` = opcode
   - `inst[1]` typically = layer_idx
   - Remaining 30 slots for operation-specific args

4. **Semaphore limit**: 32 dynamic semaphores per instruction
   - Reserve carefully for multi-stage pipelines
   - Return count from `controller::init_semaphores()`

5. **PyBind binding order matters**: List globals in `py::bind_kernel<>` in the exact order they're accessed by operations.

6. **Decode-only for LLaMA**: The current implementation processes one token at a time using matvec (not matmul). Prefill requires separate implementation.

7. **Warp divergence**: Minimize branching within warps for performance. Use warp-level primitives when possible.

8. **Alignment requirements**:
   - TMA requires 128-byte alignment for transfers
   - Shared memory tiles must respect alignment
   - Global layouts automatically handle alignment via TMA descriptors

## Key Files for Reference

- `claudocs/MEGAKERNEL_DOCUMENTATION_GUIDE.md` - Comprehensive learning guide with 4-phase curriculum
- `claudocs/documented_matmul.cu` - Example documented kernel showing best practices
- `demos/low-latency-llama/llama.cuh` - Complete model globals template
- `demos/low-latency-llama/matvec_pipeline.cuh` - Reusable pipeline infrastructure
- `include/noop.cuh` - Operation implementation template
- `ThunderKittens/include/types/global/tma.cuh` - TMA descriptor creation
- `rwkv_token_mixing_example.cu` - Example conversion from raw CUDA to ThunderKittens
- `testing/example_bind/` - Minimal PyBind example

## Code Style

- Use `kittens::` namespace for ThunderKittens types and operations
- Use `megakernel::` namespace for framework components
- Worker methods are static and device-only
- Prefer `constexpr` for compile-time constants
- Use `parsed_instruction` struct to encapsulate instruction decoding
- Always check `laneid() == 0` before single-threaded operations (like TMA)
- Comment reused code minimally; new code should be well-documented
- Use `__device__ inline` for helper functions within operations

## Example Megakernels

1. **LLaMA 1B** (`demos/low-latency-llama/`) - Complete transformer implementation with attention
2. **RWKV-7** (`demos/rwkv7/`) - RNN-based architecture with token/channel mixing (if scaffolded)

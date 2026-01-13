# RWKV-7 Megakernel

A high-performance fused inference kernel for RWKV-7 models using the ThunderKittens megakernel framework.

## Overview

This megakernel implements RWKV-7's unique architecture:
- **Token Mixing**: Learnable interpolation between current and previous tokens
- **Channel Mixing**: Gated MLP with element-wise operations
- **WKV Recurrence**: Optional time-mixing recurrent attention mechanism

**Current Status**: Token mixing operation implemented and tested. Framework ready for channel mixing and additional operations.

**Performance Target**: Batch-size-1 decode-only inference optimized for low latency.

## Quick Start

### 1. Prerequisites

Ensure you're in the megakernels repo root with environment variables set:

```bash
# From repo root: /path/to/Megakernels
export THUNDERKITTENS_ROOT=$(pwd)/ThunderKittens
export MEGAKERNELS_ROOT=$(pwd)
export PYTHON_VERSION=3.12  # Adjust to your Python version
export GPU=H100             # Options: H100, B200
```

### 2. Build

```bash
cd demos/rwkv7

# Build both full megakernel and standalone tester
make

# Or build individually:
make megakernel   # Full megakernel (mk_rwkv7.so)
make standalone   # Standalone tester (test_standalone.so)
```

### 3. Test

```bash
# Test individual operations in isolation
python3 test_individual.py

# Test full megakernel integration
python3 test_megakernel.py

# Benchmark performance
python3 test_individual.py benchmark
python3 test_megakernel.py --benchmark
```

### 4. Profile

```bash
# Profile with NVIDIA Nsight Systems
make profile

# Or manually:
nsys profile -o rwkv7_profile python3 test_megakernel.py
nsys-ui rwkv7_profile.nsys-rep
```

## Architecture

### Directory Structure

```
demos/rwkv7/
├── rwkv7.cuh               # Global memory layout, opcodes, model config
├── rwkv7.cu                # Full megakernel PyBind entry point
├── utils.cuh               # Shared utilities (RMSNorm, matvec, reductions)
├── token_mixing.cu         # ✅ Token mixing operation (implemented)
├── channel_mixing.cu       # TODO: Channel mixing operation
├── layer_norm.cu           # TODO: Layer normalization
├── test_standalone.cu      # Standalone operation tester
├── test_individual.py      # Individual operation tests
├── test_megakernel.py      # Full megakernel integration tests
├── Makefile                # Build system
└── README.md               # This file
```

### Model Configuration

Current default: **RWKV-7 1.5B**
- Layers: 24
- Hidden dimension: 2048
- Intermediate dimension: 7168 (3.5x hidden)
- Matvec block size: 16

Adjust in `rwkv7.cuh`:
```cpp
#define RWKV7_1B5_NUM_LAYERS 24
#define RWKV7_1B5_HIDDEN_DIM 2048
#define RWKV7_1B5_INTERMEDIATE_DIM 7168
```

### Operations

Each layer executes these operations sequentially:

1. **Token Mixing** (OPCODE 1) - ✅ Implemented
   - Learnable interpolation: `out = x_curr + (x_prev - x_curr) * param`
   - 6 parameter vectors: r, w, k, v, a, g
   - Element-wise operations (no matrix multiplications)
   - Uses all 16 consumer warps in parallel

2. **Channel Mixing** (OPCODE 2) - TODO
   - Gated MLP with projections
   - Key, Value, Receptance weights
   - SiLU/GELU activation

3. **Layer Norm** (OPCODE 4) - TODO
   - RMSNorm or LayerNorm
   - Shared reduction across consumer warps

## Development Workflow

This megakernel is set up for **modular, incremental development**:

### Step 1: Implement New Operation

Create `<operation>.cu` following the pattern in `token_mixing.cu`:

```cpp
template <typename Config, typename Globals>
struct your_operation {
    static constexpr int opcode = OPCODE_YOUR_OP;

    struct parsed_instruction { /* ... */ };
    struct controller { /* ... */ };
    struct loader { /* ... */ };
    struct launcher { /* ... */ };
    struct consumer { /* ... */ };
    struct storer { /* ... */ };
};
```

### Step 2: Test in Isolation

Add test to `test_standalone.cu`:

```cpp
#include "your_operation.cu"

using your_op_t = your_operation<default_config, rwkv7_1b5_globals>;

// In PYBIND11_MODULE:
py::bind_kernel<test_single_operation<your_op_t, rwkv7_1b5_globals>>(
    m, "test_your_operation",
    &rwkv7_1b5_globals::...,  // List required globals
);
```

Add Python test to `test_individual.py`:

```python
def test_your_operation():
    # Create test tensors
    # Run standalone kernel
    # Validate against reference
    # Return pass/fail
```

Build and test:
```bash
make standalone
python3 test_individual.py your_operation
```

### Step 3: Integrate into Megakernel

Update `rwkv7.cu`:

```cpp
#include "your_operation.cu"

using your_op_t = your_operation<default_config, rwkv7_1b5_globals>;

// In py::bind_kernel:
mk<default_config, rwkv7_1b5_globals,
   token_mixing_op,
   your_op_t  // <-- Add here
>
```

Add required globals to PyBind parameter list (order matters!).

### Step 4: Test Integration

Update `test_megakernel.py` to include your operation in the instruction stream:

```python
def create_instruction_stream(num_layers):
    for layer in range(num_layers):
        # Token mixing
        instructions.append([OPCODE_TOKEN_MIXING, layer, ...])

        # Your operation
        instructions.append([OPCODE_YOUR_OP, layer, ...])  # <-- Add here
```

Build and test:
```bash
make megakernel
python3 test_megakernel.py
```

## Token Mixing Implementation

The token mixing operation (`token_mixing.cu`) demonstrates best practices:

**Algorithm**:
```cpp
xx = x_prev - x_curr
out = x_curr + xx * param
```

**Key Features**:
- **Warp parallelism**: Each warp processes a slice of the hidden dimension
- **Direct register computation**: No shared memory staging needed
- **ThunderKittens primitives**: Uses `warp::load`, `warp::sub`, `warp::mul`, `warp::add`, `warp::store`
- **Minimal synchronization**: Storer signals completion via barrier

**Performance Characteristics**:
- **Compute-bound**: 6 loads, 6 element-wise ops, 1 store per element
- **Memory bandwidth**: ~8 bytes/element (bf16 precision)
- **Latency**: <1 μs per operation on H100

## Testing Strategy

### Individual Operation Tests (`test_individual.py`)

**Purpose**: Fast iteration, isolated debugging, reference validation

**Features**:
- Standalone kernel execution (no megakernel overhead)
- Validation against PyTorch reference implementations
- Performance benchmarking per operation
- Easy to add new operation tests

**Example**:
```bash
$ python3 test_individual.py token_mixing
================================================================================
TESTING: Token Mixing Operation
================================================================================

[1/3] Running standalone kernel...
[2/3] Computing reference implementation...
[3/3] Comparing results...

Results:
  Output shape:     torch.Size([2048])
  Max error:        0.000122
  Mean error:       0.000031
  Tolerance:        0.010000
  Status:           ✓ PASSED
```

### Integration Tests (`test_megakernel.py`)

**Purpose**: Multi-operation validation, end-to-end correctness, performance

**Features**:
- Full instruction stream execution
- Barrier synchronization validation
- Multi-layer forward pass testing
- Throughput benchmarking

**Example**:
```bash
$ python3 test_megakernel.py
================================================================================
TESTING: RWKV-7 Megakernel Integration
================================================================================

[1/4] Allocating global memory...
  Num layers:       2
  Hidden dim:       2048
[2/4] Creating instruction stream...
  Num instructions: 3 (including terminator)
[3/4] Launching megakernel...
[4/4] Validating output...

Results:
  Output shape:         torch.Size([1, 1, 1, 2048])
  Output norm:          23.4567
  Barriers incremented: True
  Status:               ✓ PASSED
```

## Performance Profiling

### Using Nsight Systems

```bash
# Profile full megakernel
nsys profile -o rwkv7_profile \
     --trace=cuda,nvtx \
     --capture-range=cudaProfilerApi \
     python3 test_megakernel.py

# View results
nsys-ui rwkv7_profile.nsys-rep
```

**What to look for**:
- **Kernel duration**: Each operation should take <10 μs
- **TMA utilization**: Async loads should overlap with computation
- **Warp occupancy**: All 16 consumer warps should be active
- **Barrier overhead**: Minimal spin time between operations

### Timing Records

Enable compile-time profiling:

1. Edit `include/config.cuh`:
   ```cpp
   static constexpr bool TIMING_RECORD_ENABLED = true;
   ```

2. Add timing markers in operation code:
   ```cpp
   s.record(TEVENT_AT_GMEM_LOAD);   // Before load
   s.record(TEVENT_DONE_COMPUTE);   // After compute
   ```

3. Access timing data after kernel:
   ```python
   timings = globals_dict['timings']
   print(timings[layer_idx])  # View timing for specific layer
   ```

## Common Issues

### Build Errors

**Error**: `THUNDERKITTENS_ROOT not set`
**Fix**: Export environment variables from repo root

**Error**: `fatal error: kittens.cuh: No such file or directory`
**Fix**: Ensure submodule is initialized: `git submodule update --init --recursive`

**Error**: `undefined reference to python symbols`
**Fix**: Check `PYTHON_VERSION` matches your Python installation

### Runtime Errors

**Error**: `CUDA error: illegal memory access`
**Fix**: Check TMA descriptor alignment (128-byte requirement)

**Error**: Deadlock (kernel hangs)
**Fix**: Verify barrier synchronization counts match expected arrivals

**Error**: Wrong results
**Fix**:
1. Test operation standalone first
2. Check instruction parsing (especially `inst[1]`, `inst[2]`, ...)
3. Validate barrier dependencies between operations

### Debugging

Enable debug output:
```bash
# In Makefile, uncomment:
NVCCFLAGS+= -DMK_DEBUG -G
```

Add device-side prints:
```cpp
if (warpid() == 0 && laneid() == 0) {
    printf("Token mixing: layer=%d, timestep=%d\n", inst.layer_idx, inst.timestep);
}
```

Use compute-sanitizer:
```bash
compute-sanitizer --tool memcheck python3 test_individual.py
compute-sanitizer --tool racecheck python3 test_megakernel.py
```

## Next Steps

### Immediate TODOs

1. **Implement Channel Mixing**:
   - Create `channel_mixing.cu`
   - MLP with gating mechanism
   - Projections: key, value, receptance weights
   - Test standalone, then integrate

2. **Implement Layer Norm**:
   - Create `layer_norm.cu`
   - RMSNorm or LayerNorm
   - Shared reduction across warps
   - Fuse with subsequent operations if possible

3. **Add WKV Recurrence** (optional):
   - Implement WKV time-mixing attention
   - Requires recurrent state management
   - More complex than simple token mixing

### Optimization Opportunities

1. **Fuse Operations**:
   - Combine token mixing + channel mixing in single kernel
   - Reduce global memory traffic

2. **Multi-stage Pipelines**:
   - Pipeline multiple layers (Layer N+1 starts while N finishes)
   - Requires careful barrier management

3. **Parameter Fusion**:
   - Combine 6 token mixing parameters into single matrix
   - Single TMA load instead of 6

4. **Shared Memory Staging**:
   - If parameters reused across timesteps, cache in smem
   - Reduces global memory bandwidth

## References

- **ThunderKittens**: https://github.com/HazyResearch/ThunderKittens
- **Megakernels Documentation**: `../../claudocs/MEGAKERNEL_DOCUMENTATION_GUIDE.md`
- **LLaMA Megakernel**: `../low-latency-llama/` (reference implementation)
- **Token Mixing Example**: `../../rwkv_token_mixing_example.cu`

## License

Same as parent repository.

## Support

For issues or questions:
1. Check `../../CLAUDE.md` for megakernel development guidance
2. Review documented examples in `../../claudocs/`
3. Compare with LLaMA implementation in `../low-latency-llama/`
4. Open an issue in the parent repository

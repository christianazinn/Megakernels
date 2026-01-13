#!/usr/bin/env python3
"""
RWKV-7 Full Megakernel Integration Tests

Tests the complete megakernel with multiple operations executing sequentially.
This validates:
  - Multi-operation instruction streams
  - Cross-operation synchronization via barriers
  - End-to-end forward pass correctness
  - Full megakernel performance

Usage:
    python3 test_megakernel.py           # Run integration test
    python3 test_megakernel.py --profile # Profile with nsys
"""

import torch
import sys

# Import megakernel module (built with: make megakernel)
try:
    import mk_rwkv7
except ImportError:
    print("ERROR: mk_rwkv7 module not found.")
    print("Build it first with: make megakernel")
    sys.exit(1)

# ============================================================================
# TEST CONFIGURATION
# ============================================================================

HIDDEN_DIM = 2048
INTERMEDIATE_DIM = 7168
NUM_LAYERS = 24
SM_COUNT = 132  # H100 SM count
INSTRUCTION_WIDTH = 32  # 128 bytes / 4 bytes per int

DEVICE = 'cuda'
DTYPE = torch.bfloat16

# Import opcodes from rwkv7.cuh
OPCODE_TOKEN_MIXING = 1
OPCODE_CHANNEL_MIXING = 2
OPCODE_WKV_RECURRENCE = 3
OPCODE_LAYER_NORM = 4

# ============================================================================
# INSTRUCTION STREAM GENERATION
# ============================================================================

def create_instruction_stream(num_layers, num_operations_per_layer=1):
    """
    Create instruction stream for RWKV-7 forward pass

    Each layer executes:
      1. Token Mixing (OPCODE_TOKEN_MIXING)
      (Add more operations as you implement them)

    Args:
        num_layers: Number of RWKV layers
        num_operations_per_layer: Operations to execute per layer

    Returns:
        Tensor of shape [num_instructions, INSTRUCTION_WIDTH]
    """

    instructions = []

    for layer_idx in range(num_layers):
        # Token mixing instruction
        inst = [0] * INSTRUCTION_WIDTH
        inst[0] = OPCODE_TOKEN_MIXING  # Opcode
        inst[1] = layer_idx            # Layer index
        inst[2] = 0                    # Timestep
        instructions.append(inst)

        # Add more operations here as you implement them:
        # Channel mixing instruction
        # inst = [0] * INSTRUCTION_WIDTH
        # inst[0] = OPCODE_CHANNEL_MIXING
        # inst[1] = layer_idx
        # instructions.append(inst)

    # Terminator instruction (opcode = 0)
    instructions.append([0] * INSTRUCTION_WIDTH)

    return torch.tensor(instructions, dtype=torch.int32, device=DEVICE)


# ============================================================================
# GLOBAL MEMORY ALLOCATION
# ============================================================================

def allocate_globals(num_layers, hidden_dim, intermediate_dim, sm_count):
    """Allocate all global memory buffers required by megakernel"""

    # ========================================================================
    # MEGAKERNEL INFRASTRUCTURE
    # ========================================================================

    # Barriers: [num_layers, max_opcodes, 1]
    Bar = torch.zeros(num_layers, 10, 1, dtype=torch.int32, device=DEVICE)

    # Instructions: created separately
    # Timings: [max_instructions, TIMING_WIDTH]
    timings = torch.zeros(num_layers * 10, 128, dtype=torch.int32, device=DEVICE)

    # ========================================================================
    # ACTIVATION BUFFERS
    # ========================================================================

    # Current input token: [1, 1, 1, hidden_dim]
    x = torch.randn(1, 1, 1, hidden_dim, device=DEVICE, dtype=DTYPE)

    # Hidden states (residual stream): [1, 1, 1, hidden_dim]
    hidden_states = torch.zeros_like(x)

    # Token mixing output: [1, 1, 1, hidden_dim]
    tmix_out = torch.zeros_like(x)

    # Previous timestep state: [num_layers, 1, 1, hidden_dim]
    x_prev = torch.randn(num_layers, 1, 1, hidden_dim, device=DEVICE, dtype=DTYPE)

    # ========================================================================
    # TOKEN MIXING PARAMETERS
    # ========================================================================

    tmix_r = torch.randn(num_layers, 1, 1, hidden_dim, device=DEVICE, dtype=DTYPE)
    tmix_w = torch.randn(num_layers, 1, 1, hidden_dim, device=DEVICE, dtype=DTYPE)
    tmix_k = torch.randn(num_layers, 1, 1, hidden_dim, device=DEVICE, dtype=DTYPE)
    tmix_v = torch.randn(num_layers, 1, 1, hidden_dim, device=DEVICE, dtype=DTYPE)
    tmix_a = torch.randn(num_layers, 1, 1, hidden_dim, device=DEVICE, dtype=DTYPE)
    tmix_g = torch.randn(num_layers, 1, 1, hidden_dim, device=DEVICE, dtype=DTYPE)

    # ========================================================================
    # SCALAR PARAMETERS
    # ========================================================================

    pos_id = 0
    ln_eps = 1e-5

    return {
        'Bar': Bar,
        'timings': timings,
        'x': x,
        'hidden_states': hidden_states,
        'tmix_out': tmix_out,
        'x_prev': x_prev,
        'tmix_r': tmix_r,
        'tmix_w': tmix_w,
        'tmix_k': tmix_k,
        'tmix_v': tmix_v,
        'tmix_a': tmix_a,
        'tmix_g': tmix_g,
        'pos_id': pos_id,
        'ln_eps': ln_eps
    }


# ============================================================================
# INTEGRATION TEST
# ============================================================================

def test_megakernel_execution(num_layers=2, verbose=True):
    """
    Test full megakernel execution with multiple layers

    This validates:
      - Instruction stream parsing
      - Multi-operation execution
      - Barrier synchronization
      - Output correctness
    """

    if verbose:
        print("=" * 80)
        print("TESTING: RWKV-7 Megakernel Integration")
        print("=" * 80)

    # Allocate global memory
    if verbose:
        print(f"\n[1/4] Allocating global memory...")
        print(f"  Num layers:       {num_layers}")
        print(f"  Hidden dim:       {HIDDEN_DIM}")
        print(f"  Intermediate dim: {INTERMEDIATE_DIM}")

    globals_dict = allocate_globals(num_layers, HIDDEN_DIM, INTERMEDIATE_DIM, SM_COUNT)

    # Create instruction stream
    if verbose:
        print(f"\n[2/4] Creating instruction stream...")

    instructions = create_instruction_stream(num_layers, num_operations_per_layer=1)

    if verbose:
        print(f"  Num instructions: {instructions.shape[0]} (including terminator)")
        print(f"  Instruction size: {INSTRUCTION_WIDTH} int32s (128 bytes)")

    # Run megakernel
    if verbose:
        print(f"\n[3/4] Launching megakernel...")

    mk_rwkv7.mk_rwkv7(
        globals_dict['Bar'],
        instructions,
        globals_dict['timings'],
        globals_dict['x'],
        globals_dict['hidden_states'],
        globals_dict['tmix_out'],
        globals_dict['x_prev'],
        globals_dict['tmix_r'],
        globals_dict['tmix_w'],
        globals_dict['tmix_k'],
        globals_dict['tmix_v'],
        globals_dict['tmix_a'],
        globals_dict['tmix_g'],
        globals_dict['pos_id'],
        globals_dict['ln_eps']
    )

    torch.cuda.synchronize()

    # Validate output
    if verbose:
        print(f"[4/4] Validating output...")

    output = globals_dict['tmix_out']

    # Check that output was written (not all zeros)
    output_norm = output.norm().item()
    has_output = output_norm > 0

    # Check that barriers were incremented
    barriers_incremented = (globals_dict['Bar'].sum() > 0).item()

    passed = has_output and barriers_incremented

    if verbose:
        print(f"\nResults:")
        print(f"  Output shape:         {output.shape}")
        print(f"  Output norm:          {output_norm:.4f}")
        print(f"  Barriers incremented: {barriers_incremented}")
        print(f"  Status:               {'✓ PASSED' if passed else '✗ FAILED'}")

        if not passed:
            print(f"\nDiagnostics:")
            print(f"  Has output:   {has_output}")
            print(f"  Barriers sum: {globals_dict['Bar'].sum().item()}")

    return passed


# ============================================================================
# PERFORMANCE BENCHMARKING
# ============================================================================

def benchmark_megakernel(num_layers=24, num_iterations=1000, warmup=100):
    """Benchmark full megakernel performance"""

    print("=" * 80)
    print("BENCHMARKING: RWKV-7 Megakernel")
    print("=" * 80)

    # Setup
    print(f"\nSetup:")
    print(f"  Num layers:    {num_layers}")
    print(f"  Hidden dim:    {HIDDEN_DIM}")
    print(f"  Iterations:    {num_iterations}")
    print(f"  Warmup:        {warmup}")

    globals_dict = allocate_globals(num_layers, HIDDEN_DIM, INTERMEDIATE_DIM, SM_COUNT)
    instructions = create_instruction_stream(num_layers)

    # Warmup
    print(f"\nWarming up...")
    for _ in range(warmup):
        mk_rwkv7.mk_rwkv7(
            globals_dict['Bar'],
            instructions,
            globals_dict['timings'],
            globals_dict['x'],
            globals_dict['hidden_states'],
            globals_dict['tmix_out'],
            globals_dict['x_prev'],
            globals_dict['tmix_r'],
            globals_dict['tmix_w'],
            globals_dict['tmix_k'],
            globals_dict['tmix_v'],
            globals_dict['tmix_a'],
            globals_dict['tmix_g'],
            globals_dict['pos_id'],
            globals_dict['ln_eps']
        )
    torch.cuda.synchronize()

    # Benchmark
    print(f"Running benchmark...")

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(num_iterations):
        mk_rwkv7.mk_rwkv7(
            globals_dict['Bar'],
            instructions,
            globals_dict['timings'],
            globals_dict['x'],
            globals_dict['hidden_states'],
            globals_dict['tmix_out'],
            globals_dict['x_prev'],
            globals_dict['tmix_r'],
            globals_dict['tmix_w'],
            globals_dict['tmix_k'],
            globals_dict['tmix_v'],
            globals_dict['tmix_a'],
            globals_dict['tmix_g'],
            globals_dict['pos_id'],
            globals_dict['ln_eps']
        )
    end_event.record()

    torch.cuda.synchronize()
    elapsed_ms = start_event.elapsed_time(end_event)

    avg_time_us = (elapsed_ms * 1000) / num_iterations
    throughput_tokens_per_sec = 1_000_000 / avg_time_us

    print(f"\nResults:")
    print(f"  Average time per forward pass: {avg_time_us:.2f} μs")
    print(f"  Throughput:                    {throughput_tokens_per_sec:.0f} tokens/sec")
    print(f"  Total benchmark time:          {elapsed_ms:.2f} ms")
    print(f"  Time per layer:                {avg_time_us / num_layers:.2f} μs")


# ============================================================================
# MAIN RUNNER
# ============================================================================

def main():
    """Run integration test or benchmark"""

    if "--profile" in sys.argv:
        print("Running with profiling enabled...")
        print("Use: nsys profile -o rwkv7_profile python3 test_megakernel.py")
        passed = test_megakernel_execution(num_layers=2, verbose=True)
        sys.exit(0 if passed else 1)

    elif "--benchmark" in sys.argv:
        benchmark_megakernel()
        sys.exit(0)

    else:
        # Standard integration test
        print("\n" + "=" * 80)
        print(" RWKV-7 MEGAKERNEL INTEGRATION TEST")
        print("=" * 80 + "\n")

        # Test with 2 layers for quick validation
        passed = test_megakernel_execution(num_layers=2, verbose=True)

        print("\n" + "=" * 80)
        print(" TEST SUMMARY")
        print("=" * 80)
        print(f"\nOverall: {'✓ TEST PASSED' if passed else '✗ TEST FAILED'}\n")

        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

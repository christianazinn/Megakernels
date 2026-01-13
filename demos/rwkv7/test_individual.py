#!/usr/bin/env python3
"""
RWKV-7 Individual Operation Tests

Tests each megakernel operation in isolation using the standalone test harness.
This allows for:
  - Fast iteration during development
  - Easy debugging of individual operations
  - Validation against reference implementations
  - Profiling of individual operation performance

Usage:
    python3 test_individual.py              # Run all tests
    python3 test_individual.py token_mixing # Run specific test
"""

import torch
import sys

# Import standalone test module (built with: make standalone)
try:
    import test_standalone
except ImportError:
    print("ERROR: test_standalone module not found.")
    print("Build it first with: make standalone")
    sys.exit(1)

# ============================================================================
# TEST CONFIGURATION
# ============================================================================

HIDDEN_DIM = 2048
NUM_LAYERS = 24
SM_COUNT = 132  # H100 SM count

DEVICE = 'cuda'
DTYPE = torch.bfloat16

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_test_tensors():
    """Create global memory buffers for testing"""

    # Input activations (single token)
    x = torch.randn(1, 1, 1, HIDDEN_DIM, device=DEVICE, dtype=DTYPE)

    # Previous timestep state (per layer)
    x_prev = torch.randn(NUM_LAYERS, 1, 1, HIDDEN_DIM, device=DEVICE, dtype=DTYPE)

    # Token mixing parameters (per layer)
    tmix_r = torch.randn(NUM_LAYERS, 1, 1, HIDDEN_DIM, device=DEVICE, dtype=DTYPE)
    tmix_w = torch.randn(NUM_LAYERS, 1, 1, HIDDEN_DIM, device=DEVICE, dtype=DTYPE)
    tmix_k = torch.randn(NUM_LAYERS, 1, 1, HIDDEN_DIM, device=DEVICE, dtype=DTYPE)
    tmix_v = torch.randn(NUM_LAYERS, 1, 1, HIDDEN_DIM, device=DEVICE, dtype=DTYPE)
    tmix_a = torch.randn(NUM_LAYERS, 1, 1, HIDDEN_DIM, device=DEVICE, dtype=DTYPE)
    tmix_g = torch.randn(NUM_LAYERS, 1, 1, HIDDEN_DIM, device=DEVICE, dtype=DTYPE)

    # Output buffer
    tmix_out = torch.zeros_like(x)

    # Synchronization barriers [num_layers, max_opcodes, 1]
    Bar = torch.zeros(NUM_LAYERS, 10, 1, dtype=torch.int32, device=DEVICE)

    # Scalar parameters
    pos_id = 0

    return {
        'x': x,
        'x_prev': x_prev,
        'tmix_r': tmix_r,
        'tmix_w': tmix_w,
        'tmix_k': tmix_k,
        'tmix_v': tmix_v,
        'tmix_a': tmix_a,
        'tmix_g': tmix_g,
        'tmix_out': tmix_out,
        'Bar': Bar,
        'pos_id': pos_id
    }


def reference_token_mixing(x, x_prev, params, layer_idx=0):
    """
    Reference implementation of RWKV token mixing

    For each parameter p in params:
        xx = x_prev - x_curr
        out = x_curr + xx * p

    This is equivalent to: out = x_curr * (1 - p) + x_prev * p
    """
    x_curr = x[0, 0, 0]  # [hidden_dim]
    x_p = x_prev[layer_idx, 0, 0]  # [hidden_dim]

    xx = x_p - x_curr
    out = x_curr + xx * params[layer_idx, 0, 0]

    return out


# ============================================================================
# TOKEN MIXING TEST
# ============================================================================

def test_token_mixing(verbose=True):
    """Test token mixing operation against reference implementation"""

    if verbose:
        print("=" * 80)
        print("TESTING: Token Mixing Operation")
        print("=" * 80)

    # Create test tensors
    tensors = create_test_tensors()

    # Run standalone kernel
    if verbose:
        print("\n[1/3] Running standalone kernel...")

    test_standalone.test_token_mixing(
        tensors['x'],
        tensors['x_prev'],
        tensors['tmix_r'],
        tensors['tmix_w'],
        tensors['tmix_k'],
        tensors['tmix_v'],
        tensors['tmix_a'],
        tensors['tmix_g'],
        tensors['tmix_out'],
        tensors['Bar'],
        tensors['pos_id']
    )

    torch.cuda.synchronize()

    # Validate against reference implementation
    if verbose:
        print("[2/3] Computing reference implementation...")

    expected = reference_token_mixing(
        tensors['x'],
        tensors['x_prev'],
        tensors['tmix_r'],  # Using 'r' parameter for validation
        layer_idx=0
    )

    # Compare results
    if verbose:
        print("[3/3] Comparing results...")

    result = tensors['tmix_out'][0, 0, 0]
    max_error = (result - expected).abs().max().item()
    mean_error = (result - expected).abs().mean().item()

    # Check tolerance (bf16 has ~3 decimal digits of precision)
    tolerance = 1e-2
    passed = max_error < tolerance

    if verbose:
        print(f"\nResults:")
        print(f"  Output shape:     {result.shape}")
        print(f"  Max error:        {max_error:.6f}")
        print(f"  Mean error:       {mean_error:.6f}")
        print(f"  Tolerance:        {tolerance}")
        print(f"  Status:           {'✓ PASSED' if passed else '✗ FAILED'}")

        if not passed:
            print(f"\nFirst 10 values:")
            print(f"  Kernel output:    {result[:10].tolist()}")
            print(f"  Reference output: {expected[:10].tolist()}")

    return passed


# ============================================================================
# PERFORMANCE BENCHMARKING
# ============================================================================

def benchmark_token_mixing(num_iterations=1000, warmup=100):
    """Benchmark token mixing operation performance"""

    print("=" * 80)
    print("BENCHMARKING: Token Mixing Operation")
    print("=" * 80)

    tensors = create_test_tensors()

    # Warmup
    print(f"\nWarming up ({warmup} iterations)...")
    for _ in range(warmup):
        test_standalone.test_token_mixing(
            tensors['x'], tensors['x_prev'],
            tensors['tmix_r'], tensors['tmix_w'], tensors['tmix_k'],
            tensors['tmix_v'], tensors['tmix_a'], tensors['tmix_g'],
            tensors['tmix_out'], tensors['Bar'], tensors['pos_id']
        )
    torch.cuda.synchronize()

    # Benchmark
    print(f"Running benchmark ({num_iterations} iterations)...")

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(num_iterations):
        test_standalone.test_token_mixing(
            tensors['x'], tensors['x_prev'],
            tensors['tmix_r'], tensors['tmix_w'], tensors['tmix_k'],
            tensors['tmix_v'], tensors['tmix_a'], tensors['tmix_g'],
            tensors['tmix_out'], tensors['Bar'], tensors['pos_id']
        )
    end_event.record()

    torch.cuda.synchronize()
    elapsed_ms = start_event.elapsed_time(end_event)

    avg_time_us = (elapsed_ms * 1000) / num_iterations
    throughput_tokens_per_sec = 1_000_000 / avg_time_us

    print(f"\nResults:")
    print(f"  Average time per operation: {avg_time_us:.2f} μs")
    print(f"  Throughput:                 {throughput_tokens_per_sec:.0f} tokens/sec")
    print(f"  Total benchmark time:       {elapsed_ms:.2f} ms")


# ============================================================================
# MAIN TEST RUNNER
# ============================================================================

def main():
    """Run all tests or specific test if provided"""

    # Parse command line arguments
    if len(sys.argv) > 1:
        test_name = sys.argv[1]
        if test_name == "token_mixing":
            passed = test_token_mixing()
            sys.exit(0 if passed else 1)
        elif test_name == "benchmark":
            benchmark_token_mixing()
            sys.exit(0)
        else:
            print(f"Unknown test: {test_name}")
            print("Available tests: token_mixing, benchmark")
            sys.exit(1)

    # Run all tests
    print("\n" + "=" * 80)
    print(" RWKV-7 INDIVIDUAL OPERATION TESTS")
    print("=" * 80 + "\n")

    all_passed = True

    # Test token mixing
    passed = test_token_mixing()
    all_passed = all_passed and passed

    # Add more tests here as you implement more operations
    # passed = test_channel_mixing()
    # all_passed = all_passed and passed

    # Summary
    print("\n" + "=" * 80)
    print(" TEST SUMMARY")
    print("=" * 80)
    print(f"\nOverall: {'✓ ALL TESTS PASSED' if all_passed else '✗ SOME TESTS FAILED'}\n")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()

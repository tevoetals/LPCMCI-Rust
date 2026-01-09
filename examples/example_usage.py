#!/usr/bin/env python3
"""
Example usage of the LPCMCI Rust implementation.

This script demonstrates how to use the high-performance LPCMCI
implementation for causal discovery in time series.
"""

import numpy as np
import time

# Try importing the Rust implementation
try:
    from lpcmci import LPCMCI, get_gpu_info, list_devices
    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False
    print("Note: Rust extension not built. Run ./build.sh first.")

# Try importing tigramite for comparison
try:
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr
    import tigramite.data_processing as pp
    TIGRAMITE_AVAILABLE = True
except ImportError:
    TIGRAMITE_AVAILABLE = False
    print("Note: tigramite not installed. Comparison will be skipped.")


def generate_test_data(T: int = 1000, N: int = 5, seed: int = 42) -> np.ndarray:
    """
    Generate synthetic time series data with known causal structure.
    
    Structure:
        X0 -> X1 (lag 1)
        X1 -> X2 (lag 1)
        X0 -> X2 (lag 2)
        X3 -> X4 (lag 1)
    
    Plus some noise.
    """
    np.random.seed(seed)
    
    data = np.zeros((T, N))
    
    # Initialize with noise
    for t in range(T):
        for var in range(N):
            data[t, var] = np.random.randn() * 0.5
    
    # Add causal relationships
    for t in range(2, T):
        # X0 -> X1 (lag 1)
        data[t, 1] += 0.7 * data[t-1, 0]
        
        # X1 -> X2 (lag 1)
        data[t, 2] += 0.6 * data[t-1, 1]
        
        # X0 -> X2 (lag 2)
        data[t, 2] += 0.4 * data[t-2, 0]
        
        # X3 -> X4 (lag 1)
        data[t, 4] += 0.8 * data[t-1, 3]
    
    return data


def run_rust_lpcmci(data: np.ndarray, tau_max: int = 2, alpha: float = 0.05):
    """Run the Rust LPCMCI implementation."""
    if not RUST_AVAILABLE:
        print("Rust implementation not available")
        return None
    
    print("\n=== Rust LPCMCI ===")
    
    # Check GPU
    gpu_info = get_gpu_info()
    print(f"GPU: {gpu_info['name']} ({gpu_info['backend']})")
    
    # Create instance
    lpcmci = LPCMCI(data, significance="analytic", gpu_backend="auto")
    
    # Run and time
    start = time.time()
    result = lpcmci.run_lpcmci(
        tau_max=tau_max,
        pc_alpha=alpha,
        verbosity=0
    )
    elapsed = time.time() - start
    
    print(f"Time: {elapsed:.3f} seconds")
    
    # Print discovered links
    print("\nDiscovered links:")
    graph = result['graph']
    N = graph.shape[0]
    for i in range(N):
        for j in range(N):
            for lag in range(tau_max + 1):
                link = graph[i, j, lag]
                if link and link.strip():
                    pval = result['p_matrix'][i, j, lag]
                    val = result['val_matrix'][i, j, lag]
                    print(f"  ({i}, -{lag}) {link} ({j}, 0)  [val={val:.3f}, p={pval:.4f}]")
    
    return result, elapsed


def run_tigramite_lpcmci(data: np.ndarray, tau_max: int = 2, alpha: float = 0.05):
    """Run the tigramite LPCMCI implementation for comparison."""
    if not TIGRAMITE_AVAILABLE:
        print("\ntigramite not available for comparison")
        return None
    
    print("\n=== Tigramite LPCMCI ===")
    
    from tigramite.lpcmci import LPCMCI as TigramiteLPCMCI
    
    # Setup
    dataframe = pp.DataFrame(data)
    cond_ind_test = ParCorr(significance='analytic')
    lpcmci = TigramiteLPCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=0)
    
    # Run and time
    start = time.time()
    result = lpcmci.run_lpcmci(tau_max=tau_max, pc_alpha=alpha)
    elapsed = time.time() - start
    
    print(f"Time: {elapsed:.3f} seconds")
    
    # Print discovered links
    print("\nDiscovered links:")
    graph = result['graph']
    N = graph.shape[0]
    for i in range(N):
        for j in range(N):
            for lag in range(tau_max + 1):
                link = graph[i, j, lag]
                if link and link.strip():
                    pval = result['p_matrix'][i, j, lag]
                    val = result['val_matrix'][i, j, lag]
                    print(f"  ({i}, -{lag}) {link} ({j}, 0)  [val={val:.3f}, p={pval:.4f}]")
    
    return result, elapsed


def benchmark_comparison():
    """Compare performance between Rust and Python implementations."""
    print("\n" + "="*60)
    print("PERFORMANCE BENCHMARK")
    print("="*60)
    
    sizes = [
        (500, 5),
        (1000, 5),
        (2000, 10),
    ]
    
    results = []
    
    for T, N in sizes:
        print(f"\n--- Dataset: {T} samples x {N} variables ---")
        
        data = generate_test_data(T, N)
        
        rust_time = None
        tigramite_time = None
        
        if RUST_AVAILABLE:
            _, rust_time = run_rust_lpcmci(data, tau_max=2)
        
        if TIGRAMITE_AVAILABLE:
            try:
                _, tigramite_time = run_tigramite_lpcmci(data, tau_max=2)
            except Exception as e:
                print(f"tigramite error: {e}")
        
        if rust_time and tigramite_time:
            speedup = tigramite_time / rust_time
            results.append((T, N, rust_time, tigramite_time, speedup))
            print(f"\nSpeedup: {speedup:.1f}x")
    
    if results:
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        print(f"{'Size':<15} {'Rust':<12} {'Tigramite':<12} {'Speedup':<10}")
        print("-"*50)
        for T, N, rt, tt, speedup in results:
            print(f"{T}x{N:<10} {rt:<12.3f} {tt:<12.3f} {speedup:.1f}x")


def main():
    """Main example function."""
    print("="*60)
    print("LPCMCI Rust - Example Usage")
    print("="*60)
    
    # Generate data
    print("\nGenerating test data with known causal structure...")
    print("  X0 -> X1 (lag 1)")
    print("  X1 -> X2 (lag 1)")
    print("  X0 -> X2 (lag 2)")
    print("  X3 -> X4 (lag 1)")
    
    data = generate_test_data(T=1000, N=5)
    print(f"Data shape: {data.shape}")
    
    # Run Rust implementation
    rust_result = run_rust_lpcmci(data, tau_max=2, alpha=0.01)
    
    # Run tigramite for comparison
    if TIGRAMITE_AVAILABLE:
        tigramite_result = run_tigramite_lpcmci(data, tau_max=2, alpha=0.01)
    
    # Run benchmark
    benchmark_comparison()


if __name__ == "__main__":
    main()

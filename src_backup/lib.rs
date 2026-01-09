//! LPCMCI - High-Performance Causal Discovery for Time Series
//! 
//! This crate provides a Rust implementation of the LPCMCI (Latent PCMCI)
//! algorithm for causal discovery in time series with latent confounders.
//! 
//! # Features
//! 
//! - **Vectorized Operations**: Uses ndarray for efficient array operations
//! - **Parallel Processing**: Leverages Rayon for multi-core parallelism
//! - **GPU Acceleration**: Supports CUDA (NVIDIA) and OpenCL (AMD/Intel)
//! - **Python Bindings**: Seamless integration with Python via PyO3
//! - **Polars/NumPy Compatibility**: Works directly with Polars DataFrames
//! 
//! # Example Usage from Python
//! 
//! ```python
//! import polars as pl
//! import lpcmci
//! 
//! # Load your data
//! df = pl.read_csv("data.csv")
//! 
//! # Create LPCMCI instance
//! algo = lpcmci.LPCMCI(df, significance="analytic", gpu_backend="auto")
//! 
//! # Run the algorithm
//! result = algo.run_lpcmci(tau_max=3, pc_alpha=0.05)
//! 
//! # Access results
//! graph = result['graph']
//! val_matrix = result['val_matrix']
//! p_matrix = result['p_matrix']
//! ```
//! 
//! # Performance
//! 
//! The Rust implementation achieves significant speedups over the Python
//! original through:
//! 
//! 1. **Batch CI Testing**: Precomputes covariance matrix for O(1) lookup
//! 2. **Parallel Combinations**: Tests conditioning sets in parallel
//! 3. **GPU Acceleration**: Offloads matrix operations to GPU
//! 4. **Cache-Friendly Layout**: Data structures optimized for CPU cache
//! 
//! Typical speedups range from 10x-100x depending on data size and GPU.

#![allow(dead_code)]
#![allow(unused_variables)]

pub mod types;
pub mod cond_ind_test;
pub mod lpcmci;
pub mod gpu;

#[cfg(feature = "python")]
pub mod python;

// Re-exports for convenience
pub use types::*;
pub use lpcmci::LPCMCI;
pub use cond_ind_test::{ParCorr, BatchParCorr, CondIndTest};
pub use gpu::{GpuBackend, GpuAccelerator, create_accelerator, detect_gpu};

/// Library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Check if CUDA support is available
pub fn has_cuda() -> bool {
    #[cfg(feature = "cuda")]
    {
        cudarc::driver::CudaDevice::new(0).is_ok()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Check if OpenCL support is available
pub fn has_opencl() -> bool {
    #[cfg(feature = "opencl")]
    {
        if let Ok(platforms) = opencl3::platform::get_platforms() {
            for platform in platforms {
                if platform.get_devices(opencl3::device::CL_DEVICE_TYPE_GPU).is_ok() {
                    return true;
                }
            }
        }
        false
    }
    #[cfg(not(feature = "opencl"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    
    #[test]
    fn test_version() {
        assert!(!VERSION.is_empty());
    }
    
    #[test]
    fn test_gpu_detection() {
        let backend = detect_gpu();
        println!("Detected backend: {:?}", backend);
    }
    
    #[test]
    fn test_end_to_end() {
        // Create simple test data with known causal structure
        // X0 -> X1 -> X2 (chain)
        let mut data = ndarray::Array2::<f64>::zeros((100, 3));
        
        let mut rng = rand::thread_rng();
        use rand::Rng;
        
        for t in 0..100 {
            data[[t, 0]] = rng.gen::<f64>();
            if t > 0 {
                data[[t, 1]] = 0.8 * data[[t-1, 0]] + 0.2 * rng.gen::<f64>();
                data[[t, 2]] = 0.8 * data[[t-1, 1]] + 0.2 * rng.gen::<f64>();
            }
        }
        
        let mut lpcmci = LPCMCI::new(data, "analytic", GpuBackend::None);
        
        let config = LPCMCIConfig {
            tau_max: 2,
            pc_alpha: 0.05,
            verbosity: 0,
            ..Default::default()
        };
        
        let result = lpcmci.run(config, None);
        
        // Check result shapes
        assert_eq!(result.graph.shape(), &[3, 3, 3]);
        assert_eq!(result.val_matrix.shape(), &[3, 3, 3]);
        assert_eq!(result.p_matrix.shape(), &[3, 3, 3]);
    }
}

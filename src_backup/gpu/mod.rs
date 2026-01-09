//! GPU Acceleration Module
//! 
//! Provides GPU-accelerated implementations of the computationally intensive
//! parts of LPCMCI, supporting both CUDA (NVIDIA) and OpenCL (AMD/Intel/other).

use ndarray::{Array1, Array2};
use std::sync::Arc;

/// GPU backend selection
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBackend {
    /// No GPU acceleration
    None,
    /// NVIDIA CUDA
    Cuda,
    /// OpenCL (AMD, Intel, etc.)
    OpenCL,
    /// Vulkan compute (experimental)
    Vulkan,
    /// Automatic detection
    Auto,
}

/// GPU device information
#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub backend: GpuBackend,
    pub memory_bytes: u64,
    pub compute_units: u32,
    pub max_workgroup_size: usize,
}

/// Trait for GPU-accelerated operations
pub trait GpuAccelerator: Send + Sync {
    /// Get device information
    fn device_info(&self) -> &GpuDeviceInfo;
    
    /// Compute batch correlations on GPU
    fn batch_correlations(
        &self,
        data: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Vec<f64>;
    
    /// Compute batch partial correlations on GPU
    fn batch_partial_correlations(
        &self,
        data: &Array2<f64>,
        x_indices: &[usize],
        y_indices: &[usize],
        z_indices: &[Vec<usize>],
    ) -> Vec<f64>;
    
    /// Matrix inverse batch (for precision matrix computation)
    fn batch_matrix_inverse(
        &self,
        matrices: &[Array2<f64>],
    ) -> Vec<Array2<f64>>;
    
    /// Covariance matrix computation
    fn compute_covariance(&self, data: &Array2<f64>) -> Array2<f64>;
}

/// CPU fallback implementation (always available)
pub struct CpuAccelerator {
    info: GpuDeviceInfo,
}

impl CpuAccelerator {
    pub fn new() -> Self {
        Self {
            info: GpuDeviceInfo {
                name: "CPU (Rayon parallel)".to_string(),
                backend: GpuBackend::None,
                memory_bytes: 0,
                compute_units: rayon::current_num_threads() as u32,
                max_workgroup_size: 1024,
            },
        }
    }
}

impl Default for CpuAccelerator {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuAccelerator for CpuAccelerator {
    fn device_info(&self) -> &GpuDeviceInfo {
        &self.info
    }
    
    fn batch_correlations(
        &self,
        data: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Vec<f64> {
        use rayon::prelude::*;
        
        pairs.par_iter()
            .map(|&(i, j)| {
                let x = data.column(i);
                let y = data.column(j);
                correlation(x.as_slice().unwrap(), y.as_slice().unwrap())
            })
            .collect()
    }
    
    fn batch_partial_correlations(
        &self,
        data: &Array2<f64>,
        x_indices: &[usize],
        y_indices: &[usize],
        z_indices: &[Vec<usize>],
    ) -> Vec<f64> {
        use rayon::prelude::*;
        
        (0..x_indices.len())
            .into_par_iter()
            .map(|i| {
                let x_col = data.column(x_indices[i]);
                let y_col = data.column(y_indices[i]);
                
                if z_indices[i].is_empty() {
                    correlation(x_col.as_slice().unwrap(), y_col.as_slice().unwrap())
                } else {
                    let z_cols: Vec<_> = z_indices[i].iter()
                        .map(|&idx| data.column(idx).to_owned())
                        .collect();
                    
                    partial_correlation_cpu(
                        x_col.as_slice().unwrap(),
                        y_col.as_slice().unwrap(),
                        &z_cols,
                    )
                }
            })
            .collect()
    }
    
    fn batch_matrix_inverse(
        &self,
        matrices: &[Array2<f64>],
    ) -> Vec<Array2<f64>> {
        use rayon::prelude::*;
        use ndarray_linalg::Inverse;
        
        matrices.par_iter()
            .map(|m| {
                m.inv().unwrap_or_else(|_| {
                    // Add regularization if singular
                    let mut reg = m.clone();
                    for i in 0..reg.nrows() {
                        reg[[i, i]] += 1e-6;
                    }
                    reg.inv().unwrap_or_else(|_| Array2::eye(m.nrows()))
                })
            })
            .collect()
    }
    
    fn compute_covariance(&self, data: &Array2<f64>) -> Array2<f64> {
        let n = data.nrows() as f64;
        let mean = data.mean_axis(ndarray::Axis(0)).unwrap();
        
        let centered: Array2<f64> = data - &mean;
        centered.t().dot(&centered) / (n - 1.0)
    }
}

fn correlation(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    
    let mut sum_xy = 0.0;
    let mut sum_x2 = 0.0;
    let mut sum_y2 = 0.0;
    
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mean_x;
        let dy = yi - mean_y;
        sum_xy += dx * dy;
        sum_x2 += dx * dx;
        sum_y2 += dy * dy;
    }
    
    if sum_x2.abs() < 1e-10 || sum_y2.abs() < 1e-10 {
        return 0.0;
    }
    
    sum_xy / (sum_x2 * sum_y2).sqrt()
}

fn partial_correlation_cpu(x: &[f64], y: &[f64], z: &[Array1<f64>]) -> f64 {
    use ndarray::Array2;
    use ndarray_linalg::Solve;
    
    let n = x.len();
    let p = z.len();
    
    // Build Z matrix
    let mut z_mat = Array2::zeros((n, p));
    for (j, z_col) in z.iter().enumerate() {
        z_mat.column_mut(j).assign(z_col);
    }
    
    // Compute residuals via OLS
    let z_t = z_mat.t();
    let mut z_tz = z_t.dot(&z_mat);
    
    // Regularization
    for i in 0..p {
        z_tz[[i, i]] += 1e-10;
    }
    
    let x_arr = Array1::from_vec(x.to_vec());
    let y_arr = Array1::from_vec(y.to_vec());
    
    let z_tx = z_t.dot(&x_arr);
    let z_ty = z_t.dot(&y_arr);
    
    let beta_x = match z_tz.solve(&z_tx) {
        Ok(b) => b,
        Err(_) => return 0.0,
    };
    
    let beta_y = match z_tz.solve(&z_ty) {
        Ok(b) => b,
        Err(_) => return 0.0,
    };
    
    let resid_x = &x_arr - &z_mat.dot(&beta_x);
    let resid_y = &y_arr - &z_mat.dot(&beta_y);
    
    correlation(resid_x.as_slice().unwrap(), resid_y.as_slice().unwrap())
}

// =============================================================================
// CUDA Implementation
// =============================================================================

#[cfg(feature = "cuda")]
pub mod cuda {
    use super::*;
    use cudarc::driver::*;
    use cudarc::nvrtc::compile_ptx;
    
    const CORRELATION_KERNEL: &str = r#"
extern "C" __global__ void batch_correlation(
    const double* __restrict__ data,
    const int* __restrict__ pairs,
    double* __restrict__ results,
    int n_samples,
    int n_pairs,
    int n_cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;
    
    int col_i = pairs[idx * 2];
    int col_j = pairs[idx * 2 + 1];
    
    // Compute means
    double sum_x = 0.0, sum_y = 0.0;
    for (int t = 0; t < n_samples; t++) {
        sum_x += data[t * n_cols + col_i];
        sum_y += data[t * n_cols + col_j];
    }
    double mean_x = sum_x / n_samples;
    double mean_y = sum_y / n_samples;
    
    // Compute correlation
    double sum_xy = 0.0, sum_x2 = 0.0, sum_y2 = 0.0;
    for (int t = 0; t < n_samples; t++) {
        double dx = data[t * n_cols + col_i] - mean_x;
        double dy = data[t * n_cols + col_j] - mean_y;
        sum_xy += dx * dy;
        sum_x2 += dx * dx;
        sum_y2 += dy * dy;
    }
    
    double denom = sqrt(sum_x2 * sum_y2);
    results[idx] = (denom > 1e-10) ? (sum_xy / denom) : 0.0;
}

extern "C" __global__ void compute_covariance(
    const double* __restrict__ data,
    double* __restrict__ cov,
    const double* __restrict__ means,
    int n_samples,
    int n_cols
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i >= n_cols || j >= n_cols) return;
    
    double sum = 0.0;
    for (int t = 0; t < n_samples; t++) {
        double di = data[t * n_cols + i] - means[i];
        double dj = data[t * n_cols + j] - means[j];
        sum += di * dj;
    }
    
    cov[i * n_cols + j] = sum / (n_samples - 1);
}
"#;

    pub struct CudaAccelerator {
        device: Arc<CudaDevice>,
        info: GpuDeviceInfo,
        correlation_kernel: CudaFunction,
        covariance_kernel: CudaFunction,
    }
    
    impl CudaAccelerator {
        pub fn new(device_id: usize) -> Result<Self, Box<dyn std::error::Error>> {
            let device = CudaDevice::new(device_id)?;
            
            // Compile kernels
            let ptx = compile_ptx(CORRELATION_KERNEL)?;
            device.load_ptx(ptx, "lpcmci_kernels", &["batch_correlation", "compute_covariance"])?;
            
            let correlation_kernel = device.get_func("lpcmci_kernels", "batch_correlation")?;
            let covariance_kernel = device.get_func("lpcmci_kernels", "compute_covariance")?;
            
            let props = device.attribute(CudaDeviceAttribute::TotalConstMemory)?;
            
            let info = GpuDeviceInfo {
                name: format!("CUDA Device {}", device_id),
                backend: GpuBackend::Cuda,
                memory_bytes: device.mem_info()?.0 as u64,
                compute_units: device.attribute(CudaDeviceAttribute::MultiprocessorCount)? as u32,
                max_workgroup_size: device.attribute(CudaDeviceAttribute::MaxThreadsPerBlock)? as usize,
            };
            
            Ok(Self {
                device: Arc::new(device),
                info,
                correlation_kernel,
                covariance_kernel,
            })
        }
    }
    
    impl GpuAccelerator for CudaAccelerator {
        fn device_info(&self) -> &GpuDeviceInfo {
            &self.info
        }
        
        fn batch_correlations(
            &self,
            data: &Array2<f64>,
            pairs: &[(usize, usize)],
        ) -> Vec<f64> {
            let n_samples = data.nrows();
            let n_cols = data.ncols();
            let n_pairs = pairs.len();
            
            // Flatten data for GPU
            let data_flat: Vec<f64> = data.iter().copied().collect();
            let pairs_flat: Vec<i32> = pairs.iter()
                .flat_map(|&(i, j)| vec![i as i32, j as i32])
                .collect();
            
            // Allocate GPU memory
            let d_data = self.device.htod_copy(data_flat).unwrap();
            let d_pairs = self.device.htod_copy(pairs_flat).unwrap();
            let d_results = self.device.alloc_zeros::<f64>(n_pairs).unwrap();
            
            // Launch kernel
            let block_size = 256;
            let grid_size = (n_pairs + block_size - 1) / block_size;
            
            unsafe {
                self.correlation_kernel.launch(
                    LaunchConfig::for_num_elems(n_pairs as u32),
                    (&d_data, &d_pairs, &d_results, n_samples as i32, n_pairs as i32, n_cols as i32),
                ).unwrap();
            }
            
            // Copy results back
            self.device.dtoh_sync_copy(&d_results).unwrap()
        }
        
        fn batch_partial_correlations(
            &self,
            data: &Array2<f64>,
            x_indices: &[usize],
            y_indices: &[usize],
            z_indices: &[Vec<usize>],
        ) -> Vec<f64> {
            // For partial correlations, we use the CPU implementation
            // as it requires more complex memory management
            // TODO: Implement GPU version for large batch sizes
            let cpu = CpuAccelerator::new();
            cpu.batch_partial_correlations(data, x_indices, y_indices, z_indices)
        }
        
        fn batch_matrix_inverse(
            &self,
            matrices: &[Array2<f64>],
        ) -> Vec<Array2<f64>> {
            // cuBLAS batch inverse would be better, but fallback to CPU for now
            let cpu = CpuAccelerator::new();
            cpu.batch_matrix_inverse(matrices)
        }
        
        fn compute_covariance(&self, data: &Array2<f64>) -> Array2<f64> {
            let n_samples = data.nrows();
            let n_cols = data.ncols();
            
            // Compute means on CPU (small operation)
            let means: Vec<f64> = data.mean_axis(ndarray::Axis(0))
                .unwrap()
                .to_vec();
            
            // Flatten data
            let data_flat: Vec<f64> = data.iter().copied().collect();
            
            // Allocate GPU memory
            let d_data = self.device.htod_copy(data_flat).unwrap();
            let d_means = self.device.htod_copy(means).unwrap();
            let d_cov = self.device.alloc_zeros::<f64>(n_cols * n_cols).unwrap();
            
            // Launch kernel with 2D grid
            let block_size = 16;
            let grid_size = (n_cols + block_size - 1) / block_size;
            
            unsafe {
                self.covariance_kernel.launch(
                    LaunchConfig {
                        block_dim: (block_size as u32, block_size as u32, 1),
                        grid_dim: (grid_size as u32, grid_size as u32, 1),
                        shared_mem_bytes: 0,
                    },
                    (&d_data, &d_cov, &d_means, n_samples as i32, n_cols as i32),
                ).unwrap();
            }
            
            // Copy back and reshape
            let cov_flat = self.device.dtoh_sync_copy(&d_cov).unwrap();
            Array2::from_shape_vec((n_cols, n_cols), cov_flat).unwrap()
        }
    }
}

// =============================================================================
// OpenCL Implementation (for AMD and other GPUs)
// =============================================================================

#[cfg(feature = "opencl")]
pub mod opencl {
    use super::*;
    use opencl3::command_queue::CommandQueue;
    use opencl3::context::Context;
    use opencl3::device::{Device, CL_DEVICE_TYPE_GPU};
    use opencl3::kernel::{Kernel, ExecuteKernel};
    use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_WRITE_ONLY, CL_MEM_READ_WRITE};
    use opencl3::platform::get_platforms;
    use opencl3::program::Program;
    use opencl3::types::cl_double;
    
    const OPENCL_CORRELATION_KERNEL: &str = r#"
__kernel void batch_correlation(
    __global const double* data,
    __global const int* pairs,
    __global double* results,
    int n_samples,
    int n_pairs,
    int n_cols
) {
    int idx = get_global_id(0);
    if (idx >= n_pairs) return;
    
    int col_i = pairs[idx * 2];
    int col_j = pairs[idx * 2 + 1];
    
    double sum_x = 0.0, sum_y = 0.0;
    for (int t = 0; t < n_samples; t++) {
        sum_x += data[t * n_cols + col_i];
        sum_y += data[t * n_cols + col_j];
    }
    double mean_x = sum_x / n_samples;
    double mean_y = sum_y / n_samples;
    
    double sum_xy = 0.0, sum_x2 = 0.0, sum_y2 = 0.0;
    for (int t = 0; t < n_samples; t++) {
        double dx = data[t * n_cols + col_i] - mean_x;
        double dy = data[t * n_cols + col_j] - mean_y;
        sum_xy += dx * dy;
        sum_x2 += dx * dx;
        sum_y2 += dy * dy;
    }
    
    double denom = sqrt(sum_x2 * sum_y2);
    results[idx] = (denom > 1e-10) ? (sum_xy / denom) : 0.0;
}

__kernel void compute_covariance(
    __global const double* data,
    __global double* cov,
    __global const double* means,
    int n_samples,
    int n_cols
) {
    int i = get_global_id(0);
    int j = get_global_id(1);
    
    if (i >= n_cols || j >= n_cols) return;
    
    double sum = 0.0;
    for (int t = 0; t < n_samples; t++) {
        double di = data[t * n_cols + i] - means[i];
        double dj = data[t * n_cols + j] - means[j];
        sum += di * dj;
    }
    
    cov[i * n_cols + j] = sum / (n_samples - 1);
}
"#;
    
    pub struct OpenCLAccelerator {
        context: Context,
        queue: CommandQueue,
        program: Program,
        info: GpuDeviceInfo,
    }
    
    impl OpenCLAccelerator {
        pub fn new(platform_id: usize, device_id: usize) -> Result<Self, Box<dyn std::error::Error>> {
            let platforms = get_platforms()?;
            let platform = platforms.get(platform_id)
                .ok_or("Platform not found")?;
            
            let devices = platform.get_devices(CL_DEVICE_TYPE_GPU)?;
            let device = devices.get(device_id)
                .ok_or("Device not found")?;
            
            let context = Context::from_device(&device)?;
            let queue = CommandQueue::create_default_with_properties(&context, 0, 0)?;
            
            let program = Program::create_and_build_from_source(&context, OPENCL_CORRELATION_KERNEL, "")?;
            
            let device_info = GpuDeviceInfo {
                name: device.name()?,
                backend: GpuBackend::OpenCL,
                memory_bytes: device.global_mem_size()?,
                compute_units: device.max_compute_units()?,
                max_workgroup_size: device.max_work_group_size()?,
            };
            
            Ok(Self {
                context,
                queue,
                program,
                info: device_info,
            })
        }
        
        pub fn list_devices() -> Vec<String> {
            let mut result = Vec::new();
            if let Ok(platforms) = get_platforms() {
                for (p_idx, platform) in platforms.iter().enumerate() {
                    if let Ok(devices) = platform.get_devices(CL_DEVICE_TYPE_GPU) {
                        for (d_idx, device) in devices.iter().enumerate() {
                            if let Ok(name) = device.name() {
                                result.push(format!("Platform {}, Device {}: {}", p_idx, d_idx, name));
                            }
                        }
                    }
                }
            }
            result
        }
    }
    
    impl GpuAccelerator for OpenCLAccelerator {
        fn device_info(&self) -> &GpuDeviceInfo {
            &self.info
        }
        
        fn batch_correlations(
            &self,
            data: &Array2<f64>,
            pairs: &[(usize, usize)],
        ) -> Vec<f64> {
            let n_samples = data.nrows();
            let n_cols = data.ncols();
            let n_pairs = pairs.len();
            
            // Flatten data
            let data_flat: Vec<f64> = data.iter().copied().collect();
            let pairs_flat: Vec<i32> = pairs.iter()
                .flat_map(|&(i, j)| vec![i as i32, j as i32])
                .collect();
            
            // Create buffers
            let d_data = unsafe {
                Buffer::<cl_double>::create(&self.context, CL_MEM_READ_ONLY, data_flat.len(), std::ptr::null_mut()).unwrap()
            };
            let d_pairs = unsafe {
                Buffer::<i32>::create(&self.context, CL_MEM_READ_ONLY, pairs_flat.len(), std::ptr::null_mut()).unwrap()
            };
            let d_results = unsafe {
                Buffer::<cl_double>::create(&self.context, CL_MEM_WRITE_ONLY, n_pairs, std::ptr::null_mut()).unwrap()
            };
            
            // Write data to GPU
            unsafe {
                self.queue.enqueue_write_buffer(&d_data, true, 0, &data_flat, &[]).unwrap();
                self.queue.enqueue_write_buffer(&d_pairs, true, 0, &pairs_flat, &[]).unwrap();
            }
            
            // Create and execute kernel
            let kernel = Kernel::create(&self.program, "batch_correlation").unwrap();
            let global_work_size = ((n_pairs + 255) / 256) * 256;
            
            unsafe {
                ExecuteKernel::new(&kernel)
                    .set_arg(&d_data)
                    .set_arg(&d_pairs)
                    .set_arg(&d_results)
                    .set_arg(&(n_samples as i32))
                    .set_arg(&(n_pairs as i32))
                    .set_arg(&(n_cols as i32))
                    .set_global_work_size(global_work_size)
                    .set_local_work_size(256)
                    .enqueue_nd_range(&self.queue)
                    .unwrap();
            }
            
            // Read results
            let mut results = vec![0.0f64; n_pairs];
            unsafe {
                self.queue.enqueue_read_buffer(&d_results, true, 0, &mut results, &[]).unwrap();
            }
            
            results
        }
        
        fn batch_partial_correlations(
            &self,
            data: &Array2<f64>,
            x_indices: &[usize],
            y_indices: &[usize],
            z_indices: &[Vec<usize>],
        ) -> Vec<f64> {
            // Fallback to CPU for now
            let cpu = CpuAccelerator::new();
            cpu.batch_partial_correlations(data, x_indices, y_indices, z_indices)
        }
        
        fn batch_matrix_inverse(
            &self,
            matrices: &[Array2<f64>],
        ) -> Vec<Array2<f64>> {
            let cpu = CpuAccelerator::new();
            cpu.batch_matrix_inverse(matrices)
        }
        
        fn compute_covariance(&self, data: &Array2<f64>) -> Array2<f64> {
            let cpu = CpuAccelerator::new();
            cpu.compute_covariance(data)
        }
    }
}

// =============================================================================
// Auto-detection and factory
// =============================================================================

/// Detect available GPU backends and return the best one
pub fn detect_gpu() -> GpuBackend {
    #[cfg(feature = "cuda")]
    {
        if cudarc::driver::CudaDevice::new(0).is_ok() {
            return GpuBackend::Cuda;
        }
    }
    
    #[cfg(feature = "opencl")]
    {
        if let Ok(platforms) = opencl3::platform::get_platforms() {
            for platform in platforms {
                if platform.get_devices(opencl3::device::CL_DEVICE_TYPE_GPU).is_ok() {
                    return GpuBackend::OpenCL;
                }
            }
        }
    }
    
    GpuBackend::None
}

/// Create the appropriate GPU accelerator based on backend selection
pub fn create_accelerator(backend: GpuBackend) -> Box<dyn GpuAccelerator> {
    match backend {
        GpuBackend::Auto => {
            let detected = detect_gpu();
            create_accelerator(detected)
        }
        
        #[cfg(feature = "cuda")]
        GpuBackend::Cuda => {
            match cuda::CudaAccelerator::new(0) {
                Ok(acc) => Box::new(acc),
                Err(_) => Box::new(CpuAccelerator::new()),
            }
        }
        
        #[cfg(not(feature = "cuda"))]
        GpuBackend::Cuda => Box::new(CpuAccelerator::new()),
        
        #[cfg(feature = "opencl")]
        GpuBackend::OpenCL => {
            match opencl::OpenCLAccelerator::new(0, 0) {
                Ok(acc) => Box::new(acc),
                Err(_) => Box::new(CpuAccelerator::new()),
            }
        }
        
        #[cfg(not(feature = "opencl"))]
        GpuBackend::OpenCL => Box::new(CpuAccelerator::new()),
        
        GpuBackend::Vulkan | GpuBackend::None => Box::new(CpuAccelerator::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    
    #[test]
    fn test_cpu_accelerator() {
        let cpu = CpuAccelerator::new();
        
        let data = array![
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [3.0, 6.0, 9.0],
            [4.0, 8.0, 12.0],
        ];
        
        let results = cpu.batch_correlations(&data, &[(0, 1), (0, 2), (1, 2)]);
        
        // All columns are perfectly correlated
        for &r in &results {
            assert!((r - 1.0).abs() < 0.01);
        }
    }
    
    #[test]
    fn test_gpu_detection() {
        let backend = detect_gpu();
        println!("Detected GPU backend: {:?}", backend);
        
        let accelerator = create_accelerator(GpuBackend::Auto);
        println!("Using: {}", accelerator.device_info().name);
    }
}

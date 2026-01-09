//! Conditional Independence Tests - Vectorized implementations
//! 
//! This module implements partial correlation tests (ParCorr) and other
//! conditional independence tests using optimized linear algebra.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use ndarray_linalg::{Solve, Inverse};
use statrs::distribution::{ContinuousCDF, StudentsT};
use rayon::prelude::*;
use std::sync::Arc;
use parking_lot::RwLock;

use crate::types::{Node, TimeSeriesData};

/// Result of a conditional independence test
#[derive(Debug, Clone, Copy)]
pub struct CITestResult {
    pub val: f64,      // Test statistic value (partial correlation)
    pub pval: f64,     // P-value
    pub dependent: bool, // Whether variables are dependent
}

/// Trait for conditional independence tests
pub trait CondIndTest: Send + Sync {
    /// Run a conditional independence test
    fn run_test(
        &self,
        x: &[Node],
        y: &[Node],
        z: &[Node],
        data: &TimeSeriesData,
        tau_max: usize,
        alpha: f64,
    ) -> CITestResult;
    
    /// Run multiple tests in parallel (batch processing)
    fn run_tests_batch(
        &self,
        tests: &[(Vec<Node>, Vec<Node>, Vec<Node>)],
        data: &TimeSeriesData,
        tau_max: usize,
        alpha: f64,
    ) -> Vec<CITestResult>;
}

/// Partial Correlation test implementation
/// Optimized for vectorized operations
#[derive(Debug, Clone)]
pub struct ParCorr {
    /// Significance type: "analytic" or "fixed_thres"
    pub significance: String,
    /// Fixed threshold (only used if significance == "fixed_thres")
    pub fixed_thres: f64,
    /// Cache for precomputed data
    cache: Arc<RwLock<ParCorrCache>>,
}

#[derive(Debug, Default)]
struct ParCorrCache {
    /// Standardized data cache
    standardized_data: Option<Array2<f64>>,
    /// Covariance matrix cache
    covariance_matrix: Option<Array2<f64>>,
    /// Data hash for cache invalidation
    data_hash: u64,
}

impl ParCorr {
    pub fn new(significance: &str) -> Self {
        Self {
            significance: significance.to_string(),
            fixed_thres: 0.1,
            cache: Arc::new(RwLock::new(ParCorrCache::default())),
        }
    }
    
    pub fn with_fixed_threshold(threshold: f64) -> Self {
        Self {
            significance: "fixed_thres".to_string(),
            fixed_thres: threshold,
            cache: Arc::new(RwLock::new(ParCorrCache::default())),
        }
    }
    
    /// Standardize data (z-score)
    fn standardize(data: ArrayView2<f64>) -> Array2<f64> {
        let mean = data.mean_axis(Axis(0)).unwrap();
        let std = data.std_axis(Axis(0), 0.0);
        
        let mut standardized = data.to_owned();
        for (mut col, (&m, &s)) in standardized.axis_iter_mut(Axis(1))
            .zip(mean.iter().zip(std.iter())) 
        {
            if s > 1e-10 {
                col.mapv_inplace(|x| (x - m) / s);
            } else {
                col.mapv_inplace(|_| 0.0);
            }
        }
        standardized
    }
    
    /// Build the design matrix for regression
    fn build_design_matrix(
        &self,
        nodes: &[Node],
        data: &TimeSeriesData,
        tau_max: usize,
    ) -> Array2<f64> {
        let t_eff = data.effective_sample_size(tau_max);
        let n_cols = nodes.len();
        
        let mut matrix = Array2::zeros((t_eff, n_cols));
        
        for (col_idx, node) in nodes.iter().enumerate() {
            let lagged = data.get_lagged(node.var, node.lag, tau_max);
            matrix.column_mut(col_idx).assign(&lagged);
        }
        
        matrix
    }
    
    /// Compute partial correlation using residuals method
    /// This is the most numerically stable approach
    fn partial_correlation_residuals(
        &self,
        x_data: ArrayView1<f64>,
        y_data: ArrayView1<f64>,
        z_data: ArrayView2<f64>,
    ) -> f64 {
        let n = x_data.len();
        
        if z_data.ncols() == 0 {
            // Simple correlation
            return self.correlation(x_data, y_data);
        }
        
        // Compute residuals: X - Z * (Z'Z)^-1 * Z'X
        let z_t = z_data.t();
        let z_tz = z_t.dot(&z_data);
        
        // Add small regularization for numerical stability
        let mut z_tz_reg = z_tz;
        for i in 0..z_tz_reg.nrows() {
            z_tz_reg[[i, i]] += 1e-10;
        }
        
        // Solve system instead of explicit inverse for stability
        let z_tx = z_t.dot(&x_data);
        let z_ty = z_t.dot(&y_data);
        
        let beta_x = match z_tz_reg.solve(&z_tx) {
            Ok(b) => b,
            Err(_) => return 0.0,  // Singular matrix
        };
        
        let beta_y = match z_tz_reg.solve(&z_ty) {
            Ok(b) => b,
            Err(_) => return 0.0,
        };
        
        let residuals_x = &x_data - &z_data.dot(&beta_x);
        let residuals_y = &y_data - &z_data.dot(&beta_y);
        
        self.correlation(residuals_x.view(), residuals_y.view())
    }
    
    /// Compute partial correlation using precision matrix (faster for many tests)
    fn partial_correlation_precision(
        &self,
        x_idx: usize,
        y_idx: usize,
        precision: &Array2<f64>,
    ) -> f64 {
        let p_xy = precision[[x_idx, y_idx]];
        let p_xx = precision[[x_idx, x_idx]];
        let p_yy = precision[[y_idx, y_idx]];
        
        if p_xx.abs() < 1e-10 || p_yy.abs() < 1e-10 {
            return 0.0;
        }
        
        -p_xy / (p_xx * p_yy).sqrt()
    }
    
    /// Simple Pearson correlation
    #[inline]
    fn correlation(&self, x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
        let n = x.len() as f64;
        
        let mean_x = x.mean().unwrap_or(0.0);
        let mean_y = y.mean().unwrap_or(0.0);
        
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
    
    /// Compute p-value from partial correlation
    fn compute_pvalue(&self, parcorr: f64, n: usize, df: usize) -> f64 {
        if self.significance == "fixed_thres" {
            // For fixed threshold, p-value is just whether |parcorr| > threshold
            if parcorr.abs() > self.fixed_thres {
                0.0  // "Significant"
            } else {
                1.0  // "Not significant"
            }
        } else {
            // Analytic p-value using t-distribution
            let effective_df = n.saturating_sub(df).saturating_sub(2);
            if effective_df == 0 {
                return 1.0;
            }
            
            // Fisher's z-transformation for numerical stability
            let z = 0.5 * ((1.0 + parcorr) / (1.0 - parcorr)).ln();
            let se = 1.0 / ((effective_df as f64).sqrt());
            let t_stat = z / se;
            
            // Two-tailed p-value
            match StudentsT::new(0.0, 1.0, effective_df as f64) {
                Ok(dist) => 2.0 * (1.0 - dist.cdf(t_stat.abs())),
                Err(_) => 1.0,
            }
        }
    }
}

impl CondIndTest for ParCorr {
    fn run_test(
        &self,
        x: &[Node],
        y: &[Node],
        z: &[Node],
        data: &TimeSeriesData,
        tau_max: usize,
        alpha: f64,
    ) -> CITestResult {
        // Build combined node list for design matrix
        let mut all_nodes: Vec<Node> = Vec::with_capacity(x.len() + y.len() + z.len());
        all_nodes.extend_from_slice(x);
        all_nodes.extend_from_slice(y);
        all_nodes.extend_from_slice(z);
        
        let t_eff = data.effective_sample_size(tau_max);
        
        // Build design matrix
        let design = self.build_design_matrix(&all_nodes, data, tau_max);
        
        // Get X, Y, Z portions
        let x_data = design.column(0);
        let y_data = design.column(x.len());
        
        let z_data = if z.is_empty() {
            Array2::zeros((t_eff, 0))
        } else {
            design.slice(s![.., (x.len() + y.len())..]).to_owned()
        };
        
        // Compute partial correlation
        let parcorr = self.partial_correlation_residuals(
            x_data,
            y_data,
            z_data.view(),
        );
        
        // Compute p-value
        let pval = self.compute_pvalue(parcorr, t_eff, z.len());
        
        // Determine dependence
        let dependent = if self.significance == "fixed_thres" {
            parcorr.abs() > self.fixed_thres
        } else {
            pval < alpha
        };
        
        CITestResult {
            val: parcorr,
            pval,
            dependent,
        }
    }
    
    fn run_tests_batch(
        &self,
        tests: &[(Vec<Node>, Vec<Node>, Vec<Node>)],
        data: &TimeSeriesData,
        tau_max: usize,
        alpha: f64,
    ) -> Vec<CITestResult> {
        // Parallel batch processing
        tests.par_iter()
            .map(|(x, y, z)| self.run_test(x, y, z, data, tau_max, alpha))
            .collect()
    }
}

/// Batch CI testing with precomputed covariance matrix
/// This is much faster when running many tests on the same data
#[derive(Debug)]
pub struct BatchParCorr {
    /// Precomputed covariance matrix for all lagged variables
    cov_matrix: Array2<f64>,
    /// Mapping from (var, lag) to matrix index
    index_map: std::collections::HashMap<(usize, i32), usize>,
    /// Number of effective samples
    n_samples: usize,
    /// Significance type
    significance: String,
    /// Fixed threshold
    fixed_thres: f64,
}

impl BatchParCorr {
    /// Precompute covariance matrix for all variables and lags
    pub fn new(data: &TimeSeriesData, tau_max: usize, significance: &str) -> Self {
        let n_vars = data.n;
        let t_eff = data.effective_sample_size(tau_max);
        
        // Total number of lagged variables
        let n_lagged = n_vars * (tau_max + 1);
        
        // Build mapping
        let mut index_map = std::collections::HashMap::new();
        let mut idx = 0;
        for var in 0..n_vars {
            for lag in 0..=(tau_max as i32) {
                index_map.insert((var, -lag), idx);
                idx += 1;
            }
        }
        
        // Build data matrix with all lagged variables
        let mut all_data = Array2::zeros((t_eff, n_lagged));
        for var in 0..n_vars {
            for lag in 0..=(tau_max as i32) {
                let col_idx = index_map[&(var, -lag)];
                let lagged = data.get_lagged(var, -lag, tau_max);
                all_data.column_mut(col_idx).assign(&lagged);
            }
        }
        
        // Standardize
        let standardized = ParCorr::standardize(all_data.view());
        
        // Compute covariance matrix: X'X / (n-1)
        let cov_matrix = standardized.t().dot(&standardized) / (t_eff as f64 - 1.0);
        
        Self {
            cov_matrix,
            index_map,
            n_samples: t_eff,
            significance: significance.to_string(),
            fixed_thres: 0.1,
        }
    }
    
    /// Run test using precomputed covariance
    pub fn run_test(&self, x: Node, y: Node, z: &[Node], alpha: f64) -> CITestResult {
        let x_idx = match self.index_map.get(&(x.var, x.lag)) {
            Some(&idx) => idx,
            None => return CITestResult { val: 0.0, pval: 1.0, dependent: false },
        };
        
        let y_idx = match self.index_map.get(&(y.var, y.lag)) {
            Some(&idx) => idx,
            None => return CITestResult { val: 0.0, pval: 1.0, dependent: false },
        };
        
        let z_indices: Vec<usize> = z.iter()
            .filter_map(|node| self.index_map.get(&(node.var, node.lag)).copied())
            .collect();
        
        // Extract relevant submatrix
        let all_indices: Vec<usize> = std::iter::once(x_idx)
            .chain(std::iter::once(y_idx))
            .chain(z_indices.iter().copied())
            .collect();
        
        let n_dim = all_indices.len();
        let mut sub_cov = Array2::zeros((n_dim, n_dim));
        
        for (i, &idx_i) in all_indices.iter().enumerate() {
            for (j, &idx_j) in all_indices.iter().enumerate() {
                sub_cov[[i, j]] = self.cov_matrix[[idx_i, idx_j]];
            }
        }
        
        // Compute precision matrix (inverse of covariance)
        let precision = match sub_cov.inv() {
            Ok(p) => p,
            Err(_) => {
                // Matrix is singular, add regularization
                let mut reg_cov = sub_cov.clone();
                for i in 0..n_dim {
                    reg_cov[[i, i]] += 1e-6;
                }
                match reg_cov.inv() {
                    Ok(p) => p,
                    Err(_) => return CITestResult { val: 0.0, pval: 1.0, dependent: false },
                }
            }
        };
        
        // Partial correlation from precision matrix
        let p_xy = precision[[0, 1]];
        let p_xx = precision[[0, 0]];
        let p_yy = precision[[1, 1]];
        
        let parcorr = if p_xx.abs() < 1e-10 || p_yy.abs() < 1e-10 {
            0.0
        } else {
            -p_xy / (p_xx * p_yy).sqrt()
        };
        
        // P-value
        let pval = self.compute_pvalue(parcorr, z.len());
        
        let dependent = if self.significance == "fixed_thres" {
            parcorr.abs() > self.fixed_thres
        } else {
            pval < alpha
        };
        
        CITestResult {
            val: parcorr,
            pval,
            dependent,
        }
    }
    
    fn compute_pvalue(&self, parcorr: f64, df: usize) -> f64 {
        if self.significance == "fixed_thres" {
            if parcorr.abs() > self.fixed_thres {
                0.0
            } else {
                1.0
            }
        } else {
            let effective_df = self.n_samples.saturating_sub(df).saturating_sub(2);
            if effective_df == 0 {
                return 1.0;
            }
            
            let z = 0.5 * ((1.0 + parcorr.clamp(-0.999, 0.999)) / 
                          (1.0 - parcorr.clamp(-0.999, 0.999))).ln();
            let se = 1.0 / ((effective_df as f64).sqrt());
            let t_stat = z / se;
            
            match StudentsT::new(0.0, 1.0, effective_df as f64) {
                Ok(dist) => 2.0 * (1.0 - dist.cdf(t_stat.abs())),
                Err(_) => 1.0,
            }
        }
    }
    
    /// Run multiple tests in parallel using precomputed covariance
    pub fn run_tests_batch(&self, tests: &[(Node, Node, Vec<Node>)], alpha: f64) -> Vec<CITestResult> {
        tests.par_iter()
            .map(|(x, y, z)| self.run_test(*x, *y, z, alpha))
            .collect()
    }
}

/// SIMD-optimized correlation computation
#[cfg(target_arch = "x86_64")]
pub mod simd {
    use std::arch::x86_64::*;
    
    /// Compute correlation using AVX2 instructions
    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn correlation_avx2(x: &[f64], y: &[f64]) -> f64 {
        assert_eq!(x.len(), y.len());
        let n = x.len();
        
        // Compute means
        let mean_x = x.iter().sum::<f64>() / n as f64;
        let mean_y = y.iter().sum::<f64>() / n as f64;
        
        let mean_x_vec = _mm256_set1_pd(mean_x);
        let mean_y_vec = _mm256_set1_pd(mean_y);
        
        let mut sum_xy = _mm256_setzero_pd();
        let mut sum_x2 = _mm256_setzero_pd();
        let mut sum_y2 = _mm256_setzero_pd();
        
        let chunks = n / 4;
        
        for i in 0..chunks {
            let idx = i * 4;
            let x_vec = _mm256_loadu_pd(x.as_ptr().add(idx));
            let y_vec = _mm256_loadu_pd(y.as_ptr().add(idx));
            
            let dx = _mm256_sub_pd(x_vec, mean_x_vec);
            let dy = _mm256_sub_pd(y_vec, mean_y_vec);
            
            sum_xy = _mm256_fmadd_pd(dx, dy, sum_xy);
            sum_x2 = _mm256_fmadd_pd(dx, dx, sum_x2);
            sum_y2 = _mm256_fmadd_pd(dy, dy, sum_y2);
        }
        
        // Horizontal sum
        let mut xy_arr = [0.0f64; 4];
        let mut x2_arr = [0.0f64; 4];
        let mut y2_arr = [0.0f64; 4];
        
        _mm256_storeu_pd(xy_arr.as_mut_ptr(), sum_xy);
        _mm256_storeu_pd(x2_arr.as_mut_ptr(), sum_x2);
        _mm256_storeu_pd(y2_arr.as_mut_ptr(), sum_y2);
        
        let mut total_xy = xy_arr.iter().sum::<f64>();
        let mut total_x2 = x2_arr.iter().sum::<f64>();
        let mut total_y2 = y2_arr.iter().sum::<f64>();
        
        // Handle remainder
        for i in (chunks * 4)..n {
            let dx = x[i] - mean_x;
            let dy = y[i] - mean_y;
            total_xy += dx * dy;
            total_x2 += dx * dx;
            total_y2 += dy * dy;
        }
        
        if total_x2.abs() < 1e-10 || total_y2.abs() < 1e-10 {
            return 0.0;
        }
        
        total_xy / (total_x2 * total_y2).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    
    #[test]
    fn test_parcorr_simple() {
        // Create simple test data
        let data = array![
            [1.0, 2.0],
            [2.0, 4.0],
            [3.0, 6.0],
            [4.0, 8.0],
            [5.0, 10.0],
        ];
        
        let ts_data = TimeSeriesData::new(data);
        let parcorr = ParCorr::new("analytic");
        
        let x = vec![Node::new(0, 0)];
        let y = vec![Node::new(1, 0)];
        let z = vec![];
        
        let result = parcorr.run_test(&x, &y, &z, &ts_data, 0, 0.05);
        
        // Perfect correlation should give val close to 1
        assert!((result.val - 1.0).abs() < 0.01);
        assert!(result.dependent);
    }
    
    #[test]
    fn test_batch_parcorr() {
        let mut rng = rand::thread_rng();
        use rand::Rng;
        
        // Generate random data
        let t = 100;
        let n = 5;
        let mut data = Array2::zeros((t, n));
        for i in 0..t {
            for j in 0..n {
                data[[i, j]] = rng.gen::<f64>();
            }
        }
        
        let ts_data = TimeSeriesData::new(data);
        let batch = BatchParCorr::new(&ts_data, 2, "analytic");
        
        let result = batch.run_test(
            Node::new(0, 0),
            Node::new(1, -1),
            &[Node::new(2, 0)],
            0.05,
        );
        
        // Just check it doesn't crash and returns valid results
        assert!(result.val >= -1.0 && result.val <= 1.0);
        assert!(result.pval >= 0.0 && result.pval <= 1.0);
    }
}

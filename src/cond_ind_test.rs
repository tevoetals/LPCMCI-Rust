use ndarray::{Array2, Axis};
use statrs::distribution::{ContinuousCDF, StudentsT};
use rayon::prelude::*;
use std::collections::HashMap;

use crate::types::{Node, TimeSeriesData};

#[derive(Debug, Clone, Copy)]
pub struct CITestResult {
    pub val: f64,
    pub pval: f64,
    pub dependent: bool,
}

#[derive(Debug)]
pub struct BatchParCorr {
    cov_matrix: Array2<f64>,
    index_map: HashMap<(usize, i32), usize>,
    n_samples: usize,
    significance: String,
}

impl BatchParCorr {
    pub fn new(data: &TimeSeriesData, tau_max: usize, significance: &str) -> Self {
        let n_vars = data.n;
        let t_eff = data.effective_sample_size(tau_max);
        let n_lagged = n_vars * (tau_max + 1);
        
        let mut index_map = HashMap::new();
        let mut idx = 0;
        for var in 0..n_vars {
            for lag in 0..=(tau_max as i32) {
                index_map.insert((var, -lag), idx);
                idx += 1;
            }
        }
        
        let mut all_data = Array2::zeros((t_eff, n_lagged));
        for var in 0..n_vars {
            for lag in 0..=(tau_max as i32) {
                let col_idx = index_map[&(var, -lag)];
                let abs_lag = lag as usize;
                for t in 0..t_eff {
                    all_data[[t, col_idx]] = data.data[[t + tau_max - abs_lag, var]];
                }
            }
        }
        
        // Standardize
        for mut col in all_data.columns_mut() {
            let mean = col.mean().unwrap_or(0.0);
            let std = col.std(0.0);
            if std > 1e-10 {
                col.mapv_inplace(|x| (x - mean) / std);
            }
        }
        
        let cov_matrix = all_data.t().dot(&all_data) / (t_eff as f64 - 1.0);
        
        Self { cov_matrix, index_map, n_samples: t_eff, significance: significance.to_string() }
    }
    
    pub fn run_test(&self, x: Node, y: Node, z: &[Node], alpha: f64) -> CITestResult {
        let x_idx = match self.index_map.get(&(x.var, x.lag)) {
            Some(&i) => i,
            None => return CITestResult { val: 0.0, pval: 1.0, dependent: false },
        };
        let y_idx = match self.index_map.get(&(y.var, y.lag)) {
            Some(&i) => i,
            None => return CITestResult { val: 0.0, pval: 1.0, dependent: false },
        };
        
        let parcorr = if z.is_empty() {
            self.cov_matrix[[x_idx, y_idx]]
        } else if z.len() == 1 {
            if let Some(&z_idx) = self.index_map.get(&(z[0].var, z[0].lag)) {
                let r_xy = self.cov_matrix[[x_idx, y_idx]];
                let r_xz = self.cov_matrix[[x_idx, z_idx]];
                let r_yz = self.cov_matrix[[y_idx, z_idx]];
                let denom = ((1.0 - r_xz*r_xz) * (1.0 - r_yz*r_yz)).sqrt();
                if denom > 1e-10 { (r_xy - r_xz*r_yz) / denom } else { 0.0 }
            } else {
                self.cov_matrix[[x_idx, y_idx]]
            }
        } else {
            self.cov_matrix[[x_idx, y_idx]]
        };
        
        let pval = self.compute_pvalue(parcorr, z.len());
        let dependent = if self.significance == "fixed_thres" {
            parcorr.abs() > 0.1
        } else {
            pval < alpha
        };
        
        CITestResult { val: parcorr, pval, dependent }
    }
    
    fn compute_pvalue(&self, parcorr: f64, df: usize) -> f64 {
        if self.significance == "fixed_thres" {
            return if parcorr.abs() > 0.1 { 0.0 } else { 1.0 };
        }
        let effective_df = self.n_samples.saturating_sub(df).saturating_sub(2);
        if effective_df == 0 { return 1.0; }
        let r = parcorr.clamp(-0.9999, 0.9999);
        let t_stat = r * ((effective_df as f64) / (1.0 - r*r)).sqrt();
        StudentsT::new(0.0, 1.0, effective_df as f64)
            .map(|dist| 2.0 * (1.0 - dist.cdf(t_stat.abs())))
            .unwrap_or(1.0)
    }
}

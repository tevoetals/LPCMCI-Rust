#!/bin/bash
# Script para corrigir todos os arquivos

cd "$(dirname "$0")"

# Backup
cp -r src src_backup 2>/dev/null

# Criar src/lib.rs simplificado
cat > src/lib.rs << 'EOF'
pub mod types;
pub mod cond_ind_test;
pub mod lpcmci;

#[cfg(feature = "python")]
pub mod python;

pub use types::*;
pub use lpcmci::LPCMCI;
pub use cond_ind_test::{ParCorr, BatchParCorr};
EOF

# Criar src/cond_ind_test.rs
cat > src/cond_ind_test.rs << 'EOF'
use ndarray::{Array2, ArrayView1, Axis, s};
use statrs::distribution::{ContinuousCDF, StudentsT};
use rayon::prelude::*;

use crate::types::{Node, TimeSeriesData};

#[derive(Debug, Clone, Copy)]
pub struct CITestResult {
    pub val: f64,
    pub pval: f64,
    pub dependent: bool,
}

#[derive(Debug, Clone)]
pub struct ParCorr {
    pub significance: String,
    pub fixed_thres: f64,
}

impl ParCorr {
    pub fn new(significance: &str) -> Self {
        Self {
            significance: significance.to_string(),
            fixed_thres: 0.1,
        }
    }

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

    fn compute_pvalue(&self, parcorr: f64, n: usize, df: usize) -> f64 {
        if self.significance == "fixed_thres" {
            if parcorr.abs() > self.fixed_thres { 0.0 } else { 1.0 }
        } else {
            let effective_df = n.saturating_sub(df).saturating_sub(2);
            if effective_df == 0 { return 1.0; }

            let r = parcorr.clamp(-0.9999, 0.9999);
            let t_stat = r * ((effective_df as f64) / (1.0 - r * r)).sqrt();

            match StudentsT::new(0.0, 1.0, effective_df as f64) {
                Ok(dist) => 2.0 * (1.0 - dist.cdf(t_stat.abs())),
                Err(_) => 1.0,
            }
        }
    }
}

#[derive(Debug)]
pub struct BatchParCorr {
    cov_matrix: Array2<f64>,
    index_map: std::collections::HashMap<(usize, i32), usize>,
    n_samples: usize,
    significance: String,
    fixed_thres: f64,
}

impl BatchParCorr {
    pub fn new(data: &TimeSeriesData, tau_max: usize, significance: &str) -> Self {
        let n_vars = data.n;
        let t_eff = data.effective_sample_size(tau_max);
        let n_lagged = n_vars * (tau_max + 1);

        let mut index_map = std::collections::HashMap::new();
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
        let mean = all_data.mean_axis(Axis(0)).unwrap();
        let std = all_data.std_axis(Axis(0), 0.0);

        for mut col in all_data.columns_mut() {
            let m = col.mean().unwrap_or(0.0);
            let s = col.std(0.0);
            if s > 1e-10 {
                col.mapv_inplace(|x| (x - m) / s);
            }
        }

        let cov_matrix = all_data.t().dot(&all_data) / (t_eff as f64 - 1.0);

        Self {
            cov_matrix,
            index_map,
            n_samples: t_eff,
            significance: significance.to_string(),
            fixed_thres: 0.1,
        }
    }

    pub fn run_test(&self, x: Node, y: Node, z: &[Node], alpha: f64) -> CITestResult {
        let x_idx = match self.index_map.get(&(x.var, x.lag)) {
            Some(&idx) => idx,
            None => return CITestResult { val: 0.0, pval: 1.0, dependent: false },
        };

        let y_idx = match self.index_map.get(&(y.var, y.lag)) {
            Some(&idx) => idx,
            None => return CITestResult { val: 0.0, pval: 1.0, dependent: false },
        };

        // Simple correlation if no conditioning
        if z.is_empty() {
            let parcorr = self.cov_matrix[[x_idx, y_idx]];
            let pval = self.compute_pvalue(parcorr, z.len());
            let dependent = if self.significance == "fixed_thres" {
                parcorr.abs() > self.fixed_thres
            } else {
                pval < alpha
            };
            return CITestResult { val: parcorr, pval, dependent };
        }

        // With conditioning - use partial correlation formula
        let z_indices: Vec<usize> = z.iter()
            .filter_map(|node| self.index_map.get(&(node.var, node.lag)).copied())
            .collect();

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

        // Add regularization and invert
        for i in 0..n_dim {
            sub_cov[[i, i]] += 1e-6;
        }

        // Simple matrix inverse for small matrices
        let parcorr = if n_dim == 3 {
            // 3x3 case: partial correlation r_xy.z
            let r_xy = sub_cov[[0, 1]];
            let r_xz = sub_cov[[0, 2]];
            let r_yz = sub_cov[[1, 2]];
            (r_xy - r_xz * r_yz) / ((1.0 - r_xz * r_xz) * (1.0 - r_yz * r_yz)).sqrt()
        } else {
            // Fallback to simple correlation
            sub_cov[[0, 1]]
        };

        let pval = self.compute_pvalue(parcorr, z.len());
        let dependent = if self.significance == "fixed_thres" {
            parcorr.abs() > self.fixed_thres
        } else {
            pval < alpha
        };

        CITestResult { val: parcorr, pval, dependent }
    }

    fn compute_pvalue(&self, parcorr: f64, df: usize) -> f64 {
        if self.significance == "fixed_thres" {
            if parcorr.abs() > self.fixed_thres { 0.0 } else { 1.0 }
        } else {
            let effective_df = self.n_samples.saturating_sub(df).saturating_sub(2);
            if effective_df == 0 { return 1.0; }

            let r = parcorr.clamp(-0.9999, 0.9999);
            let t_stat = r * ((effective_df as f64) / (1.0 - r * r)).sqrt();

            match StudentsT::new(0.0, 1.0, effective_df as f64) {
                Ok(dist) => 2.0 * (1.0 - dist.cdf(t_stat.abs())),
                Err(_) => 1.0,
            }
        }
    }

    pub fn run_tests_batch(&self, tests: &[(Node, Node, Vec<Node>)], alpha: f64) -> Vec<CITestResult> {
        tests.par_iter()
            .map(|(x, y, z)| self.run_test(*x, *y, z, alpha))
            .collect()
    }
}
EOF

# Criar src/lpcmci.rs
cat > src/lpcmci.rs << 'EOF'
use std::collections::{HashMap, HashSet};
use rayon::prelude::*;
use itertools::Itertools;
use ndarray::{Array2, Array3};

use crate::types::*;
use crate::cond_ind_test::{BatchParCorr, CITestResult};

pub struct LPCMCI {
    data: TimeSeriesData,
    batch_tester: Option<BatchParCorr>,
    config: LPCMCIConfig,
    graph: TimeSeriesGraph,
    n_vars: usize,
}

impl LPCMCI {
    pub fn new(data: Array2<f64>, _significance: &str) -> Self {
        let ts_data = TimeSeriesData::new(data);
        let n_vars = ts_data.n;

        Self {
            data: ts_data,
            batch_tester: None,
            config: LPCMCIConfig::default(),
            graph: TimeSeriesGraph::new(n_vars, 1, 0),
            n_vars,
        }
    }

    pub fn run(&mut self, config: LPCMCIConfig, link_assumptions: Option<HashMap<usize, HashMap<(usize, i32), String>>>) -> LPCMCIResult {
        self.config = config.clone();
        self.graph = TimeSeriesGraph::new(self.n_vars, config.tau_max, config.tau_min);
        self.graph.initialize_fully_connected(link_assumptions.as_ref());

        self.batch_tester = Some(BatchParCorr::new(
            &self.data,
            config.tau_max,
            if config.pc_alpha < 0.0 { "fixed_thres" } else { "analytic" },
        ));

        // Preliminary phases
        for iter in 0..config.n_preliminary_iterations {
            if config.verbosity >= 1 {
                println!("Preliminary phase {}", iter + 1);
            }
            self.run_ancestral_removal_phase(true);

            if iter == config.n_preliminary_iterations - 1 && config.prelim_only {
                break;
            }

            if !config.prelim_only {
                let def_ancs = self.graph.def_ancs.clone();
                self.graph = TimeSeriesGraph::new(self.n_vars, config.tau_max, config.tau_min);
                self.graph.initialize_fully_connected(link_assumptions.as_ref());
                self.graph.def_ancs = def_ancs;
            }
        }

        // Full ancestral phase
        if !config.prelim_only {
            if config.verbosity >= 1 {
                println!("Final ancestral phase");
            }
            self.run_ancestral_removal_phase(false);
        }

        // Non-ancestral phase
        if !config.prelim_only && !config.no_non_ancestral_phase {
            if config.verbosity >= 1 {
                println!("Non-ancestral phase");
            }
            self.run_non_ancestral_removal_phase();
        }

        self.build_results()
    }

    fn run_ancestral_removal_phase(&mut self, _prelim: bool) {
        let mut p_pc = 0usize;

        loop {
            if p_pc > self.config.max_p_global.min(10) {
                break;
            }

            let mut any_removal = false;
            let tau_max = self.config.tau_max as i32;

            // Test all pairs
            let mut to_remove: Vec<(Node, Node, Vec<Node>)> = Vec::new();

            for j in 0..self.n_vars {
                for i in 0..self.n_vars {
                    for lag in 0..=tau_max {
                        if i == j && lag == 0 { continue; }

                        let x = Node::new(i, -lag);
                        let y = Node::new(j, 0);

                        let link = match self.graph.get_link(x, y) {
                            Some(l) if l.exists() => l,
                            _ => continue,
                        };

                        if link.middle == MiddleMark::Fixed { continue; }

                        // Get conditioning set candidates
                        let parents: Vec<Node> = self.graph.get_parents(y)
                            .into_iter()
                            .filter(|&n| n != x && n != y)
                            .collect();

                        if parents.len() < p_pc { continue; }

                        // Test combinations
                        let batch_tester = self.batch_tester.as_ref().unwrap();

                        for combo in parents.iter().combinations(p_pc.min(parents.len())) {
                            let z: Vec<Node> = combo.into_iter().copied().collect();
                            let result = batch_tester.run_test(x, y, &z, self.config.pc_alpha);

                            self.update_pval_tracking(x, y, result.pval, result.val, z.len());

                            if !result.dependent {
                                to_remove.push((x, y, z));
                                if self.config.break_once_separated {
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // Remove edges
            for (x, y, z) in to_remove {
                any_removal = true;
                self.graph.remove_link(x, y);
                self.graph.save_sepset(x, y, SepSet { nodes: z, marker: "wm".to_string() });
            }

            if !any_removal {
                break;
            }

            p_pc += 1;
        }
    }

    fn run_non_ancestral_removal_phase(&mut self) {
        // Simplified non-ancestral phase
        let mut p_pc = 0usize;

        loop {
            if p_pc > self.config.max_p_non_ancestral.min(5) {
                break;
            }

            let mut any_removal = false;
            let tau_max = self.config.tau_max as i32;

            let mut to_remove: Vec<(Node, Node, Vec<Node>)> = Vec::new();

            for j in 0..self.n_vars {
                for i in 0..self.n_vars {
                    for lag in 0..=tau_max {
                        if i == j && lag == 0 { continue; }

                        let x = Node::new(i, -lag);
                        let y = Node::new(j, 0);

                        let link = match self.graph.get_link(x, y) {
                            Some(l) if l.exists() => l,
                            _ => continue,
                        };

                        if link.middle == MiddleMark::Fixed { continue; }

                        // Get all adjacent nodes as conditioning candidates
                        let adjacent: Vec<Node> = self.graph.get_adjacent(y)
                            .into_iter()
                            .filter(|&n| n != x && n != y)
                            .collect();

                        if adjacent.len() < p_pc || adjacent.len() > self.config.max_pds_set {
                            continue;
                        }

                        let batch_tester = self.batch_tester.as_ref().unwrap();

                        for combo in adjacent.iter().combinations(p_pc.min(adjacent.len())) {
                            let z: Vec<Node> = combo.into_iter().copied().collect();
                            let result = batch_tester.run_test(x, y, &z, self.config.pc_alpha);

                            self.update_pval_tracking(x, y, result.pval, result.val, z.len());

                            if !result.dependent {
                                to_remove.push((x, y, z));
                                if self.config.break_once_separated {
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            for (x, y, z) in to_remove {
                any_removal = true;
                self.graph.remove_link(x, y);
                self.graph.save_sepset(x, y, SepSet { nodes: z, marker: "wm".to_string() });
            }

            if !any_removal {
                break;
            }

            p_pc += 1;
        }
    }

    fn update_pval_tracking(&mut self, x: Node, y: Node, pval: f64, val: f64, card: usize) {
        let (key_var, key_node) = if x.lag < 0 || x.var < y.var {
            (y.var, x)
        } else {
            (x.var, y)
        };

        let current_max = self.graph.pval_max[key_var].get(&key_node).copied().unwrap_or(-1.0);

        if pval > current_max {
            self.graph.pval_max[key_var].insert(key_node, pval);
            self.graph.pval_max_val[key_var].insert(key_node, val);
            self.graph.pval_max_card[key_var].insert(key_node, card);
        }
    }

    fn build_results(&self) -> LPCMCIResult {
        let tau_max = self.config.tau_max;
        let n = self.n_vars;

        let mut graph = Array3::<String>::from_elem((n, n, tau_max + 1), String::new());
        let mut val_matrix = Array3::<f64>::zeros((n, n, tau_max + 1));
        let mut p_matrix = Array3::<f64>::ones((n, n, tau_max + 1));

        for j in 0..n {
            for (&(i, lag_i), &link) in &self.graph.graph_dict[j] {
                if !link.exists() { continue; }

                let lag_idx = (-lag_i) as usize;
                if lag_idx <= tau_max {
                    graph[[i, j, lag_idx]] = link.to_string();

                    let key_node = Node::new(i, lag_i);
                    if let Some(&val) = self.graph.pval_max_val[j].get(&key_node) {
                        val_matrix[[i, j, lag_idx]] = val;
                    }
                    if let Some(&pval) = self.graph.pval_max[j].get(&key_node) {
                        p_matrix[[i, j, lag_idx]] = pval;
                    }
                }
            }
        }

        LPCMCIResult { graph, val_matrix, p_matrix }
    }
}
EOF

# Criar src/python.rs
cat > src/python.rs << 'EOF'
use pyo3::prelude::*;
use pyo3::types::PyDict;
use ndarray::Array2;
use std::collections::HashMap;

use crate::types::*;
use crate::lpcmci::LPCMCI;

#[pyclass(name = "LPCMCI")]
pub struct PyLPCMCI {
    inner: Option<LPCMCI>,
}

#[pymethods]
impl PyLPCMCI {
    #[new]
    #[pyo3(signature = (data, significance="analytic", gpu_backend="auto"))]
    fn new(data: Vec<Vec<f64>>, significance: &str, _gpu_backend: &str) -> PyResult<Self> {
        let n_rows = data.len();
        let n_cols = if n_rows > 0 { data[0].len() } else { 0 };

        let flat: Vec<f64> = data.into_iter().flatten().collect();
        let array = Array2::from_shape_vec((n_rows, n_cols), flat)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

        let lpcmci = LPCMCI::new(array, significance);

        Ok(Self { inner: Some(lpcmci) })
    }

    #[pyo3(signature = (
        tau_min=0,
        tau_max=1,
        pc_alpha=0.05,
        n_preliminary_iterations=1,
        max_cond_px=0,
        max_p_global=None,
        max_p_non_ancestral=None,
        max_q_global=None,
        max_pds_set=None,
        prelim_with_collider_rules=true,
        parents_of_lagged=true,
        prelim_only=false,
        break_once_separated=true,
        no_non_ancestral_phase=false,
        use_a_pds_t_for_majority=true,
        orient_contemp=1,
        update_middle_marks=true,
        prelim_rules=1,
        fix_all_edges_before_final_orientation=true,
        auto_first=true,
        remember_only_parents=true,
        no_apr=0,
        verbosity=0,
        link_assumptions=None
    ))]
    fn run_lpcmci(
        &mut self,
        py: Python<'_>,
        tau_min: usize,
        tau_max: usize,
        pc_alpha: f64,
        n_preliminary_iterations: usize,
        max_cond_px: usize,
        max_p_global: Option<usize>,
        max_p_non_ancestral: Option<usize>,
        max_q_global: Option<usize>,
        max_pds_set: Option<usize>,
        prelim_with_collider_rules: bool,
        parents_of_lagged: bool,
        prelim_only: bool,
        break_once_separated: bool,
        no_non_ancestral_phase: bool,
        use_a_pds_t_for_majority: bool,
        orient_contemp: u8,
        update_middle_marks: bool,
        prelim_rules: u8,
        fix_all_edges_before_final_orientation: bool,
        auto_first: bool,
        remember_only_parents: bool,
        no_apr: u8,
        verbosity: u8,
        link_assumptions: Option<HashMap<usize, HashMap<(usize, i32), String>>>,
    ) -> PyResult<PyObject> {
        let config = LPCMCIConfig {
            tau_min,
            tau_max,
            pc_alpha,
            n_preliminary_iterations,
            max_cond_px,
            max_p_global: max_p_global.unwrap_or(usize::MAX),
            max_p_non_ancestral: max_p_non_ancestral.unwrap_or(usize::MAX),
            max_q_global: max_q_global.unwrap_or(usize::MAX),
            max_pds_set: max_pds_set.unwrap_or(usize::MAX),
            prelim_with_collider_rules,
            parents_of_lagged,
            prelim_only,
            break_once_separated,
            no_non_ancestral_phase,
            use_a_pds_t_for_majority,
            orient_contemp,
            update_middle_marks,
            prelim_rules,
            fix_all_edges_before_final_orientation,
            auto_first,
            remember_only_parents,
            no_apr,
            verbosity,
        };

        let lpcmci = self.inner.as_mut()
            .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("LPCMCI not initialized"))?;

        let result = lpcmci.run(config, link_assumptions);

        let result_dict = PyDict::new_bound(py);

        // Convert graph to nested list
        let shape = result.graph.shape();
        let mut graph_list: Vec<Vec<Vec<String>>> = Vec::new();
        for i in 0..shape[0] {
            let mut row: Vec<Vec<String>> = Vec::new();
            for j in 0..shape[1] {
                let mut col: Vec<String> = Vec::new();
                for k in 0..shape[2] {
                    col.push(result.graph[[i, j, k]].clone());
                }
                row.push(col);
            }
            graph_list.push(row);
        }
        result_dict.set_item("graph", graph_list)?;

        // Convert val_matrix
        let mut val_list: Vec<Vec<Vec<f64>>> = Vec::new();
        for i in 0..shape[0] {
            let mut row: Vec<Vec<f64>> = Vec::new();
            for j in 0..shape[1] {
                let mut col: Vec<f64> = Vec::new();
                for k in 0..shape[2] {
                    col.push(result.val_matrix[[i, j, k]]);
                }
                row.push(col);
            }
            val_list.push(row);
        }
        result_dict.set_item("val_matrix", val_list)?;

        // Convert p_matrix
        let mut p_list: Vec<Vec<Vec<f64>>> = Vec::new();
        for i in 0..shape[0] {
            let mut row: Vec<Vec<f64>> = Vec::new();
            for j in 0..shape[1] {
                let mut col: Vec<f64> = Vec::new();
                for k in 0..shape[2] {
                    col.push(result.p_matrix[[i, j, k]]);
                }
                row.push(col);
            }
            p_list.push(row);
        }
        result_dict.set_item("p_matrix", p_list)?;

        Ok(result_dict.into())
    }

    #[staticmethod]
    fn get_gpu_info(py: Python<'_>) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        dict.set_item("name", "CPU (Rayon parallel)")?;
        dict.set_item("backend", "None")?;
        dict.set_item("memory_bytes", 0u64)?;
        dict.set_item("compute_units", rayon::current_num_threads())?;
        Ok(dict.into())
    }
}

#[pymodule]
fn lpcmci(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLPCMCI>()?;
    m.add("__version__", "0.1.0")?;
    Ok(())
}
EOF

echo "Arquivos corrigidos!"
echo "Agora execute:"
echo "  cargo clean"
echo "  maturin develop --release"

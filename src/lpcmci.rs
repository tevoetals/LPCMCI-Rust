use itertools::Itertools;
use ndarray::{Array2, Array3};

use crate::types::*;
use crate::cond_ind_test::BatchParCorr;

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
            graph: TimeSeriesGraph::new(n_vars, 1),
            n_vars,
        }
    }
    
    pub fn run(&mut self, config: LPCMCIConfig) -> LPCMCIResult {
        self.config = config.clone();
        self.graph = TimeSeriesGraph::new(self.n_vars, config.tau_max);
        self.graph.initialize_fully_connected();
        
        self.batch_tester = Some(BatchParCorr::new(
            &self.data, config.tau_max,
            if config.pc_alpha < 0.0 { "fixed_thres" } else { "analytic" },
        ));
        
        if config.verbosity >= 1 { println!("Starting LPCMCI..."); }
        
        self.run_removal_phase();
        
        if !config.prelim_only && !config.no_non_ancestral_phase {
            self.run_removal_phase();
        }
        
        self.build_results()
    }
    
    fn run_removal_phase(&mut self) {
        let pc_alpha = self.config.pc_alpha;
        let break_once_separated = self.config.break_once_separated;
        
        for p_pc in 0..=5 {
            let mut any_removal = false;
            let tau_max = self.config.tau_max as i32;
            let mut to_remove: Vec<(Node, Node, Vec<Node>)> = Vec::new();
            let mut pval_updates: Vec<(Node, Node, f64, f64)> = Vec::new();
            
            for j in 0..self.n_vars {
                for i in 0..self.n_vars {
                    for lag in 0..=tau_max {
                        if i == j && lag == 0 { continue; }
                        
                        let x = Node::new(i, -lag);
                        let y = Node::new(j, 0);
                        
                        if self.graph.get_link(x, y).map(|l| !l.exists()).unwrap_or(true) {
                            continue;
                        }
                        
                        let parents: Vec<Node> = self.graph.get_adjacent(y)
                            .into_iter()
                            .filter(|&n| n != x && n != y)
                            .collect();
                        
                        if parents.len() < p_pc { continue; }
                        
                        let tester = self.batch_tester.as_ref().unwrap();
                        
                        for combo in parents.iter().combinations(p_pc.min(parents.len())) {
                            let z: Vec<Node> = combo.into_iter().copied().collect();
                            let result = tester.run_test(x, y, &z, pc_alpha);
                            
                            pval_updates.push((x, y, result.pval, result.val));
                            
                            if !result.dependent {
                                to_remove.push((x, y, z));
                                if break_once_separated { break; }
                            }
                        }
                    }
                }
            }
            
            // Apply pval updates
            for (x, y, pval, val) in pval_updates {
                self.update_pval(x, y, pval, val);
            }
            
            // Remove edges
            for (x, y, z) in to_remove {
                any_removal = true;
                self.graph.remove_link(x, y);
                self.graph.save_sepset(x, y, SepSet { nodes: z });
            }
            
            if !any_removal { break; }
        }
    }
    
    fn update_pval(&mut self, x: Node, y: Node, pval: f64, val: f64) {
        let (kv, kn) = if x.lag < 0 || x.var < y.var { (y.var, x) } else { (x.var, y) };
        let current = self.graph.pval_max[kv].get(&kn).copied().unwrap_or(-1.0);
        if pval > current {
            self.graph.pval_max[kv].insert(kn, pval);
            self.graph.pval_max_val[kv].insert(kn, val);
        }
    }
    
    fn build_results(&self) -> LPCMCIResult {
        let n = self.n_vars;
        let tau = self.config.tau_max;
        
        let mut graph = Array3::<String>::from_elem((n, n, tau + 1), String::new());
        let mut val_matrix = Array3::<f64>::zeros((n, n, tau + 1));
        let mut p_matrix = Array3::<f64>::ones((n, n, tau + 1));
        
        for j in 0..n {
            for (&(i, lag_i), &link) in &self.graph.graph_dict[j] {
                if !link.exists() { continue; }
                let lag_idx = (-lag_i) as usize;
                if lag_idx <= tau {
                    graph[[i, j, lag_idx]] = link.to_string();
                    let kn = Node::new(i, lag_i);
                    if let Some(&v) = self.graph.pval_max_val[j].get(&kn) {
                        val_matrix[[i, j, lag_idx]] = v;
                    }
                    if let Some(&p) = self.graph.pval_max[j].get(&kn) {
                        p_matrix[[i, j, lag_idx]] = p;
                    }
                }
            }
        }
        
        LPCMCIResult { graph, val_matrix, p_matrix }
    }
}

use std::collections::{HashMap, HashSet};
use std::fmt;
use ndarray::{Array2, Array3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Node {
    pub var: usize,
    pub lag: i32,
}

impl Node {
    pub fn new(var: usize, lag: i32) -> Self {
        Self { var, lag }
    }
}

impl fmt::Display for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.var, self.lag)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct Link {
    pub left: EdgeMark,
    pub middle: MiddleMark,
    pub right: EdgeMark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum EdgeMark {
    #[default]
    Tail,
    Head,
    Circle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MiddleMark {
    #[default]
    Fixed,
    Uncertain,
}

impl Link {
    pub fn from_str(s: &str) -> Option<Self> {
        if s.len() != 3 { return None; }
        let chars: Vec<char> = s.chars().collect();
        
        let left = match chars[0] {
            '-' => EdgeMark::Tail,
            '<' => EdgeMark::Head,
            'o' => EdgeMark::Circle,
            _ => return None,
        };
        let middle = match chars[1] {
            '-' => MiddleMark::Fixed,
            '?' => MiddleMark::Uncertain,
            _ => return None,
        };
        let right = match chars[2] {
            '>' => EdgeMark::Head,
            '-' => EdgeMark::Tail,
            'o' => EdgeMark::Circle,
            _ => return None,
        };
        Some(Self { left, middle, right })
    }
    
    pub fn to_string(&self) -> String {
        let l = match self.left { EdgeMark::Tail => '-', EdgeMark::Head => '<', EdgeMark::Circle => 'o' };
        let m = match self.middle { MiddleMark::Fixed => '-', MiddleMark::Uncertain => '?' };
        let r = match self.right { EdgeMark::Head => '>', EdgeMark::Tail => '-', EdgeMark::Circle => 'o' };
        format!("{}{}{}", l, m, r)
    }
    
    pub fn exists(&self) -> bool {
        !(self.left == EdgeMark::Tail && self.right == EdgeMark::Tail && self.middle == MiddleMark::Fixed)
    }
}

#[derive(Debug, Clone)]
pub struct SepSet {
    pub nodes: Vec<Node>,
}

#[derive(Debug, Clone)]
pub struct TimeSeriesGraph {
    pub n_vars: usize,
    pub tau_max: usize,
    pub graph_dict: Vec<HashMap<(usize, i32), Link>>,
    pub def_ancs: Vec<HashSet<Node>>,
    pub sepsets: Vec<HashMap<Node, Vec<SepSet>>>,
    pub pval_max: Vec<HashMap<Node, f64>>,
    pub pval_max_val: Vec<HashMap<Node, f64>>,
}

impl TimeSeriesGraph {
    pub fn new(n_vars: usize, tau_max: usize) -> Self {
        Self {
            n_vars,
            tau_max,
            graph_dict: (0..n_vars).map(|_| HashMap::new()).collect(),
            def_ancs: (0..n_vars).map(|_| HashSet::new()).collect(),
            sepsets: (0..n_vars).map(|_| HashMap::new()).collect(),
            pval_max: (0..n_vars).map(|_| HashMap::new()).collect(),
            pval_max_val: (0..n_vars).map(|_| HashMap::new()).collect(),
        }
    }
    
    pub fn initialize_fully_connected(&mut self) {
        let tau_max = self.tau_max as i32;
        for j in 0..self.n_vars {
            for i in 0..self.n_vars {
                for lag in 0..=tau_max {
                    if i == j && lag == 0 { continue; }
                    let link = Link {
                        left: EdgeMark::Circle,
                        middle: MiddleMark::Uncertain,
                        right: if lag > 0 { EdgeMark::Head } else { EdgeMark::Circle },
                    };
                    self.graph_dict[j].insert((i, -lag), link);
                }
            }
        }
    }
    
    pub fn get_link(&self, from: Node, to: Node) -> Option<Link> {
        self.graph_dict.get(to.var)?.get(&(from.var, from.lag)).copied()
    }
    
    pub fn remove_link(&mut self, from: Node, to: Node) {
        if let Some(dict) = self.graph_dict.get_mut(to.var) {
            dict.remove(&(from.var, from.lag));
        }
    }
    
    pub fn get_parents(&self, node: Node) -> Vec<Node> {
        self.graph_dict.get(node.var)
            .map(|links| {
                links.iter()
                    .filter(|(_, link)| link.left == EdgeMark::Tail && link.exists())
                    .map(|(&(var, lag), _)| Node::new(var, lag))
                    .collect()
            })
            .unwrap_or_default()
    }
    
    pub fn get_adjacent(&self, node: Node) -> Vec<Node> {
        self.graph_dict.get(node.var)
            .map(|links| {
                links.iter()
                    .filter(|(_, link)| link.exists())
                    .map(|(&(var, lag), _)| Node::new(var, lag))
                    .collect()
            })
            .unwrap_or_default()
    }
    
    pub fn save_sepset(&mut self, x: Node, y: Node, sepset: SepSet) {
        let (key_var, key_node) = if x.lag < 0 || x.var < y.var { (y.var, x) } else { (x.var, y) };
        self.sepsets[key_var].entry(key_node).or_default().push(sepset);
    }
}

#[derive(Debug, Clone)]
pub struct LPCMCIConfig {
    pub tau_max: usize,
    pub pc_alpha: f64,
    pub max_cond_px: usize,
    pub prelim_only: bool,
    pub break_once_separated: bool,
    pub no_non_ancestral_phase: bool,
    pub verbosity: u8,
}

impl Default for LPCMCIConfig {
    fn default() -> Self {
        Self {
            tau_max: 1,
            pc_alpha: 0.05,
            max_cond_px: 0,
            prelim_only: false,
            break_once_separated: true,
            no_non_ancestral_phase: false,
            verbosity: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LPCMCIResult {
    pub graph: Array3<String>,
    pub val_matrix: Array3<f64>,
    pub p_matrix: Array3<f64>,
}

#[derive(Debug, Clone)]
pub struct TimeSeriesData {
    pub data: Array2<f64>,
    pub t: usize,
    pub n: usize,
}

impl TimeSeriesData {
    pub fn new(data: Array2<f64>) -> Self {
        let (t, n) = (data.nrows(), data.ncols());
        Self { data, t, n }
    }
    
    pub fn effective_sample_size(&self, tau_max: usize) -> usize {
        self.t.saturating_sub(tau_max)
    }
}

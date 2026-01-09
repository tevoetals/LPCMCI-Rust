//! Core types and data structures for LPCMCI algorithm
//! 
//! This module defines the fundamental types used throughout the implementation,
//! optimized for cache-friendly access and vectorized operations.

use std::fmt;
use hashbrown::{HashMap, HashSet};
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, Axis};
use smallvec::SmallVec;
use serde::{Deserialize, Serialize};

/// A node in the time series graph: (variable_index, lag)
/// Using i32 for lag to support negative values efficiently
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Node {
    pub var: usize,
    pub lag: i32,
}

impl Node {
    #[inline]
    pub fn new(var: usize, lag: i32) -> Self {
        Self { var, lag }
    }
    
    /// Check if this node is "smaller" than another (for ordering)
    /// A node X is smaller than Y if:
    /// - X is before Y (smaller lag), or
    /// - Same lag but X has smaller variable index
    #[inline]
    pub fn is_smaller_than(&self, other: &Node) -> bool {
        self.lag < other.lag || (self.lag == other.lag && self.var < other.var)
    }
    
    /// Shift the lag by delta
    #[inline]
    pub fn shift_lag(&self, delta: i32) -> Self {
        Self {
            var: self.var,
            lag: self.lag + delta,
        }
    }
}

impl fmt::Display for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.var, self.lag)
    }
}

/// Link types in the graph
/// Encoded as a compact representation for fast matching
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Link {
    /// Left edge mark: '-' (tail), '<' (head), 'o' (circle)
    pub left: EdgeMark,
    /// Middle mark: '-' (fixed), '?' (uncertain), 'L', 'R', '!', 'x'
    pub middle: MiddleMark,
    /// Right edge mark: '>' (head), '-' (tail), 'o' (circle)
    pub right: EdgeMark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeMark {
    Tail,    // '-'
    Head,    // '>' or '<'
    Circle,  // 'o'
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MiddleMark {
    Fixed,      // '-'
    Uncertain,  // '?'
    Left,       // 'L'
    Right,      // 'R'
    Both,       // '!'
    Ambiguous,  // 'x'
}

impl Link {
    pub const EMPTY: Link = Link {
        left: EdgeMark::Tail,
        middle: MiddleMark::Fixed,
        right: EdgeMark::Tail,
    };
    
    /// Parse from string representation like "-?>" or "o-o"
    pub fn from_str(s: &str) -> Option<Self> {
        if s.is_empty() || s.len() != 3 {
            return None;
        }
        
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
            'L' => MiddleMark::Left,
            'R' => MiddleMark::Right,
            '!' => MiddleMark::Both,
            'x' => MiddleMark::Ambiguous,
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
    
    /// Convert to string representation
    pub fn to_string(&self) -> String {
        let left = match self.left {
            EdgeMark::Tail => '-',
            EdgeMark::Head => '<',
            EdgeMark::Circle => 'o',
        };
        
        let middle = match self.middle {
            MiddleMark::Fixed => '-',
            MiddleMark::Uncertain => '?',
            MiddleMark::Left => 'L',
            MiddleMark::Right => 'R',
            MiddleMark::Both => '!',
            MiddleMark::Ambiguous => 'x',
        };
        
        let right = match self.right {
            EdgeMark::Head => '>',
            EdgeMark::Tail => '-',
            EdgeMark::Circle => 'o',
        };
        
        format!("{}{}{}", left, middle, right)
    }
    
    /// Check if this link matches a pattern (with wildcards)
    /// '*' matches any edge mark, '+' is edge wildcard star
    pub fn matches_pattern(&self, pattern: &str) -> bool {
        if pattern.len() != 3 {
            return false;
        }
        
        let chars: Vec<char> = pattern.chars().collect();
        
        // Check left
        let left_match = match chars[0] {
            '*' | '+' => true,
            '-' => self.left == EdgeMark::Tail,
            '<' => self.left == EdgeMark::Head,
            'o' => self.left == EdgeMark::Circle,
            _ => false,
        };
        
        // Check middle
        let middle_match = match chars[1] {
            '*' => true,
            '-' => self.middle == MiddleMark::Fixed,
            '?' => self.middle == MiddleMark::Uncertain,
            _ => false,
        };
        
        // Check right
        let right_match = match chars[2] {
            '*' | '+' => true,
            '>' => self.right == EdgeMark::Head,
            '-' => self.right == EdgeMark::Tail,
            'o' => self.right == EdgeMark::Circle,
            _ => false,
        };
        
        left_match && middle_match && right_match
    }
    
    /// Check if link exists (not empty)
    #[inline]
    pub fn exists(&self) -> bool {
        // A link is considered "empty" if it's all tails with fixed middle
        !(self.left == EdgeMark::Tail && self.right == EdgeMark::Tail && self.middle == MiddleMark::Fixed)
    }
    
    /// Check if this is a directed edge (tail to head)
    #[inline]
    pub fn is_directed(&self) -> bool {
        self.left == EdgeMark::Tail && self.right == EdgeMark::Head
    }
}

impl Default for Link {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Separating set with metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SepSet {
    pub nodes: HashSet<Node>,
    pub marker: String,  // "wm" for weakly minimal, etc.
}

/// Graph representation optimized for LPCMCI operations
/// Uses dense arrays where possible for vectorization
#[derive(Debug, Clone)]
pub struct TimeSeriesGraph {
    /// Number of variables
    pub n_vars: usize,
    /// Maximum lag
    pub tau_max: usize,
    /// Minimum lag
    pub tau_min: usize,
    
    /// Dense adjacency representation: [n_vars, n_vars, tau_max+1]
    /// Graph[j][(i, -lag)] stored as graph_matrix[j, i, lag]
    pub graph_matrix: Array3<u8>,  // Encoded link type
    
    /// Sparse adjacency list for fast neighbor iteration
    /// graph_dict[j] = HashMap of (i, lag) -> Link
    pub graph_dict: Vec<HashMap<(usize, i32), Link>>,
    
    /// Full graph including future adjacencies (for rule applications)
    pub graph_full_dict: Vec<HashMap<(usize, i32), Link>>,
    
    /// Definite ancestors for each variable
    pub def_ancs: Vec<HashSet<Node>>,
    
    /// Definite non-ancestors for each variable  
    pub def_non_ancs: Vec<HashSet<Node>>,
    
    /// Ambiguous ancestorships
    pub ambiguous_ancestorships: Vec<HashSet<Node>>,
    
    /// Separating sets
    pub sepsets: Vec<HashMap<Node, Vec<SepSet>>>,
    
    /// P-value maximum tracking
    pub pval_max: Vec<HashMap<Node, f64>>,
    
    /// Test statistic value at max p-value
    pub pval_max_val: Vec<HashMap<Node, f64>>,
    
    /// Conditioning set cardinality at max p-value
    pub pval_max_card: Vec<HashMap<Node, usize>>,
}

impl TimeSeriesGraph {
    pub fn new(n_vars: usize, tau_max: usize, tau_min: usize) -> Self {
        let graph_matrix = Array3::zeros((n_vars, n_vars, tau_max + 1));
        
        let mut graph_dict = Vec::with_capacity(n_vars);
        let mut sepsets = Vec::with_capacity(n_vars);
        let mut pval_max = Vec::with_capacity(n_vars);
        let mut pval_max_val = Vec::with_capacity(n_vars);
        let mut pval_max_card = Vec::with_capacity(n_vars);
        let mut def_ancs = Vec::with_capacity(n_vars);
        let mut def_non_ancs = Vec::with_capacity(n_vars);
        let mut ambiguous = Vec::with_capacity(n_vars);
        
        for _ in 0..n_vars {
            graph_dict.push(HashMap::new());
            sepsets.push(HashMap::new());
            pval_max.push(HashMap::new());
            pval_max_val.push(HashMap::new());
            pval_max_card.push(HashMap::new());
            def_ancs.push(HashSet::new());
            def_non_ancs.push(HashSet::new());
            ambiguous.push(HashSet::new());
        }
        
        Self {
            n_vars,
            tau_max,
            tau_min,
            graph_matrix,
            graph_dict,
            graph_full_dict: Vec::new(),
            def_ancs,
            def_non_ancs,
            ambiguous_ancestorships: ambiguous,
            sepsets,
            pval_max,
            pval_max_val,
            pval_max_card,
        }
    }
    
    /// Initialize with full connectivity (all possible links)
    pub fn initialize_fully_connected(&mut self, link_assumptions: Option<&HashMap<usize, HashMap<(usize, i32), String>>>) {
        let tau_max = self.tau_max as i32;
        let tau_min = self.tau_min as i32;
        
        for j in 0..self.n_vars {
            for i in 0..self.n_vars {
                for lag in tau_min..=tau_max {
                    // Skip self-links at lag 0
                    if i == j && lag == 0 {
                        continue;
                    }
                    
                    let lag_i = -lag;  // Convert to negative lag
                    
                    // Check link assumptions
                    let link = if let Some(assumptions) = link_assumptions {
                        if let Some(links_j) = assumptions.get(&j) {
                            if let Some(link_str) = links_j.get(&(i, lag_i)) {
                                if link_str.is_empty() {
                                    continue;  // No link
                                }
                                Link::from_str(link_str).unwrap_or(Link {
                                    left: EdgeMark::Circle,
                                    middle: MiddleMark::Uncertain,
                                    right: EdgeMark::Head,
                                })
                            } else {
                                // Default link for lagged: o?>
                                Link {
                                    left: EdgeMark::Circle,
                                    middle: MiddleMark::Uncertain,
                                    right: EdgeMark::Head,
                                }
                            }
                        } else {
                            Link {
                                left: EdgeMark::Circle,
                                middle: MiddleMark::Uncertain,
                                right: EdgeMark::Head,
                            }
                        }
                    } else {
                        // Default: o?> for lagged, o?o for contemporaneous
                        if lag_i < 0 {
                            Link {
                                left: EdgeMark::Circle,
                                middle: MiddleMark::Uncertain,
                                right: EdgeMark::Head,
                            }
                        } else {
                            Link {
                                left: EdgeMark::Circle,
                                middle: MiddleMark::Uncertain,
                                right: EdgeMark::Circle,
                            }
                        }
                    };
                    
                    self.graph_dict[j].insert((i, lag_i), link);
                }
            }
        }
        
        self.initialize_full_graph();
    }
    
    /// Initialize full graph dictionary (including reverse directions)
    pub fn initialize_full_graph(&mut self) {
        self.graph_full_dict = vec![HashMap::new(); self.n_vars];
        
        for j in 0..self.n_vars {
            for (&(i, lag_i), &link) in &self.graph_dict[j] {
                self.graph_full_dict[j].insert((i, lag_i), link);
                
                // Add reverse direction for contemporaneous links
                if lag_i == 0 && i != j {
                    let reverse_link = Link {
                        left: link.right_to_left(),
                        middle: link.middle,
                        right: link.left_to_right(),
                    };
                    self.graph_full_dict[i].insert((j, 0), reverse_link);
                }
            }
        }
    }
    
    /// Get link between two nodes
    #[inline]
    pub fn get_link(&self, from: Node, to: Node) -> Option<Link> {
        // Normalize: we store links ending at lag 0
        let lag_diff = from.lag - to.lag;
        
        if to.lag == 0 {
            self.graph_dict[to.var].get(&(from.var, from.lag)).copied()
        } else if from.lag == 0 {
            // Reverse lookup for contemporaneous
            self.graph_dict[from.var]
                .get(&(to.var, 0))
                .map(|link| link.reverse())
        } else {
            // Shift to reference frame where to is at lag 0
            let shifted_from_lag = from.lag - to.lag;
            self.graph_dict[to.var].get(&(from.var, shifted_from_lag)).copied()
        }
    }
    
    /// Set link between two nodes
    pub fn set_link(&mut self, from: Node, to: Node, link: Link) {
        if to.lag == 0 {
            if link.exists() {
                self.graph_dict[to.var].insert((from.var, from.lag), link);
            } else {
                self.graph_dict[to.var].remove(&(from.var, from.lag));
            }
        }
    }
    
    /// Remove link between two nodes
    pub fn remove_link(&mut self, from: Node, to: Node) {
        if to.lag == 0 {
            self.graph_dict[to.var].remove(&(from.var, from.lag));
        }
    }
    
    /// Get all adjacent nodes to a given node
    pub fn get_adjacent(&self, node: Node) -> Vec<Node> {
        if let Some(adj_map) = self.graph_full_dict.get(node.var) {
            adj_map
                .iter()
                .filter(|(_, link)| link.exists())
                .map(|(&(var, lag), _)| Node::new(var, lag + node.lag))
                .filter(|n| n.lag >= -(self.tau_max as i32) && n.lag <= 0)
                .collect()
        } else {
            Vec::new()
        }
    }
    
    /// Get parents (definite ancestors with direct link)
    pub fn get_parents(&self, node: Node) -> HashSet<Node> {
        let mut parents = HashSet::new();
        
        if let Some(links) = self.graph_dict.get(node.var) {
            for (&(var, lag), link) in links {
                if link.left == EdgeMark::Tail && lag + node.lag >= -(self.tau_max as i32) {
                    parents.insert(Node::new(var, lag + node.lag));
                }
            }
        }
        
        parents
    }
    
    /// Save separating set
    pub fn save_sepset(&mut self, x: Node, y: Node, sepset: SepSet) {
        // Determine canonical storage location
        let (key_var, key_node) = if x.lag < 0 || x.var < y.var {
            (y.var, x)
        } else {
            (x.var, y)
        };
        
        self.sepsets[key_var]
            .entry(key_node)
            .or_insert_with(Vec::new)
            .push(sepset);
    }
    
    /// Get separating sets
    pub fn get_sepsets(&self, x: Node, y: Node) -> &[SepSet] {
        let (key_var, key_node) = if x.lag < 0 || x.var < y.var {
            (y.var, x)
        } else {
            (x.var, y)
        };
        
        self.sepsets[key_var]
            .get(&key_node)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

impl Link {
    fn right_to_left(&self) -> EdgeMark {
        match self.right {
            EdgeMark::Head => EdgeMark::Head,  // '>' -> '<'
            EdgeMark::Tail => EdgeMark::Tail,
            EdgeMark::Circle => EdgeMark::Circle,
        }
    }
    
    fn left_to_right(&self) -> EdgeMark {
        match self.left {
            EdgeMark::Head => EdgeMark::Head,  // '<' -> '>'
            EdgeMark::Tail => EdgeMark::Tail,
            EdgeMark::Circle => EdgeMark::Circle,
        }
    }
    
    fn reverse(&self) -> Self {
        Self {
            left: self.right_to_left(),
            middle: self.middle,
            right: self.left_to_right(),
        }
    }
}

/// Configuration for LPCMCI algorithm
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LPCMCIConfig {
    pub tau_min: usize,
    pub tau_max: usize,
    pub pc_alpha: f64,
    pub n_preliminary_iterations: usize,
    pub max_cond_px: usize,
    pub max_p_global: usize,
    pub max_p_non_ancestral: usize,
    pub max_q_global: usize,
    pub max_pds_set: usize,
    pub prelim_with_collider_rules: bool,
    pub parents_of_lagged: bool,
    pub prelim_only: bool,
    pub break_once_separated: bool,
    pub no_non_ancestral_phase: bool,
    pub use_a_pds_t_for_majority: bool,
    pub orient_contemp: u8,
    pub update_middle_marks: bool,
    pub prelim_rules: u8,
    pub fix_all_edges_before_final_orientation: bool,
    pub auto_first: bool,
    pub remember_only_parents: bool,
    pub no_apr: u8,
    pub verbosity: u8,
}

impl Default for LPCMCIConfig {
    fn default() -> Self {
        Self {
            tau_min: 0,
            tau_max: 1,
            pc_alpha: 0.05,
            n_preliminary_iterations: 1,
            max_cond_px: 0,
            max_p_global: usize::MAX,
            max_p_non_ancestral: usize::MAX,
            max_q_global: usize::MAX,
            max_pds_set: usize::MAX,
            prelim_with_collider_rules: true,
            parents_of_lagged: true,
            prelim_only: false,
            break_once_separated: true,
            no_non_ancestral_phase: false,
            use_a_pds_t_for_majority: true,
            orient_contemp: 1,
            update_middle_marks: true,
            prelim_rules: 1,
            fix_all_edges_before_final_orientation: true,
            auto_first: true,
            remember_only_parents: true,
            no_apr: 0,
            verbosity: 0,
        }
    }
}

/// Result of LPCMCI algorithm
#[derive(Debug, Clone)]
pub struct LPCMCIResult {
    /// The learned graph [N, N, tau_max+1] encoded as strings
    pub graph: Array3<String>,
    /// Test statistic values [N, N, tau_max+1]
    pub val_matrix: Array3<f64>,
    /// P-values [N, N, tau_max+1]
    pub p_matrix: Array3<f64>,
}

/// Data container for time series
#[derive(Debug, Clone)]
pub struct TimeSeriesData {
    /// Data matrix [T, N] where T is time steps, N is variables
    pub data: Array2<f64>,
    /// Number of time steps
    pub t: usize,
    /// Number of variables
    pub n: usize,
}

impl TimeSeriesData {
    pub fn new(data: Array2<f64>) -> Self {
        let shape = data.shape();
        Self {
            t: shape[0],
            n: shape[1],
            data,
        }
    }
    
    /// Get lagged data for variable at specific lag
    pub fn get_lagged(&self, var: usize, lag: i32, tau_max: usize) -> ArrayView1<f64> {
        let start = tau_max as i32;
        let abs_lag = lag.unsigned_abs() as usize;
        let offset = start as usize - abs_lag;
        self.data.slice(ndarray::s![offset..self.t - abs_lag, var])
    }
    
    /// Get effective sample size for given tau_max
    pub fn effective_sample_size(&self, tau_max: usize) -> usize {
        self.t - tau_max
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_node_ordering() {
        let n1 = Node::new(0, -2);
        let n2 = Node::new(1, -1);
        let n3 = Node::new(0, -1);
        
        assert!(n1.is_smaller_than(&n2));  // Earlier lag
        assert!(n3.is_smaller_than(&n2));  // Same lag, smaller var
    }
    
    #[test]
    fn test_link_parsing() {
        let link = Link::from_str("-?>").unwrap();
        assert_eq!(link.left, EdgeMark::Tail);
        assert_eq!(link.middle, MiddleMark::Uncertain);
        assert_eq!(link.right, EdgeMark::Head);
        assert_eq!(link.to_string(), "-?>");
        
        let link2 = Link::from_str("o-o").unwrap();
        assert_eq!(link2.left, EdgeMark::Circle);
        assert_eq!(link2.middle, MiddleMark::Fixed);
        assert_eq!(link2.right, EdgeMark::Circle);
    }
    
    #[test]
    fn test_link_pattern_matching() {
        let link = Link::from_str("-?>").unwrap();
        assert!(link.matches_pattern("*->"));
        assert!(link.matches_pattern("-*>"));
        assert!(!link.matches_pattern("<->"));
    }
}

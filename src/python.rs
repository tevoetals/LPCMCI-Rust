use pyo3::prelude::*;
use pyo3::types::PyDict;
use ndarray::Array2;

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
    fn new(data: Vec<Vec<f64>>, significance: &str, gpu_backend: &str) -> PyResult<Self> {
        let _ = gpu_backend;
        let n_rows = data.len();
        let n_cols = if n_rows > 0 { data[0].len() } else { 0 };
        let flat: Vec<f64> = data.into_iter().flatten().collect();
        let array = Array2::from_shape_vec((n_rows, n_cols), flat)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(Self { inner: Some(LPCMCI::new(array, significance)) })
    }
    
    #[pyo3(signature = (tau_max=1, pc_alpha=0.05, verbosity=0, prelim_only=false, break_once_separated=true, no_non_ancestral_phase=false))]
    fn run_lpcmci(
        &mut self,
        py: Python<'_>,
        tau_max: usize,
        pc_alpha: f64,
        verbosity: u8,
        prelim_only: bool,
        break_once_separated: bool,
        no_non_ancestral_phase: bool,
    ) -> PyResult<PyObject> {
        let config = LPCMCIConfig {
            tau_max,
            pc_alpha,
            verbosity,
            prelim_only,
            break_once_separated,
            no_non_ancestral_phase,
            ..Default::default()
        };
        
        let lpcmci = self.inner.as_mut()
            .ok_or_else(|| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("Not initialized"))?;
        
        let result = lpcmci.run(config);
        
        let dict = PyDict::new_bound(py);
        
        let shape = result.graph.shape();
        let mut graph_list: Vec<Vec<Vec<String>>> = Vec::new();
        let mut val_list: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut p_list: Vec<Vec<Vec<f64>>> = Vec::new();
        
        for i in 0..shape[0] {
            let mut gr: Vec<Vec<String>> = Vec::new();
            let mut vr: Vec<Vec<f64>> = Vec::new();
            let mut pr: Vec<Vec<f64>> = Vec::new();
            for j in 0..shape[1] {
                let mut gc: Vec<String> = Vec::new();
                let mut vc: Vec<f64> = Vec::new();
                let mut pc: Vec<f64> = Vec::new();
                for k in 0..shape[2] {
                    gc.push(result.graph[[i, j, k]].clone());
                    vc.push(result.val_matrix[[i, j, k]]);
                    pc.push(result.p_matrix[[i, j, k]]);
                }
                gr.push(gc); vr.push(vc); pr.push(pc);
            }
            graph_list.push(gr); val_list.push(vr); p_list.push(pr);
        }
        
        dict.set_item("graph", graph_list)?;
        dict.set_item("val_matrix", val_list)?;
        dict.set_item("p_matrix", p_list)?;
        
        Ok(dict.into())
    }
    
    #[staticmethod]
    fn get_gpu_info(py: Python<'_>) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        dict.set_item("name", "CPU (Rayon)")?;
        dict.set_item("backend", "None")?;
        Ok(dict.into())
    }
}

#[pymodule]
fn _lpcmci(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLPCMCI>()?;
    Ok(())
}

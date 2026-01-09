//! Python bindings for LPCMCI
//! 
//! This module provides Python bindings using PyO3, allowing the Rust
//! implementation to be called directly from Python with Polars DataFrames.

use pyo3::prelude::*;
use pyo3::exceptions::{PyValueError, PyRuntimeError};
use pyo3::types::{PyDict, PyList};
use ndarray::{Array2, Array3};
use std::collections::HashMap;

use crate::types::*;
use crate::lpcmci::LPCMCI;
use crate::gpu::GpuBackend;

/// Python-facing LPCMCI class
#[pyclass(name = "LPCMCI")]
pub struct PyLPCMCI {
    inner: Option<LPCMCI>,
    data_shape: (usize, usize),
}

#[pymethods]
impl PyLPCMCI {
    /// Create a new LPCMCI instance from numpy array or Polars DataFrame
    #[new]
    #[pyo3(signature = (data, significance="analytic", gpu_backend="auto"))]
    fn new(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        significance: &str,
        gpu_backend: &str,
    ) -> PyResult<Self> {
        // Try to convert from various formats
        let array = convert_to_array2(py, data)?;
        let shape = (array.nrows(), array.ncols());
        
        let backend = match gpu_backend.to_lowercase().as_str() {
            "cuda" => GpuBackend::Cuda,
            "opencl" => GpuBackend::OpenCL,
            "none" | "cpu" => GpuBackend::None,
            "auto" | _ => GpuBackend::Auto,
        };
        
        let lpcmci = LPCMCI::new(array, significance, backend);
        
        Ok(Self {
            inner: Some(lpcmci),
            data_shape: shape,
        })
    }
    
    /// Run the LPCMCI algorithm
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
        link_assumptions: Option<&Bound<'_, PyDict>>,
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
        
        // Convert link assumptions
        let rust_link_assumptions = if let Some(assumptions) = link_assumptions {
            Some(convert_link_assumptions(py, assumptions)?)
        } else {
            None
        };
        
        // Run algorithm
        let lpcmci = self.inner.as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("LPCMCI not initialized"))?;
        
        let result = lpcmci.run(config, rust_link_assumptions);
        
        // Convert result to Python dict
        let result_dict = PyDict::new(py);
        
        // Convert graph array
        let graph_py = array3_string_to_numpy(py, &result.graph)?;
        result_dict.set_item("graph", graph_py)?;
        
        // Convert val_matrix
        let val_py = array3_to_numpy(py, &result.val_matrix)?;
        result_dict.set_item("val_matrix", val_py)?;
        
        // Convert p_matrix
        let p_py = array3_to_numpy(py, &result.p_matrix)?;
        result_dict.set_item("p_matrix", p_py)?;
        
        Ok(result_dict.into())
    }
    
    /// Get GPU device information
    #[staticmethod]
    fn get_gpu_info(py: Python<'_>) -> PyResult<PyObject> {
        let info = crate::gpu::detect_gpu();
        let accelerator = crate::gpu::create_accelerator(info);
        let device_info = accelerator.device_info();
        
        let dict = PyDict::new(py);
        dict.set_item("name", &device_info.name)?;
        dict.set_item("backend", format!("{:?}", device_info.backend))?;
        dict.set_item("memory_bytes", device_info.memory_bytes)?;
        dict.set_item("compute_units", device_info.compute_units)?;
        
        Ok(dict.into())
    }
    
    /// List available GPU devices
    #[staticmethod]
    fn list_devices(py: Python<'_>) -> PyResult<PyObject> {
        let mut devices = Vec::new();
        
        // Check CUDA
        #[cfg(feature = "cuda")]
        {
            if let Ok(_) = cudarc::driver::CudaDevice::new(0) {
                devices.push("CUDA Device 0".to_string());
            }
        }
        
        // Check OpenCL
        #[cfg(feature = "opencl")]
        {
            devices.extend(crate::gpu::opencl::OpenCLAccelerator::list_devices());
        }
        
        if devices.is_empty() {
            devices.push("CPU only".to_string());
        }
        
        let list = PyList::new(py, devices)?;
        Ok(list.into())
    }
}

/// Convert Python data (numpy array, Polars DataFrame, or list) to ndarray
fn convert_to_array2(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    // Try numpy array first
    if let Ok(numpy) = py.import("numpy") {
        if let Ok(true) = data.is_instance(&numpy.getattr("ndarray")?) {
            return numpy_to_array2(py, data);
        }
    }
    
    // Try Polars DataFrame
    if let Ok(polars) = py.import("polars") {
        if let Ok(true) = data.is_instance(&polars.getattr("DataFrame")?) {
            return polars_df_to_array2(py, data);
        }
    }
    
    // Try pandas DataFrame
    if let Ok(pandas) = py.import("pandas") {
        if let Ok(true) = data.is_instance(&pandas.getattr("DataFrame")?) {
            return pandas_df_to_array2(py, data);
        }
    }
    
    // Try list of lists
    if data.is_instance_of::<PyList>() {
        return list_to_array2(py, data);
    }
    
    Err(PyValueError::new_err(
        "Data must be a numpy array, Polars DataFrame, pandas DataFrame, or list of lists"
    ))
}

/// Convert numpy array to Array2<f64>
fn numpy_to_array2(py: Python<'_>, array: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    let numpy = py.import("numpy")?;
    
    // Ensure it's a 2D float64 array
    let array = numpy.call_method1("asarray", (array,))?;
    let array = numpy.call_method1("atleast_2d", (&array,))?;
    let array = array.call_method1("astype", ("float64",))?;
    
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape.len() != 2 {
        return Err(PyValueError::new_err("Array must be 2-dimensional"));
    }
    
    let flat: Vec<f64> = array.call_method0("flatten")?.extract()?;
    
    Array2::from_shape_vec((shape[0], shape[1]), flat)
        .map_err(|e| PyValueError::new_err(format!("Failed to create array: {}", e)))
}

/// Convert Polars DataFrame to Array2<f64>
fn polars_df_to_array2(py: Python<'_>, df: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    // Use .to_numpy() method
    let array = df.call_method0("to_numpy")?;
    numpy_to_array2(py, &array)
}

/// Convert pandas DataFrame to Array2<f64>
fn pandas_df_to_array2(py: Python<'_>, df: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    let values = df.getattr("values")?;
    numpy_to_array2(py, &values)
}

/// Convert list of lists to Array2<f64>
fn list_to_array2(_py: Python<'_>, list: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    let rows: Vec<Vec<f64>> = list.extract()?;
    
    if rows.is_empty() {
        return Err(PyValueError::new_err("Empty data"));
    }
    
    let n_cols = rows[0].len();
    let n_rows = rows.len();
    
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    
    Array2::from_shape_vec((n_rows, n_cols), flat)
        .map_err(|e| PyValueError::new_err(format!("Failed to create array: {}", e)))
}

/// Convert link assumptions from Python dict
fn convert_link_assumptions(
    _py: Python<'_>,
    assumptions: &Bound<'_, PyDict>,
) -> PyResult<HashMap<usize, HashMap<(usize, i32), String>>> {
    let mut result: HashMap<usize, HashMap<(usize, i32), String>> = HashMap::new();
    
    for (key, value) in assumptions.iter() {
        let j: usize = key.extract()?;
        let inner_dict: &Bound<'_, PyDict> = value.downcast()?;
        
        let mut inner_map: HashMap<(usize, i32), String> = HashMap::new();
        
        for (inner_key, inner_value) in inner_dict.iter() {
            let tuple: (usize, i32) = inner_key.extract()?;
            let link_str: String = inner_value.extract()?;
            inner_map.insert(tuple, link_str);
        }
        
        result.insert(j, inner_map);
    }
    
    Ok(result)
}

/// Convert Array3<String> to numpy array
fn array3_string_to_numpy(py: Python<'_>, array: &Array3<String>) -> PyResult<PyObject> {
    let numpy = py.import("numpy")?;
    let shape = array.shape();
    
    // Convert to nested list
    let mut outer = Vec::new();
    for i in 0..shape[0] {
        let mut middle = Vec::new();
        for j in 0..shape[1] {
            let mut inner = Vec::new();
            for k in 0..shape[2] {
                inner.push(array[[i, j, k]].clone());
            }
            middle.push(inner);
        }
        outer.push(middle);
    }
    
    let list = PyList::new(py, outer)?;
    let arr = numpy.call_method1("array", (list,))?;
    Ok(arr.into())
}

/// Convert Array3<f64> to numpy array
fn array3_to_numpy(py: Python<'_>, array: &Array3<f64>) -> PyResult<PyObject> {
    let numpy = py.import("numpy")?;
    let shape = array.shape();
    
    let flat: Vec<f64> = array.iter().copied().collect();
    let flat_arr = numpy.call_method1("array", (flat,))?;
    let reshaped = flat_arr.call_method1("reshape", ((shape[0], shape[1], shape[2]),))?;
    
    Ok(reshaped.into())
}

/// Batch partial correlation computation (standalone function)
#[pyfunction]
#[pyo3(signature = (data, pairs, tau_max=1, gpu_backend="auto"))]
fn batch_parcorr(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    pairs: Vec<(usize, usize)>,
    tau_max: usize,
    gpu_backend: &str,
) -> PyResult<PyObject> {
    let array = convert_to_array2(py, data)?;
    
    let backend = match gpu_backend.to_lowercase().as_str() {
        "cuda" => GpuBackend::Cuda,
        "opencl" => GpuBackend::OpenCL,
        "none" | "cpu" => GpuBackend::None,
        "auto" | _ => GpuBackend::Auto,
    };
    
    let accelerator = crate::gpu::create_accelerator(backend);
    let results = accelerator.batch_correlations(&array, &pairs);
    
    let numpy = py.import("numpy")?;
    let arr = numpy.call_method1("array", (results,))?;
    
    Ok(arr.into())
}

/// Python module definition
#[pymodule]
fn lpcmci(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLPCMCI>()?;
    m.add_function(wrap_pyfunction!(batch_parcorr, m)?)?;
    
    // Add version info
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    
    Ok(())
}

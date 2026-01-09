"""
LPCMCI - High-Performance Causal Discovery for Time Series
"""

import numpy as np

# Importar o módulo Rust
from lpcmci._lpcmci import LPCMCI as _RustLPCMCI

__version__ = "0.1.0"

class LPCMCI:
    def __init__(self, data, significance="analytic", gpu_backend="auto"):
        if isinstance(data, np.ndarray):
            data = data.tolist()
        self._rust = _RustLPCMCI(data, significance, gpu_backend)
    
    def run_lpcmci(self, tau_max=1, pc_alpha=0.05, verbosity=0, 
                   prelim_only=False, break_once_separated=True,
                   no_non_ancestral_phase=False, **kwargs):
        return self._rust.run_lpcmci(
            tau_max=tau_max,
            pc_alpha=pc_alpha,
            verbosity=verbosity,
            prelim_only=prelim_only,
            break_once_separated=break_once_separated,
            no_non_ancestral_phase=no_non_ancestral_phase,
        )
    
    @staticmethod
    def get_gpu_info():
        return _RustLPCMCI.get_gpu_info()

def get_gpu_info():
    return LPCMCI.get_gpu_info()

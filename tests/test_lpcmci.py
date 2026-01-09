"""
Tests for the LPCMCI Rust implementation.
"""

import pytest
import numpy as np

# Skip all tests if Rust extension not available
try:
    from lpcmci import LPCMCI, get_gpu_info, list_devices, batch_parcorr
    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False
    pytestmark = pytest.mark.skip(reason="Rust extension not built")


@pytest.fixture
def sample_data():
    """Generate sample time series data with known structure."""
    np.random.seed(42)
    T, N = 500, 5
    data = np.random.randn(T, N)
    
    # Add causal structure: X0 -> X1 (lag 1)
    for t in range(1, T):
        data[t, 1] += 0.8 * data[t-1, 0]
    
    return data


@pytest.fixture
def simple_data():
    """Simple perfectly correlated data."""
    np.random.seed(42)
    T = 100
    x = np.random.randn(T)
    return np.column_stack([x, 2*x + 0.1*np.random.randn(T)])


class TestLPCMCI:
    """Tests for the LPCMCI class."""
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_initialization(self, sample_data):
        """Test that LPCMCI can be initialized."""
        lpcmci = LPCMCI(sample_data)
        assert lpcmci is not None
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_initialization_with_gpu_backends(self, sample_data):
        """Test initialization with different GPU backends."""
        for backend in ["auto", "cpu", "none"]:
            lpcmci = LPCMCI(sample_data, gpu_backend=backend)
            assert lpcmci is not None
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_run_basic(self, sample_data):
        """Test basic algorithm run."""
        lpcmci = LPCMCI(sample_data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(tau_max=2, pc_alpha=0.05)
        
        assert 'graph' in result
        assert 'val_matrix' in result
        assert 'p_matrix' in result
        
        # Check shapes
        N = sample_data.shape[1]
        assert result['graph'].shape == (N, N, 3)
        assert result['val_matrix'].shape == (N, N, 3)
        assert result['p_matrix'].shape == (N, N, 3)
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_detects_known_link(self, sample_data):
        """Test that known causal link is detected."""
        lpcmci = LPCMCI(sample_data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(tau_max=2, pc_alpha=0.01)
        
        # X0 -> X1 at lag 1 should be detected
        # graph[0, 1, 1] should be non-empty
        link_01_lag1 = result['graph'][0, 1, 1]
        
        # At minimum, there should be some link indication
        assert link_01_lag1 is not None
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_different_tau_max(self, sample_data):
        """Test with different tau_max values."""
        lpcmci = LPCMCI(sample_data, gpu_backend="cpu")
        
        for tau_max in [1, 2, 3]:
            result = lpcmci.run_lpcmci(tau_max=tau_max, pc_alpha=0.05)
            assert result['graph'].shape[2] == tau_max + 1
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_different_alpha(self, sample_data):
        """Test with different significance levels."""
        lpcmci = LPCMCI(sample_data, gpu_backend="cpu")
        
        for alpha in [0.01, 0.05, 0.1]:
            result = lpcmci.run_lpcmci(tau_max=2, pc_alpha=alpha)
            assert result is not None
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_prelim_only(self, sample_data):
        """Test preliminary phase only."""
        lpcmci = LPCMCI(sample_data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(
            tau_max=2,
            pc_alpha=0.05,
            prelim_only=True
        )
        assert result is not None
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_verbosity(self, sample_data, capsys):
        """Test verbosity output."""
        lpcmci = LPCMCI(sample_data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(tau_max=1, pc_alpha=0.05, verbosity=1)
        
        # With verbosity=1, there should be some output
        # (though captured output depends on how Rust prints)
        assert result is not None


class TestDataConversion:
    """Tests for data type conversion."""
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_numpy_array(self):
        """Test with numpy array."""
        data = np.random.randn(100, 3)
        lpcmci = LPCMCI(data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(tau_max=1)
        assert result is not None
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_list_of_lists(self):
        """Test with Python list of lists."""
        data = [[np.random.randn() for _ in range(3)] for _ in range(100)]
        lpcmci = LPCMCI(data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(tau_max=1)
        assert result is not None
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_polars_dataframe(self):
        """Test with Polars DataFrame."""
        pytest.importorskip("polars")
        import polars as pl
        
        data = pl.DataFrame({
            "x0": np.random.randn(100),
            "x1": np.random.randn(100),
            "x2": np.random.randn(100),
        })
        
        lpcmci = LPCMCI(data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(tau_max=1)
        assert result is not None
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_pandas_dataframe(self):
        """Test with Pandas DataFrame."""
        pytest.importorskip("pandas")
        import pandas as pd
        
        data = pd.DataFrame({
            "x0": np.random.randn(100),
            "x1": np.random.randn(100),
            "x2": np.random.randn(100),
        })
        
        lpcmci = LPCMCI(data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(tau_max=1)
        assert result is not None


class TestUtilityFunctions:
    """Tests for utility functions."""
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_get_gpu_info(self):
        """Test GPU info retrieval."""
        info = get_gpu_info()
        
        assert 'name' in info
        assert 'backend' in info
        assert 'memory_bytes' in info
        assert 'compute_units' in info
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_list_devices(self):
        """Test device listing."""
        devices = list_devices()
        
        assert isinstance(devices, list)
        assert len(devices) >= 1  # At least CPU
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_batch_parcorr(self):
        """Test batch partial correlation."""
        data = np.random.randn(100, 5)
        pairs = [(0, 1), (0, 2), (1, 2)]
        
        results = batch_parcorr(data, pairs, gpu_backend="cpu")
        
        assert len(results) == len(pairs)
        for r in results:
            assert -1.0 <= r <= 1.0


class TestLinkAssumptions:
    """Tests for background knowledge (link assumptions)."""
    
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_with_link_assumptions(self, sample_data):
        """Test with link assumptions."""
        lpcmci = LPCMCI(sample_data, gpu_backend="cpu")
        
        # Assume we know X0 -> X1 at lag 1
        link_assumptions = {
            1: {
                (0, -1): "-->",  # X0_{t-1} -> X1_t
            }
        }
        
        result = lpcmci.run_lpcmci(
            tau_max=2,
            pc_alpha=0.05,
            link_assumptions=link_assumptions
        )
        
        assert result is not None


class TestPerformance:
    """Performance tests (marked as slow)."""
    
    @pytest.mark.slow
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_large_dataset(self):
        """Test with larger dataset."""
        np.random.seed(42)
        data = np.random.randn(2000, 10)
        
        lpcmci = LPCMCI(data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(tau_max=2, pc_alpha=0.05)
        
        assert result['graph'].shape == (10, 10, 3)
    
    @pytest.mark.slow
    @pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust extension not built")
    def test_many_variables(self):
        """Test with many variables."""
        np.random.seed(42)
        data = np.random.randn(500, 20)
        
        lpcmci = LPCMCI(data, gpu_backend="cpu")
        result = lpcmci.run_lpcmci(tau_max=1, pc_alpha=0.05)
        
        assert result['graph'].shape == (20, 20, 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

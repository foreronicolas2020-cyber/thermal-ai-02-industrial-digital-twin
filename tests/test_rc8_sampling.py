import numpy as np
import pytest
from app.monte_carlo import sample_parameters, ParameterSpec

def test_reproducibility():
    assert np.array_equal(sample_parameters(100, 42), sample_parameters(100, 42))
    assert not np.array_equal(sample_parameters(100, 42), sample_parameters(100, 43))

def test_bounds():
    x = sample_parameters(1000, 42)
    assert x.shape == (1000, 4)
    assert np.all((x >= [550, 0.0008, 0.0004, 0.07]) & (x <= [750, 0.0016, 0.0012, 0.13]))

def test_fixed_parameters():
    specs = (ParameterSpec(650, 650), ParameterSpec(.0012, .0012), ParameterSpec(.0008, .0008), ParameterSpec(.1, .1))
    assert np.all(sample_parameters(20, 42, specs) == [650, .0012, .0008, .1])

@pytest.mark.parametrize("n", [0, -1, 100001, 1.5, True])
def test_invalid_count(n):
    with pytest.raises(ValueError):
        sample_parameters(n, 42)

@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        sample_parameters(10, seed)

@pytest.mark.parametrize("lo,hi", [(2,1), (0,1), (float('nan'),1), (1,float('inf'))])
def test_invalid_spec(lo, hi):
    with pytest.raises(ValueError):
        ParameterSpec(lo, hi)

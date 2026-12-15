"""RC8 experimental sampling; distributions are synthetic assumptions."""
from dataclasses import dataclass
from numbers import Integral
import math
import numpy as np

@dataclass(frozen=True)
class ParameterSpec:
    low: float
    high: float

    def __post_init__(self):
        if not (math.isfinite(self.low) and math.isfinite(self.high) and 0 < self.low <= self.high):
            raise ValueError("Expected finite positive ordered bounds")

DEFAULT_SPECS = (
    ParameterSpec(550, 750),  # clean U, W/(m2 K)
    ParameterSpec(.0008, .0016),  # asymptotic fouling, m2 K/W
    ParameterSpec(.0004, .0012),  # first-order rate, 1/h
    ParameterSpec(.07, .13),  # fraction of resistance remaining after cleaning
)
PARAMETER_NAMES = ("clean_U", "R_inf", "k_per_h", "cleaning_residual")

def sample_parameters(n, seed, specs=DEFAULT_SPECS):
    """Independent uniform inputs, PCG64, no global random state."""
    if isinstance(n, bool) or not isinstance(n, Integral) or not 1 <= n <= 100000:
        raise ValueError("n must be an integer in [1, 100000]")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if len(specs) != 4 or not all(isinstance(s, ParameterSpec) for s in specs):
        raise ValueError("Expected four parameter specifications")
    if specs[3].high > 1:
        raise ValueError("Cleaning residual fraction cannot exceed one")
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.uniform([s.low for s in specs], [s.high for s in specs], size=(n, 4))

"""Gauss-Stokes point-cloud orientation. CUDA is loaded only when solving."""
from .config import SolverConfig

__version__ = "0.1.0"
__all__ = ["SolverConfig", "orient", "OrientationResult", "__version__"]


def __getattr__(name):
    if name in {"orient", "OrientationResult"}:
        from . import api
        return getattr(api, name)
    raise AttributeError(name)

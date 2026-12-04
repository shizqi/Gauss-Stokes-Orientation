"""Internal numerical implementation; use :mod:`gauss_stokes` for stable defaults."""


def __getattr__(name):
    if name == "GaussStokesGPU":
        from .operator import GaussStokesGPU
        return GaussStokesGPU
    raise AttributeError(name)


__all__ = ["GaussStokesGPU"]

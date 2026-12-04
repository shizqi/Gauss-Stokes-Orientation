"""Validated profiles matching the selected full-model solver settings."""
from dataclasses import asdict, dataclass, fields, replace
import math
from numbers import Real


@dataclass(frozen=True)
class SolverConfig:
    c: float = 0.03
    k: int = 4
    beta: float = 1.5888351932166398
    backend: str = "tree"
    theta: float = 0.25
    leaf_size: int = 32
    max_depth: int = 16
    max_pairs: int = 64_000_000
    dtype: str = "float32"
    preconditioner: str = "jacobi"
    atol: float = 1e-4
    btol: float = 1e-4
    max_iters: int = 100
    residual_corrections: int = 8

    def __post_init__(self):
        limits = {"k": (1, 16), "leaf_size": (1, 2**31 - 1),
                  "max_depth": (1, 20), "max_pairs": (1, (2**31 - 1) // 2),
                  "max_iters": (1, 2**31 - 1), "residual_corrections": (0, 2**31 - 1)}
        for key, (low, high) in limits.items():
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}]")
        for key in ("c", "beta", "theta", "atol", "btol"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        if self.c <= 0 or self.beta < 0 or self.atol < 0 or self.btol < 0:
            raise ValueError("Require c > 0, beta >= 0, atol >= 0 and btol >= 0")
        if not 0 <= self.theta < 1:
            raise ValueError("theta must be in [0, 1)")
        if self.backend not in ("tree", "direct"):
            raise ValueError("backend must be tree or direct")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        if self.preconditioner not in ("jacobi", "none", "block-jacobi"):
            raise ValueError("preconditioner must be jacobi, none or block-jacobi")

    @classmethod
    def from_profile(cls, name="fast", **overrides):
        if name not in PROFILES:
            raise ValueError(f"Unknown profile {name!r}; choose one of {', '.join(PROFILES)}")
        unknown = set(overrides) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError("Unknown configuration keys: " + ", ".join(sorted(unknown)))
        return replace(cls(**PROFILES[name]), **overrides)

    def to_dict(self):
        return asdict(self)

    def operator_kwargs(self):
        return {key: value for key, value in self.to_dict().items()
                if key not in {"atol", "btol", "max_iters", "residual_corrections"}}


PROFILES = {
    "fast": {},
    "strict": {"atol": 2e-6, "btol": 2e-6, "max_iters": 4000},
    "noise025": {"k": 16, "beta": 30.0},
    "noise05": {"k": 16, "beta": 173.20508075688772},
}

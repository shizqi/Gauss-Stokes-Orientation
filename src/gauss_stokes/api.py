"""Public orientation API. Coordinates and outputs retain the input row order."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
from .config import SolverConfig
from .io import normalize_points, unit_normals, validate_points, write_oriented_ply


def output_paths(prefix):
    prefix = Path(prefix)
    return {kind: Path(str(prefix) + "." + kind) for kind in ("ply", "npz", "json")}


def check_output_paths(prefix, overwrite=False):
    paths = output_paths(prefix)
    for path in paths.values():
        if path.is_dir() or (path.exists() and not overwrite):
            raise FileExistsError(f"Output already exists: {path}; choose another prefix or --overwrite")
    return paths


@dataclass
class OrientationResult:
    points: np.ndarray
    normals: np.ndarray
    q: np.ndarray
    q_internal: np.ndarray
    info: dict

    def save(self, prefix, *, overwrite=False):
        """Write PLY, NPZ and JSON. JSON is installed last as the completion record."""
        paths = check_output_paths(prefix, overwrite)
        paths["json"].parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(self.info, output_files={key: path.name for key, path in paths.items()})
        serialized = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        temporary = {}
        try:
            for kind, path in paths.items():
                fd, name = tempfile.mkstemp(prefix=".gs-", suffix=".tmp", dir=path.parent)
                os.close(fd)
                temporary[kind] = Path(name)
            write_oriented_ply(temporary["ply"], self.points, self.normals)
            with temporary["npz"].open("wb") as stream:
                np.savez_compressed(stream, x=self.points, normals=self.normals,
                                    q=self.q, q_internal=self.q_internal)
            temporary["json"].write_text(serialized, encoding="utf-8")
            # Invalidate a previous completion record before replacing its data.
            # An interrupted overwrite must not leave old diagnostics beside new arrays.
            if overwrite:
                paths["json"].unlink(missing_ok=True)
            for kind, path in paths.items():
                os.replace(temporary[kind], path)
        finally:
            for path in temporary.values():
                path.unlink(missing_ok=True)
        return paths


def orient(points, config=None, *, progress=0):
    """Orient finite N x 3 points; return an OrientationResult, even if unconverged.

    Requires Linux/WSL2, CUDA, CuPy and (for the tree backend) g++.
    ``config`` is a SolverConfig; no subsampling or reference normals are used.
    ``progress`` is the LSQR print interval (0 disables progress messages).
    """
    start = time.perf_counter()
    config = SolverConfig() if config is None else config
    if not isinstance(config, SolverConfig):
        raise TypeError("config must be a SolverConfig")
    if type(progress) is not int or progress < 0:
        raise ValueError("progress must be a nonnegative integer")
    points = validate_points(points)
    normalized, center, scale = normalize_points(points)
    if sys.platform != "linux":
        raise RuntimeError("GPU solving is supported on Linux or WSL2; native Windows is not supported")
    try:
        from gs_gpu.preconditioners import ExperimentalGS
    except ImportError as error:
        raise RuntimeError("CUDA dependencies are unavailable. Install a compatible CuPy build; see README.md") from error
    problem = ExperimentalGS(normalized, **config.operator_kwargs())
    q_internal, solver = problem.solve(atol=config.atol, btol=config.btol,
                                       iter_lim=config.max_iters, progress=progress,
                                       residual_corrections=config.residual_corrections)
    if not np.isfinite(q_internal).all():
        raise FloatingPointError("Nonfinite solution; refusing to export normals")
    normals, invalid = unit_normals(q_internal)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        q = (q_internal * scale) * scale
    if not np.isfinite(q).all() or np.any((q_internal != 0) & (q == 0)):
        raise FloatingPointError("Physical q cannot be represented; rescale the input coordinates")
    from .provenance import runtime_provenance
    info = dict(solver, config=config.to_dict(), input_points=len(points),
                normalization_center=center.tolist(), normalization_scale=scale,
                invalid_normals=invalid, orientation_wall_seconds=time.perf_counter() - start,
                core_setup_plus_solve_seconds=solver["setup_seconds"] + solver["solve_seconds"],
                timing_note="Fresh-process startup/JIT may be included; no benchmark warm-up is performed.",
                created_utc=datetime.now(timezone.utc).isoformat(), provenance=runtime_provenance())
    return OrientationResult(points, normals, q, q_internal, info)

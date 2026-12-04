"""Writable runtime cache for installed (including read-only) packages."""
import os
import platform
from pathlib import Path


def cache_directory():
    override = os.environ.get("GAUSS_STOKES_CACHE_DIR")
    if override:
        base = Path(override).expanduser()
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "gauss-stokes"
    path = base / (platform.system().lower() + "-" + platform.machine().lower())
    path.mkdir(parents=True, exist_ok=True)
    return path

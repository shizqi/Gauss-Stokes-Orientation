"""Public source hashes and runtime versions, without host/user identifiers."""
import hashlib
import platform
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    import gs_gpu
    hashes = {}
    for directory in (Path(__file__).parent, Path(gs_gpu.__file__).parent):
        for path in sorted(directory.iterdir()):
            if path.suffix in {".py", ".cu", ".cpp"}:
                hashes[directory.name + "/" + path.name] = file_sha256(path)
    return hashes


def runtime_provenance():
    import cupy as cp
    import numpy as np
    import scipy
    from . import __version__
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = device["name"]
    return dict(package_version=__version__, source_sha256=source_hashes(),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                cuda_driver=cp.cuda.runtime.driverGetVersion(),
                gpu=name.decode() if isinstance(name, bytes) else name,
                device_memory_bytes=int(device["totalGlobalMem"]))

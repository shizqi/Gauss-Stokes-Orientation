import os
import pytest


def pytest_collection_modifyitems(items):
    if os.environ.get("GS_RUN_GPU_TESTS") != "1":
        reason = pytest.mark.skip(reason="Set GS_RUN_GPU_TESTS=1 to run CUDA tests")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(reason)


@pytest.fixture(scope="session")
def cupy():
    # A requested GPU run must fail, not silently skip, if CUDA is broken.
    import cupy as cp
    assert cp.cuda.runtime.getDeviceCount() > 0
    assert cp.arange(4).sum().item() == 6
    return cp

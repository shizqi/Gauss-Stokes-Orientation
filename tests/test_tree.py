import shutil
import sys
import numpy as np
import pytest
from gs_gpu.tree import build_tree

pytestmark = pytest.mark.skipif(sys.platform != "linux" or shutil.which("g++") is None,
                                reason="C++ tree builder needs Linux and g++")


def test_grouped_partition_and_user_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("GAUSS_STOKES_CACHE_DIR", str(tmp_path))
    points = np.random.default_rng(8).normal(size=(40, 3))
    tree = build_tree(points, leaf_size=4, theta=0)
    assert sorted(tree["order"].tolist()) == list(range(len(points)))
    assert len(tree["far_a"]) == 0
    assert tree["near_point_pairs"] == len(points)**2
    assert list(tmp_path.rglob("tree_*.so"))


def test_interaction_budget_failure():
    points = np.random.default_rng(8).normal(size=(40, 3))
    with pytest.raises(RuntimeError, match="budget exceeded"):
        build_tree(points, leaf_size=2, theta=0, max_pairs=1)

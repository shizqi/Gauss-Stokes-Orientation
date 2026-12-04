import json
import numpy as np
from gauss_stokes import api
from gauss_stokes.cli import main


def test_input_check(tmp_path, capsys):
    path = tmp_path / "cloud.npy"
    np.save(path, [[0., 0, 0], [1, 0, 0]])
    assert main([str(path), "--check-input"]) == 0
    assert json.loads(capsys.readouterr().out)["points"] == 2


def test_nonconvergence_saved_before_exit_two(tmp_path, monkeypatch):
    path = tmp_path / "input.npy"
    points = np.array([[0., 0, 0], [1, 0, 0]])
    np.save(path, points)
    result = api.OrientationResult(points, np.ones((2, 3)) / np.sqrt(3), np.ones((2, 3)),
                                    np.ones((2, 3)), {"converged": False, "iterations": 100, "invalid_normals": 0})
    monkeypatch.setattr(api, "orient", lambda *args, **kwargs: result)
    prefix = tmp_path / "result"
    assert main([str(path), "--output", str(prefix), "--require-converged"]) == 2
    info = json.loads((tmp_path / "result.json").read_text())
    assert not info["converged"] and info["input_name"] == "input.npy"
    assert len(info["input_sha256"]) == 64


def test_input_cannot_be_overwritten(tmp_path):
    path = tmp_path / "cloud.npz"
    np.savez(path, x=[[0., 0, 0], [1, 0, 0]])
    original = path.read_bytes()
    assert main([str(path), "--output", str(tmp_path / "cloud"), "--overwrite"]) == 1
    assert path.read_bytes() == original

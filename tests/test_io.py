import json
from pathlib import Path
import numpy as np
import pytest
from gauss_stokes.api import OrientationResult
from gauss_stokes.io import load_points, normalize_points, unit_normals, validate_points, write_oriented_ply

POINTS = np.array([[1.123456789, 2, 3], [-2, 0, 1], [0, -3, 4]], dtype=float)


@pytest.mark.parametrize("kind", ["npy", "npz", "xyz", "ply"])
def test_roundtrip_coordinates_ignore_normals(tmp_path, kind):
    path = tmp_path / ("points." + kind)
    if kind == "npy":
        np.save(path, np.column_stack([POINTS, np.full_like(POINTS, np.nan)]))
    elif kind == "npz":
        np.savez(path, x=POINTS, normals=np.full_like(POINTS, np.nan))
    elif kind == "xyz":
        np.savetxt(path, np.column_stack([POINTS, -POINTS]))
    else:
        write_oriented_ply(path, POINTS, np.zeros_like(POINTS))
    np.testing.assert_array_equal(load_points(path), POINTS)


@pytest.mark.parametrize("encoding", ["ascii", "binary_little_endian", "binary_big_endian"])
def test_ply_property_order_and_faces(tmp_path, encoding):
    path = tmp_path / "reordered.ply"
    header = (f"ply\nformat {encoding} 1.0\nelement vertex 3\n"
              "property double z\nproperty uchar red\nproperty double x\nproperty double y\n"
              "element face 1\nproperty list uchar int vertex_indices\nend_header\n").encode()
    if encoding == "ascii":
        body = b"".join(f"{z} 128 {x} {y}\n".encode() for x, y, z in POINTS) + b"3 0 1 2\n"
    else:
        endian = "<" if encoding == "binary_little_endian" else ">"
        raw = np.zeros(3, dtype=[("z", endian + "f8"), ("red", "u1"), ("x", endian + "f8"), ("y", endian + "f8")])
        for i, key in enumerate(("x", "y", "z")):
            raw[key] = POINTS[:, i]
        body = raw.tobytes()  # Face data is deliberately unused.
    path.write_bytes(header + body)
    np.testing.assert_array_equal(load_points(path), POINTS)


@pytest.mark.parametrize("encoding", ["ascii", "binary_little_endian"])
def test_truncated_ply_rejected(tmp_path, encoding):
    path = tmp_path / "bad.ply"
    header = (f"ply\nformat {encoding} 1.0\nelement vertex 3\n"
              "property float x\nproperty float y\nproperty float z\nend_header\n").encode()
    body = b"0 0 0\n1 1 1\n" if encoding == "ascii" else np.zeros((2, 3), dtype="<f4").tobytes()
    path.write_bytes(header + body)
    with pytest.raises(ValueError, match="Truncated"):
        load_points(path)


@pytest.mark.parametrize("points", [np.ones((1, 3)), np.ones((3, 2)), np.ones((3, 3)),
                                  [[0, 0, 0], [1, np.nan, 2]], [[0, 0, 0], [1j, 0, 0]]])
def test_invalid_points(points):
    with pytest.raises(ValueError):
        validate_points(points)


def test_normalization_preserves_row_order():
    normalized, center, scale = normalize_points(POINTS)
    np.testing.assert_allclose(normalized * scale + center, POINTS)
    assert np.ptp(normalized, axis=0).max() == 2


def test_normals_safe_for_extreme_magnitude():
    normals, invalid = unit_normals([[1e300, 0, 0], [0, 1e-300, 0], [0, 0, 0]])
    np.testing.assert_array_equal(normals, [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
    assert invalid == 1


def test_save_outputs_and_refuse_overwrite(tmp_path):
    normals, _ = unit_normals(POINTS)
    result = OrientationResult(POINTS, normals, POINTS * 4, POINTS,
                               {"converged": False, "iterations": 100})
    prefix = tmp_path / "a.name"
    paths = result.save(prefix)
    assert paths["ply"].name == "a.name.ply"
    np.testing.assert_array_equal(load_points(paths["ply"]), POINTS)
    with np.load(paths["npz"]) as data:
        np.testing.assert_array_equal(data["normals"], normals)
        np.testing.assert_array_equal(data["q"], POINTS * 4)
    assert json.loads(paths["json"].read_text())["converged"] is False
    before = paths["json"].read_bytes()
    with pytest.raises(FileExistsError):
        result.save(prefix)
    assert paths["json"].read_bytes() == before
    result.save(prefix, overwrite=True)
    assert not list(tmp_path.glob(".gs-*"))


def test_failed_overwrite_invalidates_old_completion_record(tmp_path, monkeypatch):
    from gauss_stokes import api
    normals, _ = unit_normals(POINTS)
    result = OrientationResult(POINTS, normals, POINTS, POINTS, {"converged": False})
    prefix = tmp_path / "result"
    result.save(prefix)
    original_replace = api.os.replace

    def interrupted_replace(source, target):
        if Path(target).suffix == ".npz":
            raise OSError("Simulated disk write failure")
        return original_replace(source, target)

    monkeypatch.setattr(api.os, "replace", interrupted_replace)
    with pytest.raises(OSError):
        result.save(prefix, overwrite=True)
    assert not (tmp_path / "result.json").exists()
    assert not list(tmp_path.glob(".gs-*"))

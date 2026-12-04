"""Coordinate-only input and oriented point-cloud output (no normal input)."""
from pathlib import Path
import numpy as np

_PLY_TYPES = {
    "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
    "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
    "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
    "float": "f4", "double": "f8", "float32": "f4", "float64": "f8",
}


def validate_points(points):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("Expected an N x 3 coordinate array with at least two points")
    if np.iscomplexobj(points):
        raise ValueError("Coordinates must be real")
    points = np.ascontiguousarray(points, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("Coordinates must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        extent = np.ptp(points, axis=0)
    if not np.isfinite(extent).all() or extent.max() <= 0:
        raise ValueError("Point cloud has zero or unrepresentable extent")
    return points


def normalize_points(points):
    points = validate_points(points)
    # Same isotropic normalization as the full-model study.
    low, high = points.min(0), points.max(0)
    center = low / 2 + high / 2
    scale = float(np.ptp(points, axis=0).max() / 2)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Point cloud scale cannot be represented")
    return (points - center) / scale, center, scale


def _read_ply(path):
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("Invalid PLY signature")
        properties, count, format_name = [], None, None
        vertex, preceding_rows = False, 0
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("Truncated PLY header")
            tokens = line.decode("ascii").strip().split()
            if not tokens or tokens[0] in {"comment", "obj_info"}:
                continue
            if tokens[0] == "end_header":
                break
            if tokens[0] == "format":
                if len(tokens) != 3 or tokens[2] != "1.0":
                    raise ValueError("Expected PLY format version 1.0")
                format_name = tokens[1]
            elif tokens[0] == "element":
                if len(tokens) != 3 or int(tokens[2]) < 0:
                    raise ValueError("Invalid PLY element declaration")
                vertex = tokens[1] == "vertex"
                if vertex:
                    if count is not None or preceding_rows:
                        raise ValueError("PLY vertex must be the first nonempty element")
                    count = int(tokens[2])
                elif count is None:
                    preceding_rows += int(tokens[2])
            elif tokens[0] == "property" and vertex:
                if len(tokens) != 3 or tokens[1] not in _PLY_TYPES:
                    raise ValueError("Only scalar PLY vertex properties are supported")
                properties.append((tokens[2], _PLY_TYPES[tokens[1]]))
        names = [name for name, _ in properties]
        if count is None or count < 2 or not all(key in names for key in ("x", "y", "z")):
            raise ValueError("PLY must have at least two XYZ vertices")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate PLY vertex property")
        if format_name == "ascii":
            rows = []
            for _ in range(count):
                row = stream.readline().split()
                if len(row) != len(properties):
                    raise ValueError("Truncated or malformed ASCII PLY vertices")
                rows.append([float(row[names.index(key)]) for key in ("x", "y", "z")])
            return np.asarray(rows, dtype=np.float64)
        if format_name in {"binary_little_endian", "binary_big_endian"}:
            endian = "<" if format_name == "binary_little_endian" else ">"
            dtype = np.dtype([(name, endian + kind) for name, kind in properties])
            raw = np.fromfile(stream, dtype=dtype, count=count)
            if len(raw) != count:
                raise ValueError("Truncated binary PLY vertices")
            return np.column_stack([raw[key] for key in ("x", "y", "z")])
        raise ValueError("Unsupported PLY encoding")


def load_points(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        points = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "x" not in data:
                raise ValueError("NPZ input must contain an 'x' coordinate array")
            points = data["x"].copy()
    elif path.suffix.lower() == ".ply":
        points = _read_ply(path)
    else:
        points = np.loadtxt(path, ndmin=2)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("Expected at least three XYZ columns")
    return validate_points(points[:, :3])


def unit_normals(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not np.isfinite(vectors).all():
        raise ValueError("Expected finite N x 3 vectors")
    # Scaling avoids overflow/underflow when forming squared lengths.
    largest = np.max(np.abs(vectors), axis=1)
    normals = np.zeros_like(vectors)
    valid = largest > 0
    scaled = vectors[valid] / largest[valid, None]
    normals[valid] = scaled / np.linalg.norm(scaled, axis=1)[:, None]
    return normals, int((~valid).sum())


def write_oriented_ply(path, points, normals):
    points = validate_points(points)
    normals = np.asarray(normals, dtype=np.float64)
    if normals.shape != points.shape or not np.isfinite(normals).all():
        raise ValueError("Normals must match the finite coordinate array")
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n" +
              "".join(f"property double {name}\n" for name in ("x", "y", "z", "nx", "ny", "nz")) +
              "end_header\n")
    with Path(path).open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(np.column_stack([points, normals]).astype("<f8").tobytes())

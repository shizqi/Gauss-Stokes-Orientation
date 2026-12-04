"""Generate a deterministic Fibonacci sphere containing coordinates only."""
import argparse
from pathlib import Path
import numpy as np


def sphere(count):
    if count < 2:
        raise ValueError("Use at least two points")
    i = np.arange(count, dtype=float)
    z = 1 - 2 * (i + .5) / count
    angle = i * (np.pi * (3 - np.sqrt(5)))
    radius = np.sqrt(1 - z * z)
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle), z])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("sphere.xyz"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new filename")
    points = sphere(args.points)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, points, fmt="%.17g")
    print(f"Saved {len(points)} coordinate rows to {args.output}")

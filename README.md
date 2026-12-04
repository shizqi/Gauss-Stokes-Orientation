# Gauss-Stokes point-cloud orientation

A matrix-free CUDA implementation of Gauss-Stokes surface orientation from
unorganized point coordinates. It estimates oriented normal vectors using
regularized Gauss/Stokes equations and a local graph penalty. Input normals,
mesh connectivity and reference geometry are not used by the solver.

Companion manuscript: **A Gauss-Stokes boundary integral framework for consistent
surface orientation**, Zuoqiang Shi.

[中文说明](README.zh-CN.md) · [Parameters and numerical method](docs/PARAMETERS.md) ·
[Reconstruction](docs/RECONSTRUCTION.md) · [Provenance](docs/PROVENANCE.md) ·
[Validation](docs/VALIDATION.md)

## Installation

GPU solving requires **Linux (or Linux inside WSL2), an NVIDIA GPU, a compatible
CUDA installation, and Python 3.10 or later**. The grouped tree backend also
requires `g++` with C++14 support. The release GPU checks use Python 3.12,
CuPy 13.3, NumPy 1.26 and SciPy 1.15. Native Windows GPU solving is not supported;
CPU input checks, configuration and help can run on Windows.

From this repository directory, with a working CUDA 12 installation:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[cuda12]'
```

On Ubuntu, install `g++` if it is missing (`sudo apt-get install g++`).
If a compatible CuPy installation already exists, install with
`python -m pip install .`. Install only one CuPy distribution in an environment.
CUDA and NVIDIA drivers are installed separately; the Python package does not
install a driver. See the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html)
for matching the CUDA toolkit and driver to CuPy.

The first solve compiles bundled CUDA kernels and a small C++ tree builder.
It can therefore take longer than later solves. Build products go to
`~/.cache/gauss-stokes`, or the directory selected by `GAUSS_STOKES_CACHE_DIR`.
An existing `CUPY_CACHE_DIR` setting is respected. The installed source tree
does not need to be writable.

## Quick start

The bundled sphere contains only 256 XYZ coordinates and needs no download:

```bash
gs-orient examples/sphere.xyz --check-input
gs-orient examples/sphere.xyz --output results/sphere
```

`python -m gauss_stokes` is equivalent to `gs-orient`.
Inspect `results/sphere.ply` in a point-cloud viewer, or use it as input to
[surface reconstruction](docs/RECONSTRUCTION.md).

For your own point cloud:

```bash
gs-orient cloud.ply --output results/cloud --profile fast
gs-orient cloud.ply --output results/cloud_strict --profile strict
gs-orient cloud.ply --output results/cloud_noise025 --profile noise025
gs-orient --profile fast --print-config
```

The default `fast` profile uses **Jacobi preconditioning, `atol=btol=1e-4`,
and at most 100 total LSQR iterations**, including residual corrections.
The physical/graph parameters are `c=0.03`, `k=4`, `beta=1.5888351932166398`.
The selected implementation retains grouped tree interaction reuse.
`strict` allows 4000 total iterations with `atol=btol=2e-6`.
Neither profile guarantees convergence or accurate orientation for every cloud.

`noise025` and `noise05` are explicit presets selected for pure positional noise
at 0.25% and 0.5% of the clean bounding-box diagonal, respectively. They both use
`k=16`, with `beta=30` and `beta=173.20508075688772`. They are not noise estimators
and should not be applied automatically to mixed perturbations or raw scans.

JSON files in `configs/` record all settings. Precedence is: selected profile,
then JSON configuration, then explicit command-line options:

```bash
gs-orient cloud.npy --output results/custom --config configs/fast.json --beta 10 --k 8
```

All point rows are used in their original order; the tool never subsamples or
silently deduplicates input. `k` is restricted to 1–16 in this public interface.

## Input and output

Input formats: PLY (ASCII or binary, vertices first), NPY, NPZ with an `x` array,
or whitespace-delimited XYZ/text. Only the first three columns of array/text
inputs, or named PLY properties `x,y,z`, are read. Extra normal columns and
faces are ignored. At least two finite, nondegenerate points are required.

The output prefix gets three appended suffixes:

| File | Contents |
| --- | --- |
| `.ply` | Original coordinates and oriented unit normals `nx,ny,nz`; binary little endian, double precision |
| `.npz` | `x`, `normals`, physical-scale solution `q`, and normalized-coordinate solution `q_internal` |
| `.json` | Resolved settings, iterations, convergence status, recomputed residuals, timing, source hashes and runtime versions |

Files are not overwritten unless `--overwrite` is given. The input file is
protected even with that option. A JSON record is written last after the data
files are installed. Check **`converged`** before treating an iterate as a solved
least-squares system: reaching 100 iterations is not a convergence certificate.
Finite unconverged results are saved with a warning, enabling quality assessment
or downstream reconstruction. Zero normals, if any, are recorded as
`invalid_normals` and require inspection.

Use `--require-converged` for automated pipelines: it saves an unconverged result
and then returns exit code 2. Exit code 1 indicates an input/runtime error;
otherwise the command returns 0. Progress output is optional (`--progress 10`).

## Python API

```python
import numpy as np
from gauss_stokes import SolverConfig, orient

points = np.load("cloud.npy")[:, :3]
config = SolverConfig.from_profile("fast")
result = orient(points, config)
print(result.info["converged"], result.info["iterations"])
result.save("results/cloud")
```

The public API is `gauss_stokes`. `gs_gpu` contains the preserved internal
implementation and its historical low-level defaults; use `SolverConfig`
to obtain the release settings.

## Tests

```bash
python -m pip install '.[dev]'
python -m pytest -m 'not gpu'
GS_RUN_GPU_TESTS=1 python -m pytest
python -m build
```

GPU tests check the algebraic transpose, block preconditioner, agreement with
the preserved Jacobi solver, iteration budget, direct/tree agreement and a
synthetic sphere. CUDA tests are opt-in; a requested GPU run fails if CUDA is
unavailable. GitHub Actions runs CPU tests and package builds on Linux.

The optional `--preconditioner block-jacobi` is experimental and is not the
selected full-model configuration. `--backend direct` is a quadratic-work
reference implementation for small inputs. For memory/list-budget errors and
the meaning of reported times, see [Parameters](docs/PARAMETERS.md).

## License and citation

Original project code and documentation are provided under the [MIT license](LICENSE).
The adapted LSQR implementation retains its BSD-style license from the Systems
Optimization Laboratory; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The combined distribution is described by `MIT AND BSD-3-Clause` in package
metadata. NumPy, SciPy, CuPy and any reconstruction software have their own
licenses and are not bundled in this source repository.

Citation metadata is in [CITATION.cff](CITATION.cff). This package contains the
orientation software, synthetic example and documentation; benchmark datasets,
baseline implementations and manuscript submission files are separate.

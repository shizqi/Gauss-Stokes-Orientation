# Release validation — 2026-12-04

This record covers the packaged software and a small synthetic example. It is
not a rerun of the full dataset study or a performance benchmark.

## Installed-package tests

| Environment | Result |
| --- | --- |
| Windows, Python 3.12.14, without CuPy | 43 CPU tests passed; 2 Linux C++ tests skipped; 7 GPU tests deselected |
| Linux, Python 3.12.3, NVIDIA GeForce RTX 5090 | All 52 tests passed, including C++ and GPU tests; pytest reported 31.04 seconds |

GPU environment: NumPy 1.26.4, SciPy 1.15.2, CuPy 13.3.0, CUDA runtime 12.9,
NVIDIA driver 570.172.08, and g++ 13.3.0. The wheel was installed into a separate
directory, and tests ran against that installation with separate compilation
caches. The existing experiment environment and results were not changed.

The numerical tests include:

- Explicit matrix/adjoint checks for direct and grouped-tree operators in float32 and float64.
- 3×3 Gram-block whitening and the corresponding preconditioned transpose.
- Equivalence of the retained Jacobi solver paths and agreement with explicit least-squares solutions under a change of variables.
- Direct/tree agreement when far-field approximation is disabled.
- A synthetic sphere's outward orientation, unit normals, scale/translation behavior and output files.
- Total iteration-budget enforcement and truthful nonconvergence reporting.

Input/output tests cover ASCII and both binary PLY byte orders, extra normal
columns, ignored faces, truncated input, invalid coordinates, output order,
overwrite protection, and invalidation of an old completion record on an
interrupted overwrite. CPU tests also check profile validation, CLI precedence,
help without CUDA and the user-writable tree cache.

## CLI smoke tests

The installed program ran all four presets on the bundled 256-point sphere.
Every run produced PLY, NPZ and JSON files with zero invalid normals.

| Profile | Iterations | Converged |
| --- | ---: | --- |
| fast | 5 | true |
| strict | 8 | true |
| noise025 | 8 | true |
| noise05 | 9 | true |

The sphere is noiseless; these runs verify configuration and executable paths,
not the effectiveness of noise tuning. Real point clouds can reach the iteration
limit without satisfying the convergence criterion.

## Packaging checks

The source distribution and wheel build successfully. The wheel contains both
CUDA source files, the C++ tree source, and the original/third-party license
texts. Numerical sources match the frozen study sources except for the documented
cache and bundled-kernel path changes. Every installed source hash recorded by
the final GPU run is checked against the delivered source.

The release archive is checked for accidental credentials, server identifiers,
private filesystem paths, binaries, caches, large data and manuscript files.
The top-level source manifest records SHA-256 hashes for the delivered files.

## External reconstruction

PoissonRecon 18.76 successfully read the exported double-precision PLY and
reconstructed the sphere with `--parallel 2` (serial) at both depth 6 and depth 10.
Both meshes contained 4,026 vertices and 8,048 faces, with finite coordinates.
The runs took about 0.78 and 1.80 seconds respectively. These are compatibility
checks, not benchmark comparisons.

The initial parallel-mode attempts exceeded limits of 360 seconds at depth 10
and 60 seconds at depth 6. Inspection showed that this build rejects `--threads`
and initializes its thread count from hardware concurrency. The documented
command was corrected to use its supported serial mode. These initial attempts
are not counted as successful runs; no change was made to the numerical GS
implementation or existing experiment results.

PoissonRecon is external software and is not included in the passing GS test
count. Structured results and installed-source hashes are in
[validation.json](validation.json).

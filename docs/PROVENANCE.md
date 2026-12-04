# Source provenance

This release packages the grouped-reuse GS implementation used in the
2026-12-04 accelerated full-model study. The selected configuration is Jacobi
preconditioning, atol=btol=1e-4, a total cap of 100 iterations, and up to eight
residual correction phases. The public wrapper calls the same
`ExperimentalGS` implementation that ran that study; the class name also
accommodates an optional block-Jacobi branch.

The computational sources were verified against the study's recorded SHA-256
hashes after normalizing CRLF to LF. The per-file reference hashes and exact
packaging changes are recorded in [upstream-source.json](upstream-source.json).

Changes to the preserved computational files are limited to:

- Routing CuPy and tree-builder compilation caches to a user-writable directory.
- Finding `kernels.cu` next to the installed preconditioner module.

The LSQR recurrences, stopping logic, kernel formulae, graph construction,
tree partition, Jacobi scaling, and block preconditioner arithmetic are retained.
The old command-line driver, old file readers and provenance wrapper are replaced
by the `gauss_stokes` public package. It adds validated profiles, coordinate-only
input, original-order export, source/runtime identifiers and overwrite checks.
Export uses double-precision PLY properties to retain input coordinate precision.
The adaptive-width experiment and unfinished per-query tree-walk experiment are
outside this release.

The repository contains no experiment controller, credentials, server-specific
paths, manuscript sources or benchmark geometry. It supplies a deterministic
synthetic sphere so that installation can be exercised without external data.
Full dataset reproduction additionally requires the original datasets and
evaluation protocol; this software package by itself is not a dataset archive.

Package source hashes are recorded in each run's JSON. GPU floating-point
reductions, hardware and dependency versions may lead to small numerical
differences across systems. The tests use numerical tolerances rather than
requiring bit-for-bit agreement.

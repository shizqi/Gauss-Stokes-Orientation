# Parameters and numerical method

The solver minimizes a regularized least-squares system made from four
Gauss/Stokes equations per sample and three graph-difference equations per
undirected neighbor edge. It estimates a vector-valued solution `q`; unit normals
are obtained by normalizing its rows. Coordinates are centered at the bounding-box
midpoint and divided by half the largest coordinate extent before solving.
The returned `q` restores squared-length units; `q_internal` retains normalized
units. Original point coordinates and row order are preserved on output.

## Solver settings

| Setting | Fast default | Meaning |
| --- | --- | --- |
| `c` | 0.03 | Kernel width factor: epsilon = c L N^(-1/4); L is RMS distance from the sample mean |
| `k` | 4 | k-nearest-neighbor graph size before symmetrization; public range 1–16; limited by N−1 internally |
| `beta` | 1.5888351932166398 | Graph strength; lambda = beta × trace(PᵀP) / trace(GᵀG) |
| `backend` | tree | Grouped dual-tree approximation; `direct` evaluates all interactions |
| `theta` | 0.25 | Accept far blocks if (radius_a + radius_b)/distance < theta |
| `leaf_size` | 32 | Target maximum number of points per leaf; depth cap can yield larger leaves |
| `max_depth` | 16 | Octree depth, valid range 1–20 |
| `max_pairs` | 64000000 | Cap on the total stored unordered near/far tree interaction blocks |
| `dtype` | float32 | Kernel arithmetic; float64 is available |
| `preconditioner` | jacobi | Right scaling from actual operator column norms |
| `atol`, `btol` | 1e-4 | LSQR tolerances, with explicitly recomputed residual checks |
| `max_iters` | 100 | Total Krylov iteration budget across all correction phases |
| `residual_corrections` | 8 | Maximum additional residual correction phases; does not multiply the iteration budget |

The graph has a symmetric edge union and Gaussian edge weights based on the
median neighbor-edge length. The tree backend uses first-order far-field Taylor
expansions and exactly the same interaction partition for its algebraic
transpose. The transpose is exact for this approximate discrete operator;
the tree operator itself approximates direct evaluation. This is a low-order
FMM-style implementation.

`none` disables right preconditioning. Experimental `block-jacobi` uses 3×3
diagonal Gram blocks, with a matching transpose for the right factor.
It changes the preconditioner, not the least-squares objective. It can cost more
to construct and is not guaranteed to reduce wall time or iteration counts.

## Convergence and quality

The JSON includes the original LSQR stop code, `lsqr_reported_converged`,
`true_residual_norm`, `true_preconditioned_normal_test`, recomputed stationarity
diagnostics, correction phases, and the combined `converged` flag. A solver
stop is accepted as converged only when its allowed LSQR stop code is accompanied
by a recomputed residual or normal-equation test. The operator norm scale in
these tests is an LSQR estimate, not a rigorous spectral-norm bound.

Convergence of the numerical least-squares problem is different from geometric
accuracy. Examine the resulting orientation and reconstructed surface, especially
for noise, very sparse sampling, thin gaps, open surfaces and strongly nonuniform
data. Increased regularization can smooth small details. Neither a larger beta
nor the stricter profile is universally better.

## Resource and timing notes

`max_pairs` counts tree blocks, not the number of point interactions or bytes.
Increasing this limit permits larger lists and does not preallocate the full
limit, but actual memory use can grow substantially. If the budget is exceeded,
inspect available host/GPU memory before raising it. Increasing `theta` can
reduce work with a loss of approximation accuracy. Larger leaves may reduce
block-list size while increasing direct near-field work. No change is made
automatically on failure.

The direct backend has quadratic arithmetic and is intended for small reference
tests. GPU out-of-memory errors require reducing workload or changing the
configuration; this package does not silently drop points.

`setup_seconds` and `solve_seconds` come from the numerical core;
`core_setup_plus_solve_seconds` is their sum. `orientation_wall_seconds` also
covers normalization, imports, transfer and normal extraction (but excludes
provenance collection and output writing). `load_seconds` measures file parsing
in the CLI. The first process may include CUDA initialization and JIT compilation.
These timings are not automatically comparable to warmed-up benchmark timings.
The memory-pool fields describe CuPy allocations at measurement time, not a
sampled peak GPU-memory measurement.

If all graph distances vanish, remove duplicate samples in your own preprocessing
and retain the mapping if downstream row correspondence matters. The solver
reports the problem rather than silently changing the input.

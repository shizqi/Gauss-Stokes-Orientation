import numpy as np
import pytest
from gauss_stokes import SolverConfig, orient

pytestmark = pytest.mark.gpu


def cloud(n):
    points = np.random.default_rng(982033).normal(size=(n, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    points *= [1.7, 1., .4]
    return points


@pytest.mark.parametrize("backend,dtype", [("direct", "float64"), ("tree", "float64"),
                                          ("direct", "float32"), ("tree", "float32")])
def test_explicit_operator_adjoint_preconditioner_and_solve(cupy, backend, dtype):
    from gs_gpu.preconditioners import ExperimentalGS
    from gs_gpu import GaussStokesGPU
    cp = cupy
    n = 18 if backend == "direct" else 64
    settings = dict(k=4, c=.03, beta=1.5888351932166398, backend=backend,
                    theta=.5, leaf_size=4, dtype=dtype)
    p = ExperimentalGS(cloud(n), preconditioner="block-jacobi", **settings)
    columns = []
    for i in range(3 * n):
        basis = cp.zeros(3 * n, dtype=p.dtype)
        basis[i] = 1
        columns.append(cp.asnumpy(p.matvec(basis)))
    matrix = np.column_stack(columns).astype(float)
    right = np.zeros((3 * n, 3 * n))
    block_errors = []
    for i, row in enumerate(cp.asnumpy(p.block_inverse_lower).astype(float)):
        inverse_lower = np.array([[row[0], 0, 0], [row[1], row[2], 0], [row[3], row[4], row[5]]])
        right[3*i:3*i+3, 3*i:3*i+3] = inverse_lower.T
        gram = matrix[:, 3*i:3*i+3].T @ matrix[:, 3*i:3*i+3]
        block_errors.append(np.linalg.norm(inverse_lower @ gram @ inverse_lower.T - np.eye(3)))
    rng = np.random.default_rng(111)
    u, v = rng.normal(size=3*n), rng.normal(size=p.shape[0])
    forward = cp.asnumpy(p.matvec(p.apply_right(cp.asarray(u, dtype=p.dtype))))
    adjoint = cp.asnumpy(p.apply_right(p.rmatvec(cp.asarray(v, dtype=p.dtype)), adjoint=True))
    bound = 2e-10 if dtype == "float64" else 8e-5
    assert max(block_errors) < bound
    assert abs(forward @ v - u @ adjoint) / (np.linalg.norm(forward) * np.linalg.norm(v)) < bound
    assert np.linalg.norm(forward - matrix @ right @ u) / np.linalg.norm(matrix @ right @ u) < bound
    rhs = np.zeros(p.shape[0])
    rhs[:4*n].reshape(n, 4)[:, 0] = .5
    exact = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    transformed = right @ np.linalg.lstsq(matrix @ right, rhs, rcond=None)[0]
    assert np.linalg.norm(exact - transformed) / np.linalg.norm(exact) < 2e-8
    if backend == "tree":
        assert p.info["far_blocks"] > 0
    for preconditioner in ("none", "jacobi", "block-jacobi"):
        problem = ExperimentalGS(cloud(n), preconditioner=preconditioner, **settings)
        q, info = problem.solve(atol=1e-4, btol=1e-4, iter_lim=100, progress=0, residual_corrections=8)
        assert np.isfinite(q).all() and info["iterations"] <= 100
        residual = cp.asnumpy(problem.matvec(cp.asarray(q.ravel()))) - rhs
        np.testing.assert_allclose(np.linalg.norm(residual), info["true_residual_norm"], rtol=1e-5, atol=1e-12)
        if preconditioner == "jacobi":
            original = GaussStokesGPU(cloud(n), preconditioner="jacobi", **settings)
            expected, reference = original.solve(atol=1e-4, btol=1e-4, iter_lim=100, progress=0, residual_corrections=8)
            assert np.linalg.norm(q - expected) / np.linalg.norm(expected) < (1e-8 if dtype == "float64" else 1e-3)
            assert info["iterations"] == reference["iterations"]


def test_dense_direct_matches_tree_without_far_approximation(cupy):
    from gs_gpu.preconditioners import ExperimentalGS
    cp = cupy
    settings = dict(k=4, c=.03, beta=1.5, dtype="float64", preconditioner="jacobi")
    direct = ExperimentalGS(cloud(32), backend="direct", **settings)
    tree = ExperimentalGS(cloud(32), backend="tree", theta=0, leaf_size=4, **settings)
    u = cp.asarray(np.random.default_rng(77).normal(size=96))
    np.testing.assert_allclose(cp.asnumpy(tree.matvec(u)), cp.asnumpy(direct.matvec(u)), rtol=1e-11, atol=1e-11)


def test_public_api_sphere_outputs_and_scaling(cupy, tmp_path):
    n = 256
    i = np.arange(n, dtype=float)
    z = 1 - 2*(i + .5)/n
    angle = i * (np.pi * (3 - np.sqrt(5)))
    radius = np.sqrt(1 - z*z)
    points = np.column_stack([radius*np.cos(angle), radius*np.sin(angle), z])
    result = orient(points, SolverConfig())
    assert result.info["iterations"] <= 100 and result.info["invalid_normals"] == 0
    assert (np.einsum("ij,ij->i", result.normals, points) > 0).mean() > .99
    np.testing.assert_allclose(np.linalg.norm(result.normals, axis=1), 1., atol=1e-12)
    scaled = orient(points*3 + [2, -5, 7], SolverConfig())
    np.testing.assert_allclose(scaled.normals, result.normals, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(scaled.q, result.q*9, rtol=1e-3, atol=1e-6)
    result.save(tmp_path / "sphere")
    assert (tmp_path / "sphere.json").exists()


def test_unconverged_iteration_cap_reported(cupy):
    result = orient(cloud(64), SolverConfig(max_iters=1, atol=0, btol=0))
    assert result.info["iterations"] == 1 and result.info["converged"] is False

"""Spec §9 items 2, 3, 7: symplecticity of the mean maps and covariance consistency.

Jacobians are computed in float64 by central finite differences of numpy re-implementations
of the mean maps; the numpy references are themselves checked against the fp32 MLX ops.
The fp32 MLX maps are additionally checked through MLX autodiff (fp32 tolerance).
"""
import numpy as np
import pytest
import mlx.core as mx

from phase_encoder import ops
from phase_encoder.state import State
from test_constraint import make_state, to64

N, M = 5, 10
HBAR = 1.0


# ---------------------------------------------------------------------------
# float64 numpy references (single token: vectors of shape (n,))
# ---------------------------------------------------------------------------

def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def np_wide_grad(x, K, g, be):
    return K.T @ (g * sig(K @ x + be))


def np_kick(a, b, K, g, be):
    return a, b + np_wide_grad(a, K, g, be)


def np_drift(a, b, K, g, be):
    return a + np_wide_grad(b, K, g, be), b


def np_mix(a, b, Q):
    return Q @ a, Q @ b


def np_squeeze(a, b, r):
    return np.exp(r) * a, np.exp(-r) * b


def np_mode_kick(a, b, k, g, be):
    return a, b + g * k * sig(k * a + be)


def np_mode_drift(a, b, k, g, be):
    return a + g * k * sig(k * b + be), b


def np_cayley(Araw):
    A = Araw - Araw.T
    eye = np.eye(A.shape[0])
    return (eye - A) @ np.linalg.inv(eye + A)


def as_vec(f, n):
    def F(z):
        a, b = f(z[:n], z[n:])
        return np.concatenate([a, b])
    return F


def fd_jacobian(F, z, h=1e-6):
    cols = []
    for i in range(z.size):
        e = np.zeros_like(z)
        e[i] = h
        cols.append((F(z + e) - F(z - e)) / (2 * h))
    return np.stack(cols, axis=1)


def omega(n):
    I, Z = np.eye(n), np.zeros((n, n))
    return np.block([[Z, I], [-I, Z]])


def assert_symplectic(J, n, tol):
    Om = omega(n)
    err = np.abs(J.T @ Om @ J - Om).max()
    assert err < tol * max(1.0, np.abs(J).max() ** 2), f"J^T Omega J != Omega, err {err:.2e}"


def dense_cov(sa, c, sb):
    n = sa.size
    S = np.zeros((2 * n, 2 * n))
    i = np.arange(n)
    S[i, i] = sa
    S[n + i, n + i] = sb
    S[i, n + i] = c
    S[n + i, i] = c
    return S


def project(S):
    n = S.shape[0] // 2
    i = np.arange(n)
    return S[i, i], S[i, n + i], S[n + i, n + i]


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def setup(seed):
    rng = np.random.default_rng(seed)
    st = make_state(rng, (N,), HBAR, c_scale=1.0, on_bound_frac=0.3)
    K = rng.normal(size=(M, N)) / np.sqrt(N)
    g = rng.uniform(-1, 1, size=M) * 2
    be = rng.normal(size=M)
    K2 = rng.normal(size=(M, N)) / np.sqrt(N)
    g2 = rng.uniform(-1, 1, size=M) * 2
    be2 = rng.normal(size=M)
    Q1 = np_cayley(rng.normal(size=(N, N)) * 0.7)  # float64-orthogonal reference
    Q2 = np_cayley(rng.normal(size=(N, N)) * 0.7)
    r = rng.uniform(-1, 1, size=N)
    k = rng.normal(size=N) * 1.5
    kg = rng.normal(size=N)
    kb = rng.normal(size=N)
    return rng, st, dict(K=K, g=g, be=be, K2=K2, g2=g2, be2=be2, Q1=Q1, Q2=Q2, r=r,
                         k=k, kg=kg, kb=kb)


def f32(x):
    return mx.array(np.asarray(x, dtype=np.float32))


def mlx_ops(p, cov_mode="exact"):
    """(name, mlx op on State, numpy mean map) for every map under test."""
    K, g, be = f32(p["K"]), f32(p["g"]), f32(p["be"])
    K2, g2, be2 = f32(p["K2"]), f32(p["g2"]), f32(p["be2"])
    Q1, Q2, r = f32(p["Q1"]), f32(p["Q2"]), f32(p["r"])
    k, kg, kb = f32(p["k"]), f32(p["kg"]), f32(p["kb"])
    return {
        "mix": (lambda s: ops.mix(s, Q1), lambda a, b: np_mix(a, b, p["Q1"])),
        "squeeze": (lambda s: ops.squeeze(s, r), lambda a, b: np_squeeze(a, b, p["r"])),
        "wide_kick": (lambda s: ops.wide_kick(s, K, g, be, cov_mode=cov_mode),
                      lambda a, b: np_kick(a, b, p["K"], p["g"], p["be"])),
        "wide_drift": (lambda s: ops.wide_drift(s, K2, g2, be2, cov_mode=cov_mode),
                       lambda a, b: np_drift(a, b, p["K2"], p["g2"], p["be2"])),
        "mode_kick": (lambda s: ops.mode_kick(s, k, kg, kb),
                      lambda a, b: np_mode_kick(a, b, p["k"], p["kg"], p["kb"])),
        "mode_drift": (lambda s: ops.mode_drift(s, k, kg, kb),
                       lambda a, b: np_mode_drift(a, b, p["k"], p["kg"], p["kb"])),
    }


def np_block_b(a, b, p):
    a, b = np_mix(a, b, p["Q1"])
    a, b = np_squeeze(a, b, p["r"])
    a, b = np_kick(a, b, p["K"], p["g"], p["be"])
    a, b = np_mix(a, b, p["Q2"])
    return np_drift(a, b, p["K2"], p["g2"], p["be2"])


def mlx_block_b_means(a, b, p):
    s = State(a, b, mx.ones_like(a), mx.zeros_like(a), mx.ones_like(a))
    s = ops.mix(s, f32(p["Q1"]))
    s = ops.squeeze(s, f32(p["r"]))
    s = ops.wide_kick(s, f32(p["K"]), f32(p["g"]), f32(p["be"]), cov_mode="diag")
    s = ops.mix(s, f32(p["Q2"]))
    s = ops.wide_drift(s, f32(p["K2"]), f32(p["g2"]), f32(p["be2"]), cov_mode="diag")
    return s.a, s.b


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

SEEDS = [0, 1, 2]
MAPS = ["mix", "squeeze", "wide_kick", "wide_drift", "mode_kick", "mode_drift"]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", MAPS)
def test_reference_matches_mlx(seed, name):
    _, st, p = setup(seed)
    op, ref = mlx_ops(p)[name]
    a, b = to64(st)[:2]
    out = op(st)
    ra, rb = ref(a, b)
    np.testing.assert_allclose(np.array(out.a), ra, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(out.b), rb, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", MAPS + ["block_b"])
def test_mean_map_symplectic_float64(seed, name):
    _, st, p = setup(seed)
    a, b = to64(st)[:2]
    if name == "block_b":
        F = as_vec(lambda a, b: np_block_b(a, b, p), N)
    else:
        F = as_vec(mlx_ops(p)[name][1], N)
    J = fd_jacobian(F, np.concatenate([a, b]))
    assert_symplectic(J, N, tol=1e-8)


def test_block_b_reference_matches_mlx():
    _, st, p = setup(3)
    a, b = to64(st)[:2]
    oa, ob = mlx_block_b_means(st.a, st.b, p)
    ra, rb = np_block_b(a, b, p)
    np.testing.assert_allclose(np.array(oa), ra, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(ob), rb, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", ["wide_kick", "wide_drift", "block_b"])
def test_mean_map_symplectic_mlx_autodiff(seed, name):
    """Jacobian of the actual fp32 MLX map via autodiff; fp32 tolerance."""
    _, st, p = setup(seed)
    if name == "block_b":
        f = lambda a, b: mlx_block_b_means(a, b, p)
    else:
        op = mlx_ops(p, cov_mode="diag")[name][0]

        def f(a, b):
            s = op(State(a, b, mx.ones_like(a), mx.zeros_like(a), mx.ones_like(a)))
            return s.a, s.b

    def F(z):
        a, b = f(z[:N], z[N:])
        return mx.concatenate([a, b])

    z = mx.concatenate([st.a, st.b])
    rows = []
    for i in range(2 * N):
        e = mx.zeros((2 * N,)).at[i].add(1.0)
        _, (row,) = mx.vjp(F, [z], [e])
        rows.append(np.array(row, dtype=np.float64))
    J = np.stack(rows, axis=0)
    assert_symplectic(J, N, tol=1e-5)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", MAPS)
def test_covariance_consistency(seed, name):
    """Op covariance (exact mode) == per-mode blocks of J Sigma J^T, J the true Jacobian."""
    _, st, p = setup(seed)
    op, ref = mlx_ops(p, cov_mode="exact")[name]
    a, b, sa, c, sb = to64(st)
    J = fd_jacobian(as_vec(ref, N), np.concatenate([a, b]))
    S1 = J @ dense_cov(sa, c, sb) @ J.T
    want = project(S1)
    out = to64(op(st))
    scale = np.abs(S1).max()
    for got, exp, nm in zip(out[2:], want, ["sa", "c", "sb"]):
        np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5 * scale, err_msg=nm)


def test_cayley_orthogonal_and_identity():
    rng = np.random.default_rng(0)
    for n in (1, 4, 16):
        A = rng.normal(size=(n, n))
        Q = np.array(ops.cayley(f32(A)), dtype=np.float64)
        np.testing.assert_allclose(Q @ Q.T, np.eye(n), atol=1e-5)
        np.testing.assert_allclose(Q, np_cayley(A), atol=1e-5)
        assert np.linalg.det(Q) > 0
    Q0 = np.array(ops.cayley(mx.zeros((6, 6))))
    np.testing.assert_array_equal(Q0, np.eye(6, dtype=np.float32))
    Qb = ops.cayley(mx.array(rng.normal(size=(3, 5, 5)), dtype=mx.float32))
    assert Qb.shape == (3, 5, 5)


def test_cayley_gradient():
    """The custom VJP for the CPU inverse matches float64 finite differences."""
    rng = np.random.default_rng(1)
    n = 5
    A0 = rng.normal(size=(n, n)) * 0.5
    W = rng.normal(size=(n, n))

    def np_loss(Araw):
        Q = np_cayley(Araw)
        return np.sum(Q * W) + np.sum(Q ** 3)

    g = np.array(mx.grad(lambda A: mx.sum(ops.cayley(A) * f32(W)) + mx.sum(ops.cayley(A) ** 3))
                 (f32(A0)), dtype=np.float64)
    h = 1e-6
    fd = np.zeros_like(A0)
    for i in range(n):
        for j in range(n):
            E = np.zeros_like(A0)
            E[i, j] = h
            fd[i, j] = (np_loss(A0 + E) - np_loss(A0 - E)) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-4)

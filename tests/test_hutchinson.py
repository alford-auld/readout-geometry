"""Spec §9 items 7 (hessian_diag), 8 (Hutchinson) and 9 (mode equivalence).

Note on the spec's "relative error < 1% at P = 4096": for Rademacher probes,
    Var[(w_j)^2] = 2 * ((sum_k x_k^2)^2 - sum_k x_k^4),   x_k = A_jk sqrt(s_k),
so a single probe has relative std up to sqrt(2) and the mean over P = 4096 probes has a
per-mode relative standard error of up to sqrt(2/4096) ~ 2.2%. A 1% per-mode bound at
P = 4096 therefore fails for roughly half the modes of a generic A by statistics alone, not
because of a bug. We test instead (a) at P = 4096: every mode within 5 theoretical standard
errors, and the standardized errors have unit spread; (b) at P = 2^20 (SE <= 0.14%): every
mode within 1% relative error. Modes with negligible leakage (u_j <= 1e-6 * max u) are
checked with an absolute tolerance of 1e-6 * max u instead of a relative one; a mode whose K
column is exactly zero must give u_hat_j == 0 exactly.
"""
import numpy as np
import pytest
import mlx.core as mx

from phase_encoder import ops
from test_constraint import EPS32, assert_valid, make_state, to64, wide_params

N, M = 6, 12


def np_sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def np_hessian(K, d):
    """(..., n, n) float64 materialized A = K^T diag(d) K."""
    return np.einsum("li,...l,lj->...ij", K, d, K)


def setup(seed, batch=(4, 8), n=N, m=M):
    rng = np.random.default_rng(seed)
    K, g, be = wide_params(rng, n, m, batch)
    a = mx.array(rng.normal(size=batch + (n,)), dtype=mx.float32)
    s = mx.array(np.exp(rng.normal(size=batch + (n,))), dtype=mx.float32)
    return rng, K, g, be, a, s


def f64(x):
    return np.array(x).astype(np.float64)


def test_potential_grad_and_hessian_vs_finite_differences():
    rng, K, g, be, a, _ = setup(0, batch=())
    K64, g64, be64, a64 = f64(K), f64(g), f64(be), f64(a)

    def phi(x):
        z = K64 @ x + be64
        return np.sum(g64 * np.logaddexp(0.0, z))

    grad, d = ops.wide_potential_grad(a, K, g, be)
    h = 1e-5
    E = np.eye(N) * h
    fd_grad = np.array([(phi(a64 + e) - phi(a64 - e)) / (2 * h) for e in E])
    np.testing.assert_allclose(f64(grad), fd_grad, rtol=1e-5, atol=1e-5)
    grad64 = lambda x: K64.T @ (g64 * np_sig(K64 @ x + be64))
    fd_hess = np.stack([(grad64(a64 + e) - grad64(a64 - e)) / (2 * h) for e in E], axis=1)
    np.testing.assert_allclose(np_hessian(K64, f64(d)), fd_hess, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("n,m", [(5, 10), (6, 12), (128, 512)])
def test_hessian_diag_matches_materialized(n, m):
    rng, K, g, be, a, s = setup(1, batch=(3, 5), n=n, m=m)
    _, d = ops.wide_potential_grad(a, K, g, be)
    A = np_hessian(f64(K), f64(d))
    want = np.diagonal(A, axis1=-2, axis2=-1)
    scale = np.einsum("li,...l->...i", f64(K) ** 2, np.abs(f64(d)))
    np.testing.assert_array_less(np.abs(f64(ops.hessian_diag(K, d)) - want), 1e-6 * scale + 1e-12)


def test_exact_leakage_matches_numpy():
    rng, K, g, be, a, s = setup(2)
    _, d = ops.wide_potential_grad(a, K, g, be)
    A = np_hessian(f64(K), f64(d))
    want = np.einsum("...jk,...k->...j", A ** 2, f64(s))
    np.testing.assert_allclose(f64(ops.exact_leakage(K, d, s)), want, rtol=1e-5)


def test_explicit_probes_formula():
    rng, K, g, be, a, s = setup(3)
    _, d = ops.wide_potential_grad(a, K, g, be)
    probes = rng.normal(size=(7,) + s.shape)
    A = np_hessian(f64(K), f64(d))
    w = np.einsum("...jk,p...k->p...j", A, probes * np.sqrt(f64(s)))
    want = np.mean(w ** 2, axis=0)
    got = ops.hutchinson_leakage(K, d, s, probes=mx.array(probes, dtype=mx.float32))
    np.testing.assert_allclose(f64(got), want, rtol=1e-5, atol=1e-7)


def test_random_probes_are_rademacher_and_keyed():
    rng, K, g, be, a, s = setup(4, batch=())
    # with K = I, d = 1: w = sqrt(s) * z, so w^2 = s exactly for every Rademacher draw
    eye = mx.eye(N)
    one = mx.ones((N,))
    for seed in range(5):
        u1 = ops.hutchinson_leakage(eye, one, s, 1, key=mx.random.key(seed))
        np.testing.assert_allclose(f64(u1), f64(s), rtol=1e-6)
    _, d = ops.wide_potential_grad(a, K, g, be)
    k = mx.random.key(3)
    np.testing.assert_array_equal(np.array(ops.hutchinson_leakage(K, d, s, 4, key=k)),
                                  np.array(ops.hutchinson_leakage(K, d, s, 4, key=k)))
    assert not np.array_equal(np.array(ops.hutchinson_leakage(K, d, s, 4, key=k)),
                              np.array(ops.hutchinson_leakage(K, d, s, 4,
                                                              key=mx.random.key(4))))


def _rademacher_se(K, d, s, P):
    A = np_hessian(f64(K), f64(d))
    x2 = A ** 2 * f64(s)[..., None, :]                  # x_jk^2 = A_jk^2 s_k
    u = x2.sum(-1)
    var1 = 2.0 * (u ** 2 - (x2 ** 2).sum(-1))
    return u, np.sqrt(np.maximum(var1, 0.0) / P)


def test_hutchinson_unbiased_p4096():
    rng, K, g, be, a, s = setup(5, batch=(16, 4))
    _, d = ops.wide_potential_grad(a, K, g, be)
    P = 4096
    u, se = _rademacher_se(K, d, s, P)
    uh = f64(ops.hutchinson_leakage(K, d, s, P, key=mx.random.key(0)))
    tiny = u <= 1e-6 * u.max()
    assert not tiny.any()  # generic K: no negligible modes here (see zero-column test)
    z = (uh - u) / se
    assert np.all(np.abs(z) < 5.0), f"max |z| = {np.abs(z).max():.2f}"
    assert 0.8 < z.std() < 1.2 and abs(z.mean()) < 0.2   # 64*6 = 384 modes
    # the per-mode relative SE at P = 4096 really is ~2%, so 1% cannot be a per-mode bound
    assert np.median(se / u) > 0.01


def test_hutchinson_1pct_at_large_p():
    rng, K, g, be, a, s = setup(6, batch=(4,))
    _, d = ops.wide_potential_grad(a, K, g, be)
    u = f64(ops.exact_leakage(K, d, s))
    uh = f64(ops.hutchinson_leakage(K, d, s, 2 ** 20, key=mx.random.key(1)))
    np.testing.assert_array_less(np.abs(uh / u - 1), 0.01)


def test_hutchinson_near_zero_modes():
    rng, K, g, be, a, s = setup(7, batch=(4,))
    Kz = np.array(K)
    Kz[:, 2] = 0.0                    # mode 2 decoupled: A_2k = 0 for all k -> u_2 = 0
    Kz[:, 4] *= 1e-4                  # mode 4 nearly decoupled: u_4 ~ 1e-8 * typical
    Kz = mx.array(Kz)
    _, d = ops.wide_potential_grad(a, Kz, g, be)
    u = f64(ops.exact_leakage(Kz, d, s))
    uh = f64(ops.hutchinson_leakage(Kz, d, s, 4096, key=mx.random.key(2)))
    assert np.all(uh[..., 2] == 0.0) and np.all(u[..., 2] == 0.0)
    tiny = u <= 1e-6 * u.max()
    assert tiny[..., 4].all()
    np.testing.assert_array_less(np.abs(uh - u)[tiny], 1e-6 * u.max())


@pytest.mark.parametrize("hbar", [1e-3, 1.0])
@pytest.mark.parametrize("op", ["kick", "drift"])
def test_floor_every_draw(hbar, op):
    """With the floor, the constraint holds for each single-probe draw and for adversarial
    probes (all-zero, and tiny-magnitude probes that make u_hat ~ 0)."""
    rng = np.random.default_rng(8)
    batch = (8, 16)
    st = make_state(rng, batch + (N,), hbar, c_scale=3.0, on_bound_frac=0.8)
    K, g, be = wide_params(rng, N, M, batch, gamma_scale=2.0)
    f = ops.wide_kick if op == "kick" else ops.wide_drift
    for seed in range(100):
        assert_valid(f(st, K, g, be, cov_mode="hutchinson", n_probes=1,
                       key=mx.random.key(seed)), hbar, st)
    adversarial = [mx.zeros((1,) + batch + (N,)),
                   1e-6 * mx.ones((2,) + batch + (N,)),
                   mx.array(rng.choice([-1.0, 1.0], size=(1,) + batch + (N,)) * 1e-3,
                            dtype=mx.float32)]
    diag = f(st, K, g, be, cov_mode="diag")
    for probes in adversarial:
        out = f(st, K, g, be, cov_mode="hutchinson", probes=probes)
        assert_valid(out, hbar, st)
    # zero probes -> floored leakage == diag mode exactly
    out = f(st, K, g, be, cov_mode="hutchinson", probes=adversarial[0])
    for x, y in zip(out, diag):
        np.testing.assert_array_equal(np.array(x), np.array(y))


@pytest.mark.parametrize("op", ["kick", "drift"])
def test_mode_equivalence(op):
    """hutchinson (P = 2^20) == exact up to 1% of the leakage u; diag <= exact."""
    rng = np.random.default_rng(9)
    batch = (4,)
    st = make_state(rng, batch + (N,), 1.0, c_scale=1.0)
    K, g, be = wide_params(rng, N, M, batch)
    f = ops.wide_kick if op == "kick" else ops.wide_drift
    ex = to64(f(st, K, g, be, cov_mode="exact"))
    hu = to64(f(st, K, g, be, cov_mode="hutchinson", n_probes=2 ** 20, key=mx.random.key(0)))
    dg = to64(f(st, K, g, be, cov_mode="diag"))
    # kick: leakage goes into sb (index 4) from x = a, s = sa; drift: into sa from b, sb
    grows, x, s = (4, st.a, st.sa) if op == "kick" else (2, st.b, st.sb)
    _, d = ops.wide_potential_grad(x, K, g, be)
    u = f64(ops.exact_leakage(K, d, s))
    for i in range(5):
        if i != grows:   # means, the untouched variance and c are identical across modes
            np.testing.assert_array_equal(hu[i], ex[i])
            np.testing.assert_array_equal(dg[i], ex[i])
    np.testing.assert_array_less(np.abs(hu[grows] - ex[grows]),
                                 0.01 * u + 8 * EPS32 * np.abs(ex[grows]))
    # diag never above exact: exact adds the off-diagonal sum_{k != j} A_jk^2 s_k >= 0
    assert np.all(dg[grows] <= ex[grows] + 4 * EPS32 * np.abs(ex[grows]))
    assert np.all(u >= f64(ops.hessian_diag(K, d)) ** 2 * f64(s) * (1 - 1e-5))

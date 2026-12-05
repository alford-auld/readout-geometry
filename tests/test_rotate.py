"""Per-mode phase rotation ops.rotate / ops.rotate_inverse: constraint preservation (on the bound,
large |c|, extreme sa/sb ratios), symplecticity of the mean map, covariance = J Sigma J^T,
the pi/2 swap, inverse round trip, composition, and fp32 accuracy of the variances."""
import numpy as np
import pytest
import mlx.core as mx

from phase_encoder import ops
from phase_encoder.state import State
from test_constraint import EPS32, HBARS, assert_valid, det64, make_state, to64
from test_symplectic import fd_jacobian, omega

BATCH, N = (4, 32), 6


def _theta(rng, shape, scale=np.pi):
    return mx.array(rng.uniform(-scale, scale, size=shape).astype(np.float32))


def extreme_state(rng, shape, hbar, max_rho=8.0, c_frac=0.0):
    """Squeezed states with sa/sb up to e^(4 max_rho), exactly on (or just above) the bound."""
    rho = rng.uniform(-max_rho, max_rho, size=shape)
    sa = hbar / 2 * np.exp(2 * rho)
    sb = hbar / 2 * np.exp(-2 * rho)
    c = c_frac * np.sqrt(sa * sb) * rng.uniform(-1, 1, size=shape)
    sa = sa + c * c / sb                               # D = hbar^2/4 exactly (in float64)
    sa32, sb32, c32 = (x.astype(np.float32) for x in (sa, sb, c))
    for _ in range(1000):
        bad = sa32.astype(np.float64) * sb32 - c32.astype(np.float64) ** 2 < hbar * hbar / 4
        if not bad.any():
            break
        sa32 = np.where(bad, np.nextafter(sa32, np.float32(np.inf)), sa32)
    a, b = (rng.normal(size=shape).astype(np.float32) for _ in range(2))
    return State(*(mx.array(x) for x in (a, b, sa32, c32, sb32)))


# ---------------------------------------------------------------------------
# constraint
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hbar", HBARS)
@pytest.mark.parametrize("c_scale", [0.0, 1.0, 30.0])
@pytest.mark.parametrize("theta_scale", [1e-3, 0.3, np.pi, 50.0])
def test_rotate_constraint(hbar, c_scale, theta_scale):
    rng = np.random.default_rng(0)
    st = make_state(rng, BATCH + (N,), hbar, c_scale=c_scale, on_bound_frac=0.5)
    out = ops.rotate(st, _theta(rng, BATCH + (N,), theta_scale))
    assert_valid(out, hbar, st)


@pytest.mark.parametrize("hbar", HBARS)
@pytest.mark.parametrize("c_frac", [0.0, 0.9, 0.999])
def test_rotate_constraint_extreme_ratio(hbar, c_frac):
    rng = np.random.default_rng(1)
    st = extreme_state(rng, BATCH + (N,), hbar, c_frac=c_frac)
    for th in (_theta(rng, BATCH + (N,)), _theta(rng, BATCH + (N,), 1e-4),
               mx.full(BATCH + (N,), np.pi / 2), mx.full(BATCH + (N,), np.pi / 4)):
        assert_valid(ops.rotate(st, th), hbar, st)


def test_rotate_constraint_iterated():
    """200 successive random rotations of on-bound states. Storing (sa, c, sb) in fp32 after each
    step costs ~eps32 * sa*sb in D per step (intrinsic: a float64 rotation rounded to fp32 each
    step drifts as much, about 30 eps32 * kappa_max here), so the tolerance uses the largest
    kappa = sa*sb / bound seen along the trajectory."""
    hbar = 1.0
    bound = hbar * hbar / 4
    rng = np.random.default_rng(2)
    st = make_state(rng, BATCH + (N,), hbar, c_scale=1.0, on_bound_frac=1.0)
    kmax = np.zeros(BATCH + (N,))
    for _ in range(200):
        st = ops.rotate(st, _theta(rng, BATCH + (N,)))
        _, _, sa, _, sb = to64(st)
        kmax = np.maximum(kmax, sa * sb / bound)
    rel = det64(st) / bound - 1.0
    assert np.min(rel + 1e-5 + 64 * EPS32 * kmax) >= 0
    assert np.all(np.array(st.sa) > 0) and np.all(np.array(st.sb) > 0)


def test_rotate_variances_accurate_extreme_ratio():
    """With c = 0 every variance is a sum of non-negative terms: fp32 entries agree with float64
    to a few ulps even at sa/sb ~ 1e13 and tiny angles (the half-angle form would lose sb)."""
    rng = np.random.default_rng(3)
    st = extreme_state(rng, BATCH + (N,), 1.0, max_rho=7.5)
    for scale in (1e-6, 1e-3, np.pi):
        th = _theta(rng, BATCH + (N,), scale)
        out = to64(ops.rotate(st, th))
        _, _, sa, c, sb = to64(st)
        t = np.array(th).astype(np.float64)
        C, S = np.cos(t), np.sin(t)
        np.testing.assert_allclose(out[2], C * C * sa + S * S * sb, rtol=1e-5)
        np.testing.assert_allclose(out[4], S * S * sa + C * C * sb, rtol=1e-5)


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def np_rotate(a, b, t):
    return np.cos(t) * a + np.sin(t) * b, -np.sin(t) * a + np.cos(t) * b


def test_rotate_matches_numpy_reference():
    rng = np.random.default_rng(4)
    st = make_state(rng, BATCH + (N,), 1.0)
    th = _theta(rng, BATCH + (N,))
    out = to64(ops.rotate(st, th))
    a, b = np_rotate(*to64(st)[:2], np.array(th).astype(np.float64))
    np.testing.assert_allclose(out[0], a, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out[1], b, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("seed", range(3))
def test_rotate_symplectic(seed):
    n = 4
    rng = np.random.default_rng(seed)
    t = rng.uniform(-np.pi, np.pi, size=n)
    z = rng.normal(size=2 * n)
    J = fd_jacobian(lambda z: np.concatenate(np_rotate(z[:n], z[n:], t)), z)
    Om = omega(n)
    np.testing.assert_allclose(J.T @ Om @ J, Om, atol=1e-8)
    # the fp32 MLX map has the same Jacobian (linear map, so a basis probe suffices)
    cols = []
    for i in range(2 * n):
        e = np.zeros(2 * n, dtype=np.float32)
        e[i] = 1.0
        st = State(mx.array(e[:n]), mx.array(e[n:]), *(mx.ones((n,)) for _ in range(3)))
        out = ops.rotate(st, mx.array(t.astype(np.float32)))
        cols.append(np.concatenate([np.array(out.a), np.array(out.b)]))
    np.testing.assert_allclose(np.stack(cols, axis=1), J, atol=1e-6)


def test_rotate_covariance_matches_dense():
    """Per mode, the (a_j, b_j) block of J Sigma J^T for the dense 2n x 2n Jacobian."""
    n = 5
    rng = np.random.default_rng(5)
    st = make_state(rng, (n,), 1.0, c_scale=3.0)
    t = rng.uniform(-np.pi, np.pi, size=n)
    _, _, sa, c, sb = to64(st)
    Sigma = np.block([[np.diag(sa), np.diag(c)], [np.diag(c), np.diag(sb)]])
    J = fd_jacobian(lambda z: np.concatenate(np_rotate(z[:n], z[n:], t)), np.zeros(2 * n))
    Sp = J @ Sigma @ J.T
    out = to64(ops.rotate(st, mx.array(t.astype(np.float32))))
    np.testing.assert_allclose(out[2], np.diag(Sp[:n, :n]), rtol=1e-5)
    np.testing.assert_allclose(out[3], np.diag(Sp[:n, n:]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out[4], np.diag(Sp[n:, n:]), rtol=1e-5)
    # the rotation is per mode: no cross-mode covariance is created
    off = Sp - np.block([[np.diag(np.diag(B)) for B in row] for row in
                         [[Sp[:n, :n], Sp[:n, n:]], [Sp[n:, :n], Sp[n:, n:]]]])
    assert np.abs(off).max() < 1e-9
    np.testing.assert_allclose(det64(ops.rotate(st, mx.array(t.astype(np.float32)))), det64(st),
                               rtol=1e-5)


def test_rotate_quarter_turn_swaps():
    rng = np.random.default_rng(6)
    st = make_state(rng, BATCH + (N,), 1.0, c_scale=2.0)
    out = ops.rotate(st, mx.full(BATCH + (N,), np.pi / 2))
    a, b, sa, c, sb = to64(st)
    o = to64(out)
    tol = dict(rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(o[0], b, **tol)
    np.testing.assert_allclose(o[1], -a, **tol)
    np.testing.assert_allclose(o[2], sb, **tol)
    np.testing.assert_allclose(o[3], -c, **tol)
    np.testing.assert_allclose(o[4], sa, **tol)


def test_rotate_zero_is_identity():
    rng = np.random.default_rng(7)
    st = make_state(rng, BATCH + (N,), 1.0, c_scale=2.0)
    out = ops.rotate(st, mx.zeros((N,)))
    for x, y in zip(out, st):
        np.testing.assert_array_equal(np.array(x), np.array(y))


def test_rotate_inverse_round_trip():
    rng = np.random.default_rng(8)
    st = make_state(rng, BATCH + (N,), 1.0)
    th = _theta(rng, BATCH + (N,), 10.0)
    out = ops.rotate(st, th)
    a, b = ops.rotate_inverse(out.a, out.b, th)
    np.testing.assert_allclose(np.array(a), np.array(st.a), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(b), np.array(st.b), rtol=1e-5, atol=1e-5)


def test_rotate_composition():
    rng = np.random.default_rng(9)
    st = make_state(rng, BATCH + (N,), 1.0, c_scale=2.0)
    t1, t2 = _theta(rng, BATCH + (N,)), _theta(rng, (N,))
    two = to64(ops.rotate(ops.rotate(st, t1), t2))
    one = to64(ops.rotate(st, t1 + t2))
    for x, y in zip(two, one):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5)

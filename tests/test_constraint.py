"""Spec §9 item 1: every op preserves D = sa*sb - c^2 >= hbar^2/4 and sa, sb > 0.

Also hosts the random-state helpers reused by the other ops test files.

Tolerance. D is evaluated in float64 from the fp32 outputs. In fp32, D = sa*sb - c^2 can only
be represented to an absolute accuracy of ~eps32 * sa*sb (catastrophic cancellation when
|c| is large), so the achievable relative accuracy w.r.t. the bound is ~eps32 * kappa with
kappa = sa*sb / (hbar^2/4) >= 1. We therefore require
    D >= bound * (1 - REL_TOL - C_ROUND * eps32 * kappa),   REL_TOL = 1e-5,
with kappa taken as the max over input and output of the mode. For well-conditioned modes
(kappa ~ 1-100) this is the plain 1e-5 relative tolerance; the extra term only matters for
the large-|c| states and is a few hundred ulps of the D computation. A negative control
(a kick that drops the leakage term) is checked to fail this test.
"""
import numpy as np
import pytest
import mlx.core as mx

from phase_encoder import ops
from phase_encoder.state import State

EPS32 = float(np.finfo(np.float32).eps)
REL_TOL = 1e-5
C_ROUND = 64.0
HBARS = [1e-3, 0.5, 1.0, 3.0]
COV_MODES = ["exact", "hutchinson", "diag"]


# ---------------------------------------------------------------------------
# helpers (imported by the other test files)
# ---------------------------------------------------------------------------

def make_state(rng, shape, hbar, c_scale=1.0, on_bound_frac=0.5, excess_scale=1.0):
    """Random valid fp32 state. A fraction `on_bound_frac` of modes sits on D = hbar^2/4
    (to fp32 rounding, never below it in exact arithmetic); |c| ~ c_scale * hbar."""
    bound = hbar * hbar / 4
    sb = np.exp(rng.normal(size=shape)) * hbar / 2
    c = rng.normal(size=shape) * c_scale * hbar
    excess = np.where(rng.uniform(size=shape) < on_bound_frac, 0.0,
                      np.exp(rng.normal(size=shape)) * excess_scale)
    D = bound * (1.0 + excess)
    sa = (D + c * c) / sb
    sa32, sb32, c32 = (x.astype(np.float32) for x in (sa, sb, c))
    for _ in range(1000):  # nudge sa up by ulps until the fp32 state is valid exactly
        D64 = sa32.astype(np.float64) * sb32.astype(np.float64) - c32.astype(np.float64) ** 2
        bad = D64 < bound
        if not bad.any():
            break
        sa32 = np.where(bad, np.nextafter(sa32, np.float32(np.inf)), sa32)
    else:
        raise RuntimeError("could not build a valid fp32 state")
    a = rng.normal(size=shape).astype(np.float32)
    b = rng.normal(size=shape).astype(np.float32)
    return State(*(mx.array(x) for x in (a, b, sa32, c32, sb32)))


def to64(state):
    return [np.array(x).astype(np.float64) for x in state]


def det64(state):
    _, _, sa, c, sb = to64(state)
    return sa * sb - c * c


def kappa64(state, hbar):
    _, _, sa, _, sb = to64(state)
    return sa * sb / (hbar * hbar / 4)


def assert_valid(out, hbar, inp=None, rel_tol=REL_TOL, c_round=C_ROUND):
    """Assert positivity and D >= bound within the tolerance described in the module doc."""
    bound = hbar * hbar / 4
    _, _, sa, c, sb = to64(out)
    assert np.all(np.isfinite(sa)) and np.all(np.isfinite(sb)) and np.all(np.isfinite(c))
    assert np.all(sa > 0), "sa must stay positive"
    assert np.all(sb > 0), "sb must stay positive"
    kap = kappa64(out, hbar)
    if inp is not None:
        kap = np.maximum(kap, np.broadcast_to(kappa64(inp, hbar), kap.shape))
    tol = rel_tol + c_round * EPS32 * kap
    rel = det64(out) / bound - 1.0
    worst = np.min(rel + tol)
    assert worst >= 0, f"constraint violated: min(D/bound - 1 + tol) = {worst:.3e}"


def wide_params(rng, n, m, batch, gamma_scale=1.0):
    K = mx.array(rng.normal(size=(m, n)) / np.sqrt(n), dtype=mx.float32)
    gamma = mx.array(np.clip(rng.normal(size=batch + (m,)) * gamma_scale, -2, 2), dtype=mx.float32)
    beta = mx.array(rng.normal(size=batch + (m,)), dtype=mx.float32)
    return K, gamma, beta


def orthogonal(rng, n, scale=1.5):
    return ops.cayley(mx.array(rng.normal(size=(n, n)) * scale / np.sqrt(n), dtype=mx.float32))


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

N, M, BATCH = 6, 12, (4, 32)
C_SCALES = [0.0, 1.0, 30.0]


def _state(seed, hbar, c_scale):
    rng = np.random.default_rng(seed)
    return rng, make_state(rng, BATCH + (N,), hbar, c_scale=c_scale)


def test_make_state_valid():
    for hbar in HBARS:
        for cs in C_SCALES:
            _, st = _state(0, hbar, cs)
            assert np.all(det64(st) >= hbar * hbar / 4)


@pytest.mark.parametrize("hbar", HBARS)
@pytest.mark.parametrize("c_scale", C_SCALES)
def test_kalman_constraint(hbar, c_scale):
    rng, st = _state(1, hbar, c_scale)
    for lam_scale in [0.0, 1e-6, 1.0, 1e4]:
        lam = np.exp(rng.normal(size=BATCH + (N,)) * 2) * lam_scale / (hbar / 2)
        beta = rng.normal(size=BATCH + (N,)) * 3
        out = ops.kalman_measure(st, mx.array(lam, dtype=mx.float32),
                                 mx.array(beta, dtype=mx.float32), hbar)
        assert_valid(out, hbar, st)


@pytest.mark.parametrize("hbar", HBARS)
@pytest.mark.parametrize("c_scale", C_SCALES)
def test_mix_squeeze_zero_c_constraint(hbar, c_scale):
    rng, st = _state(2, hbar, c_scale)
    assert_valid(ops.mix(st, orthogonal(rng, N)), hbar, st)
    r = mx.array(rng.uniform(-2, 2, size=BATCH + (N,)), dtype=mx.float32)
    assert_valid(ops.squeeze(st, r), hbar, st)
    assert_valid(ops.zero_correlation(st), hbar, st)


@pytest.mark.parametrize("hbar", HBARS)
@pytest.mark.parametrize("c_scale", C_SCALES)
@pytest.mark.parametrize("cov_mode", COV_MODES)
def test_wide_constraint(hbar, c_scale, cov_mode):
    rng, st = _state(3, hbar, c_scale)
    K, g, be = wide_params(rng, N, M, BATCH)
    key = mx.random.key(7)
    for op in (ops.wide_kick, ops.wide_drift):
        out = op(st, K, g, be, cov_mode=cov_mode, n_probes=2, key=key)
        assert_valid(out, hbar, st)
    # single probe and adversarial probes (hutchinson floor)
    if cov_mode == "hutchinson":
        for probes in (mx.zeros((1,) + BATCH + (N,)), 1e-4 * mx.ones((3,) + BATCH + (N,))):
            for op in (ops.wide_kick, ops.wide_drift):
                assert_valid(op(st, K, g, be, cov_mode=cov_mode, probes=probes), hbar, st)


@pytest.mark.parametrize("hbar", HBARS)
@pytest.mark.parametrize("c_scale", C_SCALES)
def test_mode_shears_and_ancilla_constraint(hbar, c_scale):
    rng, st = _state(4, hbar, c_scale)
    k = mx.array(rng.normal(size=(N,)) * 1.5, dtype=mx.float32)
    g = mx.array(rng.normal(size=BATCH + (N,)), dtype=mx.float32)
    be = mx.array(rng.normal(size=BATCH + (N,)), dtype=mx.float32)
    assert_valid(ops.mode_kick(st, k, g, be), hbar, st)
    assert_valid(ops.mode_drift(st, k, g, be), hbar, st)
    m_a = 5
    W = N + m_a
    Q = orthogonal(rng, W)
    kp = tuple(mx.array(rng.normal(size=s), dtype=mx.float32)
               for s in [(W,), BATCH + (W,), BATCH + (W,)])
    dp = tuple(mx.array(rng.normal(size=s), dtype=mx.float32)
               for s in [(W,), BATCH + (W,), BATCH + (W,)])
    out = ops.ancilla_block(st, Q, kp, dp, m_a, hbar)
    assert out.a.shape == st.a.shape
    assert_valid(out, hbar, st)


@pytest.mark.parametrize("hbar", HBARS)
@pytest.mark.parametrize("cov_mode", COV_MODES)
def test_full_block_constraint(hbar, cov_mode):
    """A -> B composition repeated over several blocks; constraint after every op."""
    rng, st = _state(5, hbar, 1.0)
    key = mx.random.key(11)
    for _ in range(6):
        lam = mx.array(np.exp(rng.normal(size=BATCH + (N,))) / hbar, dtype=mx.float32)
        beta = mx.array(rng.normal(size=BATCH + (N,)), dtype=mx.float32)
        steps = [
            lambda s: ops.kalman_measure(s, lam, beta, hbar),
            lambda s: ops.mix(s, orthogonal(rng, N)),
            lambda s: ops.squeeze(s, mx.array(rng.uniform(-1, 1, size=BATCH + (N,)),
                                              dtype=mx.float32)),
            lambda s: ops.wide_kick(s, *wide_params(rng, N, M, BATCH), cov_mode=cov_mode,
                                    key=key),
            lambda s: ops.mix(s, orthogonal(rng, N)),
            lambda s: ops.wide_drift(s, *wide_params(rng, N, M, BATCH), cov_mode=cov_mode,
                                     key=key),
        ]
        for f in steps:
            new = f(st)
            assert_valid(new, hbar, st)
            st = new


def test_negative_control_detects_violation():
    """A kick that ignores the leakage (u = 0) lowers D by h^2 sa^2; the check must catch it."""
    hbar = 1.0
    rng, st = _state(6, hbar, 1.0)
    K, g, be = wide_params(rng, N, M, BATCH)
    a, b, sa, c, sb = st
    _, d = ops.wide_potential_grad(a, K, g, be)
    h = ops.hessian_diag(K, d)
    bad = State(a, b, sa, c + h * sa, sb + 2 * h * c)
    with pytest.raises(AssertionError):
        assert_valid(bad, hbar, st)

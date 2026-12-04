"""Spec §9 item 5: Kalman measurement of meaning (§5.1) vs closed form and the lemma."""
import numpy as np
import pytest
import mlx.core as mx

from phase_encoder import ops
from test_constraint import EPS32, assert_valid, det64, kappa64, make_state, to64

N, BATCH = 6, (8, 16)


def closed_form(a, b, sa, c, sb, lam, beta, hbar):
    """Independent 2x2 Kalman update in float64: state (a, b), observation y = b + noise,
    noise variance R = 1/lam (H = [0, 1]); then hbar^2 lam / 4 added to Sigma_aa."""
    out = [np.empty_like(a) for _ in range(5)]
    for idx in np.ndindex(a.shape):
        mu = np.array([a[idx], b[idx]])
        S = np.array([[sa[idx], c[idx]], [c[idx], sb[idx]]])
        H = np.array([[0.0, 1.0]])
        R = 1.0 / lam[idx]
        Sy = H @ S @ H.T + R
        G = S @ H.T / Sy                       # Kalman gain (2, 1)
        mu1 = mu + (G * (beta[idx] - H @ mu)).ravel()
        S1 = (np.eye(2) - G @ H) @ S
        S1[0, 0] += hbar * hbar / 4 * lam[idx]
        for k, v in enumerate([mu1[0], mu1[1], S1[0, 0], 0.5 * (S1[0, 1] + S1[1, 0]),
                               S1[1, 1]]):
            out[k][idx] = v
    return out


def inputs(seed, hbar, lam_scale, c_scale=1.0):
    rng = np.random.default_rng(seed)
    st = make_state(rng, BATCH + (N,), hbar, c_scale=c_scale)
    lam = np.exp(rng.normal(size=BATCH + (N,))) * lam_scale / (hbar / 2)
    beta = rng.normal(size=BATCH + (N,)) * 2
    return st, lam.astype(np.float32), beta.astype(np.float32)


@pytest.mark.parametrize("hbar", [1e-3, 0.5, 1.0, 3.0])
@pytest.mark.parametrize("lam_scale", [1e-3, 1.0, 1e3])
def test_matches_closed_form(hbar, lam_scale):
    st, lam, beta = inputs(0, hbar, lam_scale)
    out = to64(ops.kalman_measure(st, mx.array(lam), mx.array(beta), hbar))
    ref = closed_form(*to64(st), lam.astype(np.float64), beta.astype(np.float64), hbar)
    a, b, sa, c, sb = to64(st)
    scales = [np.abs(a).max() + np.abs(beta).max(), np.abs(b).max() + np.abs(beta).max(),
              None, None, None]
    for k, (got, want) in enumerate(zip(out, ref)):
        # absolute tolerance relative to the magnitudes involved in each formula
        if k == 2:
            # sa'' = sa - kappa c^2 + hbar^2 lam / 4: error relative to the summands
            atol = 1e-5 * (sa + lam * c * c / (1 + lam * sb) + hbar ** 2 / 4 * lam)
        elif k == 3:
            atol = 1e-5 * np.abs(c)
        elif k == 4:
            atol = 1e-5 * sb
        else:
            atol = 1e-5 * scales[k]
        assert np.all(np.abs(got - want) <= atol + 1e-5 * np.abs(want)), f"field {k}"


@pytest.mark.parametrize("hbar", [1e-3, 1.0, 3.0])
@pytest.mark.parametrize("c_scale", [0.0, 1.0, 30.0])
@pytest.mark.parametrize("lam_scale", [1e-3, 1.0, 1e3])
def test_lemma(hbar, c_scale, lam_scale):
    """D'' = delta (D + hbar^2/4 lam sb), delta = 1/(1 + lam sb), and D'' >= hbar^2/4."""
    st, lam, beta = inputs(1, hbar, lam_scale, c_scale)
    out = ops.kalman_measure(st, mx.array(lam), mx.array(beta), hbar)
    _, _, sa, c, sb = to64(st)
    lam64 = lam.astype(np.float64)
    delta = 1.0 / (1.0 + lam64 * sb)
    D = sa * sb - c * c
    want = delta * (D + hbar ** 2 / 4 * lam64 * sb)
    # fp32 representation error of D is ~eps32 * sa*sb (see test_constraint); allow 64 ulp
    kap = np.maximum(kappa64(st, hbar), kappa64(out, hbar))
    bound = hbar ** 2 / 4
    tol = bound * (1e-5 + 64 * EPS32 * kap)
    assert np.all(np.abs(det64(out) - want) <= tol)
    assert np.all(want >= bound * (1 - 1e-12))     # the lemma itself, float64
    assert_valid(out, hbar, st)


def test_lemma_algebra_float64():
    """The spec's update formulas, evaluated in float64, satisfy the lemma to 1e-12."""
    rng = np.random.default_rng(2)
    hbar = 0.7
    sb = np.exp(rng.normal(size=1000))
    c = rng.normal(size=1000) * 3
    sa = (hbar ** 2 / 4 * (1 + np.exp(rng.normal(size=1000))) + c * c) / sb
    lam = np.exp(rng.normal(size=1000) * 3)
    kap = lam / (1 + lam * sb)
    sa1 = sa - kap * c * c + hbar ** 2 / 4 * lam
    c1 = c / (1 + lam * sb)
    sb1 = sb / (1 + lam * sb)
    delta = 1 / (1 + lam * sb)
    want = delta * (sa * sb - c * c + hbar ** 2 / 4 * lam * sb)
    np.testing.assert_allclose(sa1 * sb1 - c1 * c1, want, rtol=1e-9)


def test_lambda_zero_is_identity():
    hbar = 1.0
    st, _, beta = inputs(3, hbar, 1.0)
    out = ops.kalman_measure(st, mx.zeros_like(st.a), mx.array(beta), hbar)
    for x, y in zip(out, st):
        np.testing.assert_array_equal(np.array(x), np.array(y))


def test_lambda_small_limit():
    hbar = 1.0
    st, _, beta = inputs(4, hbar, 1.0)
    lam = 1e-9
    out = ops.kalman_measure(st, mx.full(st.a.shape, lam), mx.array(beta), hbar)
    for x, y in zip(out, st):
        np.testing.assert_allclose(np.array(x), np.array(y), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("hbar", [0.5, 1.0])
def test_lambda_large_limit(hbar):
    """lam -> inf: b -> beta, sb ~ 1/lam, c -> 0, a shifted by (c/sb) r (regression of a on b),
    sa -> D/sb + hbar^2 lam/4, and the constraint still holds."""
    st, _, beta = inputs(5, hbar, 1.0)
    lam = 1e6
    out = to64(ops.kalman_measure(st, mx.full(st.a.shape, lam), mx.array(beta), hbar))
    a, b, sa, c, sb = to64(st)
    beta = beta.astype(np.float64)
    np.testing.assert_allclose(out[1], beta, atol=1e-4 * (1 + np.abs(b - beta).max()))
    np.testing.assert_allclose(out[0], a + c / sb * (beta - b), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out[4], 1 / lam, rtol=1e-4 / np.min(sb))
    np.testing.assert_allclose(out[3], c / (lam * sb), rtol=1e-4 / np.min(sb), atol=1e-12)
    want_sa = (sa * sb - c * c) / sb + hbar ** 2 / 4 * lam
    np.testing.assert_allclose(out[2], want_sa, rtol=1e-4)
    assert_valid(ops.kalman_measure(st, mx.full(st.a.shape, lam), mx.array(beta,
                                                                          dtype=mx.float32),
                                    hbar), hbar, st)


def test_more_context_sharper_meaning_broader_form():
    """sb'' decreases with lam; for c = 0, sa'' = sa + hbar^2 lam / 4 increases with lam."""
    hbar = 1.0
    st, _, beta = inputs(6, hbar, 1.0)
    lams = [0.1, 1.0, 10.0, 100.0]
    sb = np.stack([np.array(ops.kalman_measure(st, mx.full(st.a.shape, l), mx.array(beta),
                                               hbar).sb) for l in lams])
    assert np.all(np.diff(sb, axis=0) < 0)
    st0 = st._replace(c=mx.zeros_like(st.c))
    sa = np.stack([np.array(ops.kalman_measure(st0, mx.full(st.a.shape, l), mx.array(beta),
                                               hbar).sa) for l in lams])
    assert np.all(np.diff(sa, axis=0) > 0)

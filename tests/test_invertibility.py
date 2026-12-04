"""Spec §9 item 4: B^{-1}(B(x)) = x to fp32 precision (means)."""
import numpy as np
import pytest
import mlx.core as mx

from phase_encoder import ops
from phase_encoder.state import State
from test_constraint import make_state, orthogonal, wide_params

RTOL = ATOL = 1e-5


def close(x, y):
    np.testing.assert_allclose(np.array(x), np.array(y), rtol=RTOL, atol=ATOL)


@pytest.fixture(params=[(5, 10, (3,)), (128, 512, (2, 16))], ids=["small", "full"])
def setup(request):
    n, m, batch = request.param
    rng = np.random.default_rng(n)
    st = make_state(rng, batch + (n,), 1.0)
    return rng, n, m, batch, st


def test_mix_inverse(setup):
    rng, n, m, batch, st = setup
    Q = orthogonal(rng, n)
    out = ops.mix(st, Q)
    back = ops.mix(out, Q.T)
    close(back.a, st.a)
    close(back.b, st.b)


def test_squeeze_inverse(setup):
    rng, n, m, batch, st = setup
    r = mx.array(rng.uniform(-2, 2, size=batch + (n,)), dtype=mx.float32)
    out = ops.squeeze(ops.squeeze(st, r), -r)
    close(out.a, st.a)
    close(out.b, st.b)
    close(out.sa, st.sa)
    close(out.sb, st.sb)


def test_wide_kick_drift_inverse(setup):
    rng, n, m, batch, st = setup
    K, g, be = wide_params(rng, n, m, batch)
    out = ops.wide_kick(st, K, g, be, cov_mode="diag")
    a, b = ops.wide_kick_inverse(out.a, out.b, K, g, be)
    close(a, st.a)
    close(b, st.b)
    out = ops.wide_drift(st, K, g, be, cov_mode="diag")
    a, b = ops.wide_drift_inverse(out.a, out.b, K, g, be)
    close(a, st.a)
    close(b, st.b)


def test_mode_shear_inverse(setup):
    rng, n, m, batch, st = setup
    k = mx.array(rng.normal(size=(n,)), dtype=mx.float32)
    g = mx.array(rng.normal(size=batch + (n,)), dtype=mx.float32)
    be = mx.array(rng.normal(size=batch + (n,)), dtype=mx.float32)
    out = ops.mode_kick(st, k, g, be)
    close(ops.mode_kick_inverse(out.a, out.b, k, g, be)[1], st.b)
    out = ops.mode_drift(st, k, g, be)
    close(ops.mode_drift_inverse(out.a, out.b, k, g, be)[0], st.a)


@pytest.mark.parametrize("n_blocks", [1, 6])
def test_block_b_inverse(setup, n_blocks):
    """mix -> squeeze -> wide kick -> mix -> wide drift, inverted step by step.

    Squeezing amplifies some directions, so fp32 precision is measured relative to the largest
    magnitude reached by any intermediate mean: |x - B^-1(B(x))| <= 1e-5 * max|intermediate|
    (1e-5 ~ 84 ulp; observed errors are ~10-40 ulp of that scale for 6 blocks at n = 128).
    """
    rng, n, m, batch, st = setup
    blocks = []
    for _ in range(n_blocks):
        blocks.append(dict(Q1=orthogonal(rng, n), Q2=orthogonal(rng, n),
                           r=mx.array(rng.uniform(-1, 1, size=batch + (n,)), dtype=mx.float32),
                           kick=wide_params(rng, n, m, batch),
                           drift=wide_params(rng, n, m, batch)))
    s = st
    scale = 0.0
    for p in blocks:
        for f in (lambda s: ops.mix(s, p["Q1"]),
                  lambda s: ops.squeeze(s, p["r"]),
                  lambda s: ops.wide_kick(s, *p["kick"], cov_mode="diag"),
                  lambda s: ops.mix(s, p["Q2"]),
                  lambda s: ops.wide_drift(s, *p["drift"], cov_mode="diag")):
            s = f(s)
            scale = max(scale, float(mx.abs(s.a).max()), float(mx.abs(s.b).max()))
    a, b = s.a, s.b
    for p in reversed(blocks):
        a, b = ops.wide_drift_inverse(a, b, *p["drift"])
        a, b = a @ p["Q2"], b @ p["Q2"]          # Q^T applied to column vectors
        a, b = ops.wide_kick_inverse(a, b, *p["kick"])
        a, b = a * mx.exp(-p["r"]), b * mx.exp(p["r"])
        a, b = a @ p["Q1"], b @ p["Q1"]
    np.testing.assert_allclose(np.array(a), np.array(st.a), rtol=0, atol=1e-5 * scale)
    np.testing.assert_allclose(np.array(b), np.array(st.b), rtol=0, atol=1e-5 * scale)

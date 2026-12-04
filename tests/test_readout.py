"""Spec §9 item 6: the POVM readout is a normalized distribution over the vocabulary, specials
get zero mass, and as sa -> 0, sigma_m -> 0 it degenerates to the nearest neighbor in E_U."""
import math

import numpy as np
import mlx.core as mx

from phase_encoder.config import N_SPECIAL, ModelConfig
from phase_encoder.model import POVMDecoder, PhaseSpaceEncoder, RecDecoder

V, N = 100, 16


def setup(seed=0):
    rng = np.random.default_rng(seed)
    E = mx.array(rng.normal(size=(V, N)).astype(np.float32))
    a = mx.array(rng.normal(size=(3, 7, N)).astype(np.float32))
    sa = mx.array(np.exp(rng.normal(size=(3, 7, N))).astype(np.float32))
    return rng, E, a, sa


def nearest_real(a, E):
    d = np.sum((np.array(a)[..., None, :] - np.array(E)[None, None]) ** 2, axis=-1)
    d[..., :N_SPECIAL] = np.inf
    return np.argmin(d, axis=-1)


def test_normalized():
    _, E, a, sa = setup()
    for log_sm in (-3.0, 0.0, 2.0):
        dec = POVMDecoder()
        dec.log_sigma_m = mx.array(log_sm)
        p = mx.exp(dec(a, sa, E))
        np.testing.assert_allclose(np.array(mx.sum(p, axis=-1)), 1.0, atol=1e-5)
        assert np.all(np.array(p) >= 0)


def test_specials_zero_mass():
    _, E, a, sa = setup()
    # put the means exactly on special-token embeddings: they must still get zero mass
    a = mx.broadcast_to(E[:N_SPECIAL][None], (2, N_SPECIAL, N))
    sa = mx.full(a.shape, 1e-4)
    lp = POVMDecoder()(a, sa, E)
    p = np.array(mx.exp(lp))
    assert np.all(p[..., :N_SPECIAL] == 0.0)
    assert np.all(np.isfinite(np.array(lp)))
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-5)


def test_nearest_neighbor_limit():
    _, E, a, _ = setup(1)
    nn_idx = nearest_real(a, E)
    prev = None
    for log_sm in (0.0, -1.0, -2.0, -3.0, -5.0):
        dec = POVMDecoder()
        dec.log_sigma_m = mx.array(log_sm)
        sa = mx.full(a.shape, math.exp(2 * log_sm) * 1e-3)   # sa -> 0 faster than sigma_m^2
        p = np.array(mx.exp(dec(a, sa, E)))
        pmax = p.max(-1)
        if prev is not None:
            assert np.all(pmax >= prev - 1e-6)                  # sharpens monotonically
        prev = pmax
        if log_sm <= -2.0:
            np.testing.assert_array_equal(p.argmax(-1), nn_idx)
    assert np.all(prev > 1 - 1e-6)                              # approaches one-hot


def test_nearest_neighbor_on_token():
    """Mean a token embedding: in the limit the decoder returns exactly that token."""
    rng, E, _, _ = setup(2)
    v = rng.integers(N_SPECIAL, V, size=(4, 9))
    a = E[mx.array(v)] + 1e-3 * mx.array(rng.normal(size=(4, 9, N)).astype(np.float32))
    dec = POVMDecoder()
    dec.log_sigma_m = mx.array(-4.0)
    p = np.array(mx.exp(dec(a, mx.full(a.shape, 1e-9), E)))
    np.testing.assert_array_equal(p.argmax(-1), v)
    assert np.all(p.max(-1) > 1 - 1e-6)


def test_model_and_rec_readouts():
    cfg = ModelConfig(vocab_size=V, n_modes=N, n_blocks=2, n_heads=4, head_dim=8,
                      film_rank=4, max_len=16, cov_mode="exact")
    mx.random.seed(0)
    model = PhaseSpaceEncoder(cfg)
    ids = mx.random.randint(0, V, (2, 10))
    pm = mx.ones((2, 10), dtype=mx.bool_)
    for lp in (model.token_logits(ids, pm), model.rec_log_probs(model.embed(ids, pm), 10)):
        p = np.array(mx.exp(lp))
        assert p.shape == (2, 10, V)
        np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-5)
        assert np.all(p[..., :N_SPECIAL] == 0.0)
    assert isinstance(model.rec_decoder, RecDecoder)

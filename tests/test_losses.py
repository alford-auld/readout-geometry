"""PSE loss components on a tiny model: InfoNCE on identical rows, L_tok weighting/normalization
against a hand computation, L_rec against a hand computation, bucket and concat invariance,
finiteness and gradients."""
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from baselines.common import make_batch
from phase_encoder.config import N_SPECIAL, ModelConfig, NoiseConfig
from phase_encoder.losses import (add_readout_index, encode_views, info_nce, pse_loss, rec_term,
                                  split_state, token_terms)
from phase_encoder.model import PhaseSpaceEncoder
from phase_encoder.noise import Corruptor

V, B, L = 64, 6, 20


def model(seed=0, **kw):
    mx.random.seed(seed)
    cfg = dict(vocab_size=V, n_modes=16, n_blocks=2, n_heads=4, head_dim=8, hidden_mult=4,
               film_rank=4, max_len=32)
    cfg.update(kw)
    m = PhaseSpaceEncoder(ModelConfig(**cfg))
    mx.eval(m.parameters())
    return m


def batch(seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(N_SPECIAL, V, size=(B, L)).astype(np.int32)
    lens = rng.integers(8, L + 1, size=B)
    lens[0] = L
    pm = np.arange(L)[None, :] < lens[:, None]
    ids[~pm] = 0
    corr = Corruptor(rng.integers(N_SPECIAL, V, (V, 8)), rng.integers(N_SPECIAL, V, (V, 8)), V,
                     NoiseConfig())
    return make_batch(ids, pm, corr, rng)


def test_info_nce_identical_rows_is_log_b():
    m = model()
    for n in (1, 4, 17):
        mu = mx.broadcast_to(mx.array(np.random.default_rng(0).normal(size=(1, 16)).astype(np.float32)),
                             (n, 16))
        S = mx.ones((n, 16)) * 0.3
        loss, met = info_nce(m, mu, S, mu, S)
        assert float(loss) == pytest.approx(math.log(n), abs=1e-5)
        assert float(met["kern_diag"]) == pytest.approx(float(met["kern_off"]) if n > 1 else float(met["kern_diag"]), rel=1e-6)


def test_info_nce_separated_is_small_and_symmetric():
    m = model()
    rng = np.random.default_rng(1)
    mu = mx.array(rng.normal(size=(8, 16)).astype(np.float32) * 10)
    S = mx.ones((8, 16)) * 0.1
    loss, met = info_nce(m, mu, S, mu, S)
    assert float(loss) < 1e-3 and float(met["sent_acc"]) == 1.0
    # symmetric: swapping the two views gives the same loss
    S2 = mx.array(rng.uniform(0.05, 0.5, size=(8, 16)).astype(np.float32))
    mu2 = mu + mx.array(rng.normal(size=(8, 16)).astype(np.float32))
    a, _ = info_nce(m, mu, S, mu2, S2)
    b, _ = info_nce(m, mu2, S2, mu, S)
    assert float(a) == pytest.approx(float(b), rel=1e-5)


def test_token_loss_hand_computation():
    m = model()
    bt = batch()
    st2, _ = encode_views(m, bt, mx.random.key(0), cov_mode="exact", aux=False)
    s1, s2 = split_state(st2, B)
    ids = np.array(bt["ids"])
    want_w, want_u = [], []
    for v, s in (("v1", s1), ("v2", s2)):
        lp = np.array(m.log_probs(s))                                    # (B, L, V)
        nll = -np.take_along_axis(lp, ids[..., None], axis=-1)[..., 0]
        lm = np.array(bt[f"{v}_loss_mask"])
        w = np.array(bt[f"{v}_weight"])
        assert lm.sum() > 0 and (w[lm] > 1).any()                        # 1/p mask weights present
        want_w.append((w * nll * lm).sum() / lm.sum())
        want_u.append((nll * lm).sum() / lm.sum())
    for bucket in (0, 7, 64):
        b2 = add_readout_index(bt, bucket) if bucket else bt
        got, got_u, acc = token_terms(m, st2, b2)
        assert float(got) == pytest.approx(np.mean(want_w), rel=1e-5)
        assert float(got_u) == pytest.approx(np.mean(want_u), rel=1e-5)
        assert 0.0 <= float(acc) <= 1.0


def test_rec_hand_computation():
    m = model()
    bt = batch()
    rng = np.random.default_rng(3)
    mu = mx.array(rng.normal(size=(B, 16)).astype(np.float32))
    S = mx.array(rng.uniform(0.1, 1.0, size=(B, 16)).astype(np.float32))
    key = mx.random.key(5)
    got = float(rec_term(m, mu, S, bt["ids"], bt["pad_mask"], key))
    z = mu + mx.sqrt(S) * mx.random.normal(mu.shape, key=key)
    lp = np.array(m.rec_log_probs(z, L))
    ids, pm = np.array(bt["ids"]), np.array(bt["pad_mask"])
    nll = -np.take_along_axis(lp, ids[..., None], axis=-1)[..., 0]
    assert got == pytest.approx(nll[pm].mean(), rel=1e-5)


def test_concat_equals_separate_in_exact_mode():
    m = model()
    bt = add_readout_index(batch(), 16)
    a, ma = pse_loss(m, bt, mx.random.key(0), cov_mode="exact", concat=True)
    b, mb = pse_loss(m, bt, mx.random.key(0), cov_mode="exact", concat=False)
    assert float(a) == pytest.approx(float(b), rel=1e-5)
    for k in ("tok_loss", "sent_loss", "rec_loss"):
        assert float(ma[k]) == pytest.approx(float(mb[k]), rel=1e-5), k
    np.testing.assert_allclose(np.array(ma["blk_sb"]), np.array(mb["blk_sb"]), rtol=1e-5)


@pytest.mark.parametrize("cov_mode", ["hutchinson", "exact", "diag"])
def test_components_finite_with_gradients(cov_mode):
    m = model()
    bt = add_readout_index(batch(), 32)
    alpha, gamma = 0.1, 0.1

    def f(bt, key):
        return pse_loss(m, bt, key, alpha, gamma, cov_mode=cov_mode)

    (loss, met), g = nn.value_and_grad(m, f)(bt, mx.random.key(1))
    for k in ("loss", "tok_loss", "sent_loss", "rec_loss", "tok_nll", "tok_acc", "sent_acc",
              "kern_diag", "kern_off"):
        assert np.isfinite(float(met[k])), k
    assert float(loss) == pytest.approx(float(met["tok_loss"]) + alpha * float(met["sent_loss"])
                                        + gamma * float(met["rec_loss"]), rel=1e-6)
    assert 0 < float(met["sent_loss"]) and float(met["rec_loss"]) > 0
    assert int(met["violations"]) == 0
    assert met["blk_lam"].shape == (2,)
    flat = dict(tree_flatten(g))
    for k, v in flat.items():
        assert bool(mx.all(mx.isfinite(v))), k
    nz = lambda k: float(mx.abs(flat[k]).sum()) > 0
    for k in ("encoder.embedding.E_U", "encoder.embedding.log_hbar", "decoder.log_sigma_m",
              "sentence_head.log_tau", "sentence_head.g_s", "rec_decoder.l1.weight",
              "rec_decoder.log_var", "encoder.blocks_a.0.W_q.weight", "encoder.blocks_b.1.film_kick.gamma0",  # K: gamma = 0 at init
              "encoder.blocks_b.0.W_r.weight"):
        assert nz(k), k


def test_each_component_has_its_own_gradient_path():
    """tau only enters through Sigma_K: zero alpha and gamma must zero its gradient."""
    m = model()
    bt = batch()
    g0 = nn.value_and_grad(m, lambda b, k: pse_loss(m, b, k, 0.0, 0.0, cov_mode="exact"))(
        bt, mx.random.key(0))[1]
    g1 = nn.value_and_grad(m, lambda b, k: pse_loss(m, b, k, 0.1, 0.0, cov_mode="exact"))(
        bt, mx.random.key(0))[1]
    g2 = nn.value_and_grad(m, lambda b, k: pse_loss(m, b, k, 0.0, 0.1, cov_mode="exact"))(
        bt, mx.random.key(0))[1]
    assert float(g0["sentence_head"]["log_tau"]) == 0.0
    assert float(g1["sentence_head"]["log_tau"]) != 0.0
    assert float(g2["sentence_head"]["log_tau"]) != 0.0
    assert float(mx.abs(g0["rec_decoder"]["l1"]["weight"]).sum()) == 0.0
    assert float(mx.abs(g2["rec_decoder"]["l1"]["weight"]).sum()) > 0.0


def test_special_targets_excluded():
    """A clean [UNK] target (id 1) would add ~1e9 (the readout gives specials -1e9): it must be
    dropped from L_tok and L_rec, numerator and denominator."""
    m = model()
    bt = batch()
    ids = np.array(bt["ids"])
    lm = np.array(bt["v1_loss_mask"]) & np.array(bt["v2_loss_mask"]) & np.array(bt["pad_mask"])
    i, j = np.argwhere(lm)[0]
    ids_unk = ids.copy()
    ids_unk[i, j] = 1
    bu = dict(bt, ids=mx.array(ids_unk))
    a, ma = pse_loss(m, add_readout_index(bu, 16), mx.random.key(0), cov_mode="exact")
    assert float(a) < 1e3 and float(ma["rec_loss"]) < 1e3
    # equals the loss with that position removed from the loss masks (and the same inputs)
    bt2 = dict(bu)
    for v in ("v1", "v2"):
        x = np.array(bt[f"{v}_loss_mask"]); x[i, j] = False
        bt2[f"{v}_loss_mask"] = mx.array(x)
    st2, _ = encode_views(m, bu, mx.random.split(mx.random.key(0), 2)[0], cov_mode="exact", aux=False)
    t1 = token_terms(m, st2, add_readout_index(bu, 16))[0]
    t2 = token_terms(m, st2, add_readout_index(bt2, 16))[0]
    assert float(t1) == pytest.approx(float(t2), rel=1e-6)

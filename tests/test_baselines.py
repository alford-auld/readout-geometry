import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest

from baselines.bert import BertConfig, BertSmall
from baselines.common import count_params, make_batch
from baselines.simcse import SimCSE, SimCSEConfig
from baselines.tsdae import TSDAE, TSDAEConfig, delete_noise
from phase_encoder.config import N_SPECIAL, PAD_ID, NoiseConfig
from phase_encoder.noise import Corruptor

V = 200
TINY = dict(vocab_size=V, d_model=32, n_layers=2, n_heads=2, d_ff=64, max_len=32)


def _corruptor():
    rng = np.random.default_rng(0)
    tabs = []
    for _ in range(2):
        t = np.full((V, 8), -1, np.int32)
        t[N_SPECIAL:, :3] = rng.integers(N_SPECIAL, V, size=(V - N_SPECIAL, 3))
        tabs.append(t)
    return Corruptor(tabs[0], tabs[1], V, NoiseConfig())


def _data(B=8, L=16, seed=0):
    rng = np.random.default_rng(seed)
    lens = rng.integers(4, L + 1, size=B)
    lens[0] = L
    pm = np.arange(L)[None] < lens[:, None]
    ids = np.where(pm, rng.integers(N_SPECIAL, V, size=(B, L)), PAD_ID).astype(np.int32)
    return ids, pm


def _batch(B=8, L=16, seed=0):
    ids, pm = _data(B, L, seed)
    return make_batch(ids, pm, _corruptor(), np.random.default_rng(seed + 1))


def _models(dropout=0.0):
    mx.random.seed(0)
    return {
        "bert": BertSmall(BertConfig(**TINY, dropout=dropout)),
        "simcse_dropout": SimCSE(SimCSEConfig(**TINY, dropout=dropout, views="dropout")),
        "simcse_noise": SimCSE(SimCSEConfig(**TINY, dropout=dropout, views="noise")),
        "tsdae": TSDAE(TSDAEConfig(**TINY, dropout=dropout)),
        "tsdae_corruptor": TSDAE(TSDAEConfig(**TINY, dropout=dropout, noise="corruptor")),
    }


def test_make_batch():
    b = _batch()
    keys = {"ids", "pad_mask"} | {f"{v}_{k}" for v in ("v1", "v2") for k in ("ids", "kind", "loss_mask", "weight")}
    assert set(b) == keys
    for k in keys:
        assert b[k].shape == (8, 16)
    assert b["v1_weight"].dtype == mx.float32 and b["pad_mask"].dtype == mx.bool_
    assert not mx.array_equal(b["v1_ids"], b["v2_ids"]).item()


@pytest.mark.parametrize("name", ["bert", "simcse_dropout", "simcse_noise", "tsdae", "tsdae_corruptor"])
def test_shapes_and_loss(name):
    m = _models()[name]
    m.eval()
    b = _batch()
    loss, metrics = m.loss(b)
    assert loss.shape == () and np.isfinite(loss.item())
    assert all(v.shape == () for v in metrics.values())
    assert m.embed(b["ids"], b["pad_mask"]).shape == (8, TINY["d_model"])
    if name.startswith("tsdae"):
        with pytest.raises(NotImplementedError):
            m.token_logits(b["ids"], b["pad_mask"])
        lp = m.reconstruction_logits(b["ids"], b["pad_mask"])
    else:
        lp = m.token_logits(b["ids"], b["pad_mask"])
    assert lp.shape == (8, 16, V)
    np.testing.assert_allclose(np.array(mx.exp(lp).sum(-1)), 1.0, atol=1e-4)


@pytest.mark.parametrize("name", ["bert", "simcse_dropout", "tsdae"])
def test_padding_invariance(name):
    m = _models()[name]
    m.eval()
    ids, pm = _data()
    ids2 = np.concatenate([ids, np.full((8, 5), PAD_ID, np.int32)], 1)
    pm2 = np.concatenate([pm, np.zeros((8, 5), bool)], 1)
    a, a2 = (mx.array(ids), mx.array(pm)), (mx.array(ids2), mx.array(pm2))
    e1, e2 = m.embed(*a), m.embed(*a2)
    np.testing.assert_allclose(np.array(e1), np.array(e2), atol=1e-4)
    f = m.reconstruction_logits if name == "tsdae" else m.token_logits
    l1, l2 = np.array(f(*a)), np.array(f(*a2))[:, :16]
    np.testing.assert_allclose(l1[pm], l2[pm], atol=1e-4)


@pytest.mark.parametrize("cls,cfg", [(BertSmall, BertConfig), (SimCSE, SimCSEConfig)])
def test_attn_window(cls, cfg):
    mx.random.seed(0)
    m = cls(cfg(**{**TINY, "n_layers": 1}, dropout=0.0))
    m.eval()
    ids, pm = _data()
    pm[:] = True
    ids[:] = np.where(ids == PAD_ID, 7, ids)
    k = 3
    ids_p = ids.copy()
    ids_p[:, 15] = (ids[:, 15] + 1 - N_SPECIAL) % (V - N_SPECIAL) + N_SPECIAL   # perturb the last token
    pmx = mx.array(pm)
    a = np.array(m.token_logits(mx.array(ids), pmx, attn_window=k))
    b = np.array(m.token_logits(mx.array(ids_p), pmx, attn_window=k))
    far = np.arange(16) < 15 - k
    np.testing.assert_allclose(a[:, far], b[:, far], atol=1e-5)
    assert np.abs(a[:, 15 - k:] - b[:, 15 - k:]).max() > 1e-4   # inside the window it does change
    # without a window the perturbation reaches position 0
    a = np.array(m.token_logits(mx.array(ids), pmx))
    b = np.array(m.token_logits(mx.array(ids_p), pmx))
    assert np.abs(a[:, 0] - b[:, 0]).max() > 1e-4


def test_delete_noise():
    mx.random.seed(0)
    ids, pm = _data(B=64, L=32)
    ids_m, pm_m = mx.array(ids), mx.array(pm)
    new_ids, keep = delete_noise(ids_m, pm_m, 0.6)
    new_ids, keep = np.array(new_ids), np.array(keep)
    lens = keep.sum(1)
    assert (lens >= 1).all()
    assert (keep == (np.arange(32)[None] < lens[:, None])).all()     # left-compacted
    for i in range(64):
        kept = list(new_ids[i, :lens[i]])
        src = list(ids[i, pm[i]])
        it = iter(src)
        assert all(t in it for t in kept)                              # subsequence of the original
    frac = 1 - lens.sum() / pm.sum()
    assert 0.5 < frac < 0.7


@pytest.mark.parametrize("name", ["bert", "simcse_dropout", "simcse_noise", "tsdae", "tsdae_corruptor"])
def test_overfit(name):
    m = _models(dropout=0.1)[name]
    m.train()
    b = _batch(B=8, L=12)
    opt = optim.AdamW(learning_rate=3e-3, weight_decay=0.0)
    step = nn.value_and_grad(m, lambda bb: m.loss(bb)[0])
    losses = []
    for _ in range(60):
        loss, g = step(b)
        opt.update(m, g)
        mx.eval(m.parameters(), opt.state)
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < 0.6 * np.mean(losses[:3]), losses[::10]


def test_bert_param_count():
    c = count_params(BertSmall(BertConfig()))
    assert abs(c["non_embedding"] - 4.7e6) / 4.7e6 < 0.10, c
    assert c["embedding"] == 16000 * 256 + 16000

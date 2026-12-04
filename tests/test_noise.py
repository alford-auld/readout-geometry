import time

import numpy as np
import pytest

from phase_encoder.config import (KIND_CLEAN, KIND_MASK, KIND_RANDOM, KIND_SYNONYM, KIND_TYPO, MASK_ID, N_SPECIAL,
                                  PAD_ID, NoiseConfig)
from phase_encoder.noise import Corruptor, build_synonym_table, build_typo_table, osa_distance

V = 1000


def _tables(cover=0.5, seed=0):
    """Synthetic tables: a fraction `cover` of tokens has 1..8 valid neighbours."""
    rng = np.random.default_rng(seed)
    tabs = []
    for _ in range(2):
        t = np.full((V, 8), -1, np.int32)
        for i in range(N_SPECIAL, V):
            if rng.random() < cover:
                k = rng.integers(1, 9)
                c = rng.choice(np.arange(N_SPECIAL, V), size=k + 1, replace=False)
                t[i, :k] = c[c != i][:k]
        tabs.append(t)
    return tabs


def _batch(B=512, L=128, seed=1):
    rng = np.random.default_rng(seed)
    lens = rng.integers(8, L + 1, size=B)
    pm = np.arange(L)[None] < lens[:, None]
    ids = np.where(pm, rng.integers(N_SPECIAL, V, size=(B, L)), PAD_ID).astype(np.int32)
    return ids, pm


def test_osa_distance():
    assert osa_distance("cat", "cat") == 0
    assert osa_distance("cat", "act") == 1
    assert osa_distance("cat", "cart") == 1
    assert osa_distance("cat", "dog", cap=3) == 3
    assert osa_distance("kitten", "sitting") == 3
    assert osa_distance("abcdef", "a", cap=2) == 3


def test_typo_table_toy():
    vocab = ["[PAD]", "[UNK]", "[MASK]", "[CLS]", "[SEP]",
             "▁cat", "▁cart", "▁act", "▁bat", "cat", "▁dog", "▁house", "▁horse", "▁hose", "▁hous", ",", ".", "▁2", "▁3", "▁("]
    t = build_typo_table(vocab)
    tid = {w: i for i, w in enumerate(vocab)}
    nb = lambda w: [vocab[j] for j in t[tid[w]] if j >= 0]
    assert t.shape == (len(vocab), 8) and t.dtype == np.int32
    assert set(nb("▁cat")) == {"▁cart", "▁act", "▁bat"}  # "cat" is continuation class, "▁dog" too far
    assert "cat" not in nb("▁cat") and nb("cat") == []
    assert nb("▁house")[:2] == ["▁horse", "▁hous"] or set(nb("▁house")[:3]) >= {"▁horse", "▁hous", "▁hose"}
    # distance-1 neighbours come before distance-2 ones
    h = nb("▁house")
    d = [osa_distance("house", w[1:]) for w in h]
    assert d == sorted(d) and max(d) <= 2
    assert nb(",") == ["."] and nb(".") == [","]
    assert nb("▁2") == ["▁3"] and nb("▁(") == []  # digits and punctuation are separate classes
    assert (t[:N_SPECIAL] == -1).all()
    for i in range(len(vocab)):
        assert i not in t[i]
    # frequency ordering within a distance
    freq = np.ones(len(vocab))
    freq[tid["▁bat"]] = 100
    t2 = build_typo_table(vocab, freq=freq)
    assert vocab[t2[tid["▁cat"], 0]] == "▁bat"


def test_synonym_table_with_fake_wordnet():
    class L:
        def __init__(self, n): self._n = n
        def name(self): return self._n

    class S:
        def __init__(self, *ns): self._l = [L(n) for n in ns]
        def lemmas(self): return self._l

    class WN:
        db = {"big": [S("big", "large", "great_big"), S("bad", "big")], "large": [S("large", "big")]}
        def synsets(self, w): return self.db.get(w, [])

    vocab = ["[PAD]", "[UNK]", "[MASK]", "[CLS]", "[SEP]", "▁big", "▁large", "▁Big", "▁Large", "big", "▁bad"]
    t = build_synonym_table(vocab, wordnet=WN())
    tid = {w: i for i, w in enumerate(vocab)}
    nb = lambda w: [vocab[j] for j in t[tid[w]] if j >= 0]
    assert nb("▁big") == ["▁large", "▁bad"]
    assert nb("▁Big") == ["▁Large"]           # case carried; "▁Bad" not in vocab
    assert nb("big") == []                      # continuation pieces never qualify
    assert nb("▁large") == ["▁big"]


def test_corruptor_invariants():
    typo, syn = _tables()
    corr = Corruptor(typo, syn, V, NoiseConfig())
    ids, pm = _batch()
    rng = np.random.default_rng(0)
    c = corr.corrupt(ids, pm, rng)
    assert c.ids.dtype == np.int32 and c.kind.dtype == np.int8 and c.loss_mask.dtype == bool
    assert c.weight.dtype == np.float32 and c.p.dtype == np.float32 and c.p.shape == (ids.shape[0],)
    assert ((c.p >= 0.05) & (c.p <= 0.8)).all()
    corrupted = c.kind != KIND_CLEAN
    # padding untouched
    assert (c.ids[~pm] == PAD_ID).all() and (c.kind[~pm] == KIND_CLEAN).all()
    assert not c.loss_mask[~pm].any() and (c.weight[~pm] == 0).all()
    # clean positions unchanged; masks hold MASK_ID; replacements are regular tokens != original
    assert (c.ids[~corrupted] == ids[~corrupted]).all()
    assert (c.ids[c.kind == KIND_MASK] == MASK_ID).all()
    repl = corrupted & (c.kind != KIND_MASK)
    assert (c.ids[repl] >= N_SPECIAL).all() and (c.ids[repl] < V).all()
    assert (c.ids[repl] != ids[repl]).all()
    # typo/synonym replacements come from the tables
    for kind, tab in ((KIND_TYPO, typo), (KIND_SYNONYM, syn)):
        b, l = np.nonzero(c.kind == kind)
        assert len(b) > 0
        assert (tab[ids[b, l]] == c.ids[b, l][:, None]).any(1).all()
    # realized corruption fraction tracks p per span
    frac = corrupted.sum(1) / pm.sum(1)
    assert np.corrcoef(frac, c.p)[0, 1] > 0.95
    assert abs((frac - c.p).mean()) < 0.01
    # loss mask: all corrupted plus ~10% of clean real positions
    assert c.loss_mask[corrupted].all()
    clean = pm & ~corrupted
    assert abs(c.loss_mask[clean].mean() - 0.10) < 0.01
    # weights
    w_mask = np.minimum(1 / c.p, 10.0)
    bm, lm = np.nonzero(c.kind == KIND_MASK)
    np.testing.assert_allclose(c.weight[bm, lm], w_mask[bm], rtol=1e-6)
    other = c.loss_mask & (c.kind != KIND_MASK)
    assert (c.weight[other] == 1).all() and (c.weight[~c.loss_mask] == 0).all()


def test_type_shares_full_coverage():
    """With full table coverage, the realized mix equals the configured mix."""
    typo = np.tile(np.arange(N_SPECIAL, N_SPECIAL + 8, dtype=np.int32), (V, 1))
    typo[N_SPECIAL:N_SPECIAL + 8] = np.arange(N_SPECIAL + 8, N_SPECIAL + 16)  # avoid self entries
    corr = Corruptor(typo, typo.copy(), V, NoiseConfig())
    ids, pm = _batch(B=2048)
    c = corr.corrupt(ids, pm, np.random.default_rng(5))
    k = c.kind[c.kind != KIND_CLEAN]
    shares = np.bincount(k, minlength=5)[1:] / k.size
    np.testing.assert_allclose(shares, [0.30, 0.25, 0.15, 0.30], atol=0.01)


def test_fallback_chain_when_no_entry():
    typo, syn = _tables(cover=0.5)
    corr = Corruptor(typo, syn, V, NoiseConfig())
    ids, pm = _batch(B=2048)
    c = corr.corrupt(ids, pm, np.random.default_rng(2))
    nt = (typo >= 0).sum(1)
    ns = (syn >= 0).sum(1)
    assert (nt[ids[c.kind == KIND_TYPO]] > 0).all() and (ns[ids[c.kind == KIND_SYNONYM]] > 0).all()
    k = c.kind[c.kind != KIND_CLEAN]
    shares = np.bincount(k, minlength=5)[1:] / k.size
    # synonym draws without an entry fall back to typo; typo draws without an entry to random
    ht, hs = nt[ids[pm]] > 0, ns[ids[pm]] > 0
    exp_syn = 0.25 * hs.mean()
    exp_typo = 0.30 * ht.mean() + 0.25 * (ht & ~hs).mean()
    exp_rand = 0.15 + 0.30 * (~ht).mean() + 0.25 * (~ht & ~hs).mean()
    np.testing.assert_allclose(shares, [exp_typo, exp_syn, exp_rand, 0.30], atol=0.015)
    d, r = corr.stats["drawn"], corr.stats["realized"]
    assert d.sum() == r.sum() == k.size


def test_specials_never_produced_or_corrupted():
    typo, syn = _tables()
    typo[10, :3] = [0, 2, 10]  # specials and self are sanitized away
    corr = Corruptor(typo, syn, V, NoiseConfig(p_min=0.8, p_max=0.8))
    ids, pm = _batch()
    ids[:, 0] = 1  # UNK is corruptible
    ids[:, 1] = MASK_ID
    c = corr.corrupt(ids, pm, np.random.default_rng(1))
    repl = (c.kind != KIND_CLEAN) & (c.kind != KIND_MASK)
    assert (c.ids[repl] >= N_SPECIAL).all()
    assert (c.kind[:, 1] == KIND_CLEAN).all() and (c.ids[:, 1] == MASK_ID).all()
    assert (c.kind[:, 0] != KIND_CLEAN).any()


def test_fixed_p():
    typo, syn = _tables()
    corr = Corruptor(typo, syn, V, NoiseConfig(fixed_p=0.15))
    ids, pm = _batch(B=1024)
    c = corr.corrupt(ids, pm, np.random.default_rng(3))
    assert (c.p == np.float32(0.15)).all()
    assert abs((c.kind != KIND_CLEAN)[pm].mean() - 0.15) < 0.005
    assert (c.weight[c.loss_mask] == 1).all() and (c.weight[~c.loss_mask] == 0).all()


def test_determinism_and_speed():
    typo, syn = _tables()
    corr = Corruptor(typo, syn, V, NoiseConfig())
    ids, pm = _batch(B=64)
    a = corr.corrupt(ids, pm, np.random.default_rng(7))
    b = corr.corrupt(ids, pm, np.random.default_rng(7))
    for x, y in zip(a, b):
        assert (x == y).all()
    rng = np.random.default_rng(0)
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        corr.corrupt(ids, pm, rng)
        ts.append(time.perf_counter() - t0)
    assert np.median(ts) < 0.01  # target is < 2 ms; loose bound for loaded CI machines

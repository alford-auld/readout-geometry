"""Evaluation suite: ECE, window evaluation and masks, rank statistics, the MH sampler's invariance on
a toy pseudo-energy, the PSE trace, the c-channel mechanism under zero_c, and report generation.
Fast, no network, tiny random-weight models."""
import itertools
import json

import mlx.core as mx
import numpy as np
import pytest
import scipy.stats
from mlx.utils import tree_flatten, tree_unflatten

from baselines.bert import BertConfig, BertSmall
from baselines.common import attention_mask
from phase_encoder.config import N_SPECIAL, ModelConfig, TrainConfig
from phase_encoder.eval.common import (bootstrap_ci, clone_with, ece_bins, partial_spearman,
                                       pse_trace, rankdata, spearman, write_eval)
from phase_encoder.eval.hypotheses import corr_channel_shift, window_stats
from phase_encoder.eval.report import build_report
from phase_encoder.eval.sampling import metropolis_hastings, mh_log_accept, sample_categorical
from phase_encoder.model import PhaseSpaceEncoder, attention_allowed

V = 64
WINDOWS = (0, 1, 2, 4, 8, 16, 32, 128)


def tiny_cfg(**kw):
    m = dict(vocab_size=V, n_modes=16, n_blocks=2, n_heads=4, head_dim=8, hidden_mult=4,
             film_rank=4, max_len=32, n_probes=2)
    m.update(kw)
    return TrainConfig(model=ModelConfig(**m), seq_len=32, act_checkpoint=False, compile=False)


def tiny_pse(seed=0, scale=0.3, **kw):
    mx.random.seed(seed)
    cfg = tiny_cfg(**kw)
    model = PhaseSpaceEncoder(cfg.model)
    rng = np.random.default_rng(seed)
    flat = tree_flatten(model.trainable_parameters())
    model.update(tree_unflatten([(k, v + mx.array(rng.normal(size=v.shape).astype(np.float32) * scale))
                                 for k, v in flat]))
    mx.eval(model.parameters())
    model.eval()
    return model, cfg


def tiny_batch(seed=0, B=3, L=20):
    rng = np.random.default_rng(seed)
    ids = rng.integers(N_SPECIAL, V, size=(B, L)).astype(np.int32)
    pm = np.ones((B, L), dtype=bool)
    pm[1, 15:] = False
    pm[2, 8:] = False
    ids[~pm] = 0
    return ids, pm


# ------------------------------------------------------------------------------------------------
# ECE
# ------------------------------------------------------------------------------------------------

def test_ece_perfectly_calibrated():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 400_000)
    correct = rng.uniform(0, 1, conf.size) < conf
    r = ece_bins(conf, correct, 15)
    assert r["ece"] < 0.005
    assert sum(r["count"]) == conf.size and len(r["count"]) == 15
    for mc, acc in zip(r["mean_conf"], r["accuracy"]):
        assert abs(mc - acc) < 0.01


def test_ece_maximally_miscalibrated():
    assert ece_bins(np.ones(1000), np.zeros(1000))["ece"] == pytest.approx(1.0)
    # confidence 0 (bin 0) but always right: also maximal
    assert ece_bins(np.zeros(1000), np.ones(1000))["ece"] == pytest.approx(1.0)
    # constant 0.9 confidence at 50% accuracy
    c = np.full(1000, 0.9)
    assert ece_bins(c, np.arange(1000) % 2 == 0)["ece"] == pytest.approx(0.4)


def test_ece_bin_edges():
    r = ece_bins(np.array([0.0, 1 / 15, 0.5, 1.0]), np.array([1, 1, 1, 1]), 15)
    assert r["count"][0] == 2 and r["count"][7] == 1 and r["count"][14] == 1


# ------------------------------------------------------------------------------------------------
# Rank statistics
# ------------------------------------------------------------------------------------------------

def test_rankdata_and_spearman_against_scipy():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = int(rng.integers(5, 300))
        x = rng.integers(0, 10, n).astype(float)               # many ties
        y = x + rng.normal(size=n) * rng.uniform(0.1, 5)
        np.testing.assert_allclose(rankdata(x), scipy.stats.rankdata(x))
        assert spearman(x, y) == pytest.approx(scipy.stats.spearmanr(x, y).statistic, abs=1e-12)


def test_partial_spearman():
    rng = np.random.default_rng(2)
    z = rng.normal(size=5000)
    x = z + 0.3 * rng.normal(size=5000)
    y = z + 0.3 * rng.normal(size=5000)
    assert spearman(x, y) > 0.8
    assert abs(partial_spearman(x, y, z)) < 0.05             # explained by the confounder
    # against residual correlation of ranks
    rx, ry, rz = (scipy.stats.rankdata(a) for a in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    assert partial_spearman(x, y, z) == pytest.approx(np.corrcoef(res(rx), res(ry))[0, 1], abs=1e-9)


def test_bootstrap_ci_covers_mean():
    x = np.random.default_rng(3).normal(1.0, 1.0, 400)
    m, lo, hi = bootstrap_ci(x)
    assert lo < m < hi and lo < 1.0 < hi and hi - lo < 0.4


# ------------------------------------------------------------------------------------------------
# Windows / entropy
# ------------------------------------------------------------------------------------------------

def test_window_masks_monotone():
    pm = mx.array(tiny_batch(0, B=3, L=40)[1])
    prev_pse = prev_bert = None
    for k in WINDOWS:
        a = np.array(attention_allowed(pm, k))
        b = np.array(attention_mask(pm, k)) == 0
        if prev_pse is not None:
            assert (a >= prev_pse).all() and (b >= prev_bert).all()
        prev_pse, prev_bert = a, b
    # k = 0: only the diagonal (PSE always allows i == i)
    a0 = np.array(attention_allowed(pm, 0))[0, 0]
    assert (a0 == np.eye(40, dtype=bool)).all()
    # k >= L - 1 equals no window
    assert (np.array(attention_allowed(pm, 128)) == np.array(attention_allowed(pm, None))).all()


@pytest.mark.parametrize("kind", ["pse", "bert"])
def test_window_stats_shape_and_range(kind):
    ids, pm = tiny_batch(4)
    if kind == "pse":
        model, _ = tiny_pse()
    else:
        mx.random.seed(0)
        model = BertSmall(BertConfig(vocab_size=V, d_model=32, n_layers=2, n_heads=4, d_ff=64,
                                     max_len=32, dropout=0.0))
        mx.eval(model.parameters())
        model.eval()
    r = window_stats(model, kind, ids, pm, WINDOWS)
    for k in ("entropy", "p_true", "acc"):
        assert r[k].shape == (3, len(WINDOWS))
        assert np.isfinite(r[k]).all()
    assert (r["entropy"] >= -1e-5).all() and (r["entropy"] <= np.log(V) + 1e-4).all()
    assert ((r["p_true"] >= 0) & (r["p_true"] <= 1)).all()
    # a window covering the whole span gives the full-attention result
    full = window_stats(model, kind, ids, pm, (None,))
    np.testing.assert_allclose(r["entropy"][:, -1], full["entropy"][:, 0], rtol=1e-5, atol=1e-5)
    # windows matter (span longer than 2)
    assert np.abs(r["entropy"][:, 0] - r["entropy"][:, -1]).max() > 1e-4


# ------------------------------------------------------------------------------------------------
# PSE trace and the correlation channel
# ------------------------------------------------------------------------------------------------

def test_trace_matches_encode():
    model, _ = tiny_pse()
    ids, pm = map(mx.array, tiny_batch(1))
    tr = pse_trace(model, ids, pm, cov_mode="exact")
    st = model.encode(ids, pm, cov_mode="exact")
    for x, y in zip(tr["after_B"][-1], st):
        np.testing.assert_allclose(np.array(x), np.array(y), rtol=1e-6, atol=1e-6)
    tr = pse_trace(model, ids, pm, attn_window=2, cov_mode="exact")
    st = model.encode(ids, pm, attn_window=2, cov_mode="exact")
    np.testing.assert_allclose(np.array(tr["after_B"][-1].a), np.array(st.a), rtol=1e-6, atol=1e-6)


def test_corr_channel_zero_under_zero_c():
    model, cfg = tiny_pse()
    ids, pm = map(mx.array, tiny_batch(2))
    kind = mx.array(np.random.default_rng(0).integers(0, 5, ids.shape))
    r = corr_channel_shift(model, ids, pm, kind)
    zc, _ = clone_with(model, cfg, zero_c=True)
    rz = corr_channel_shift(zc, ids, pm, kind)
    tot = sum(v[0] for v in r.values())
    totz = sum(v[0] for v in rz.values())
    assert tot > 1e-3 and totz == 0.0
    assert sum(v[3] for v in r.values()) == int(np.array(pm).sum())


# ------------------------------------------------------------------------------------------------
# MH sampler
# ------------------------------------------------------------------------------------------------

def _toy():
    """3 sites, 3 tokens. A random joint P; pseudo-energy E(x) = -sum_i log P(x_i | x_-i) from its
    exact conditionals; MH target pi ~ exp(-E). Proposal q: a fixed, deliberately skewed per-site
    distribution (like the independent-collapse posterior)."""
    K, S = 3, 3
    rng = np.random.default_rng(7)
    P = rng.dirichlet(np.ones(K ** S) * 3.0).reshape(K, K, K)
    states = np.array(list(itertools.product(range(K), repeat=S)))

    def E_of(x):
        e = 0.0
        for i in range(S):
            idx = list(x)
            row = []
            for v in range(K):
                idx[i] = v
                row.append(P[tuple(idx)])
            e -= np.log(P[tuple(x)] / np.sum(row))
        return e

    E_tab = np.array([E_of(s) for s in states]).reshape(K, K, K)
    pi = np.exp(-E_tab.ravel())
    pi /= pi.sum()
    logq = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.3, 0.5, 0.2]]))
    energy_fn = lambda X: E_tab[X[:, 0], X[:, 1], X[:, 2]]
    return K, S, states, E_tab, pi, logq, energy_fn


def test_mh_kernel_exactly_stationary():
    K, S, states, E_tab, pi, logq, _ = _toy()
    T = np.zeros((K ** S, K ** S))
    for a, x in enumerate(states):
        for s in range(S):
            for v in range(K):
                y = x.copy()
                y[s] = v
                b = int(np.ravel_multi_index(tuple(y), (K,) * S))
                la = mh_log_accept(E_tab[tuple(x)], E_tab[tuple(y)], logq[s, x[s]], logq[s, v])
                p = (1 / S) * np.exp(logq[s, v]) * min(1.0, np.exp(la))
                T[a, b] += p
                T[a, a] += (1 / S) * np.exp(logq[s, v]) - p
    np.testing.assert_allclose(T.sum(1), 1.0, atol=1e-12)
    np.testing.assert_allclose(pi @ T, pi, atol=1e-12)


def test_mh_sampler_leaves_target_invariant():
    K, S, states, E_tab, pi, logq, energy_fn = _toy()
    # the target is far from what the proposal alone would give (so the test has power)
    q = np.exp(logq)
    prod_q = np.array([q[0, a] * q[1, b] * q[2, c] for a, b, c in states])
    assert 0.5 * np.abs(prod_q - pi).sum() > 0.2
    rng = np.random.default_rng(0)
    C = 40_000
    x0 = states[rng.choice(len(states), size=C, p=pi)]
    x, E, st = metropolis_hastings(x0, np.arange(S), logq, energy_fn, 5, rng)
    np.testing.assert_allclose(E, energy_fn(x))
    counts = np.bincount(np.ravel_multi_index(x.T, (K,) * S), minlength=K ** S)
    chi = scipy.stats.chisquare(counts, pi * C)
    assert chi.pvalue > 1e-3, chi
    assert 0.0 < st["move_rate"] < 1.0
    # from a point mass the chain converges to pi
    x1, _, _ = metropolis_hastings(np.zeros((C, S), dtype=np.int64), np.arange(S), logq, energy_fn, 300, rng)
    c1 = np.bincount(np.ravel_multi_index(x1.T, (K,) * S), minlength=K ** S)
    assert scipy.stats.chisquare(c1, pi * C).pvalue > 1e-3
    # without the Hastings correction the same chi-square test rejects (power check)
    # omitting q_s(x_s)/q_s(v) is the same chain as the correct sampler for exp(-E) * prod_s q_s
    E_wrong = lambda X: energy_fn(X) - logq[np.arange(S), X].sum(1)
    x2, _, _ = metropolis_hastings(x0, np.arange(S), logq, E_wrong, 30, rng)
    c2 = np.bincount(np.ravel_multi_index(x2.T, (K,) * S), minlength=K ** S)
    assert scipy.stats.chisquare(c2, pi * C).pvalue < 1e-6


def test_sample_categorical():
    rng = np.random.default_rng(0)
    p = np.array([0.1, 0.6, 0.3])
    lp = np.log(np.broadcast_to(p, (50_000, 3)))
    c = np.bincount(sample_categorical(lp, rng), minlength=3) / 50_000
    np.testing.assert_allclose(c, p, atol=0.01)
    lp2 = np.array([[-np.inf, 0.0, -np.inf]] * 10)
    assert (sample_categorical(lp2, rng) == 1).all()


# ------------------------------------------------------------------------------------------------
# Report
# ------------------------------------------------------------------------------------------------

def test_report_with_fake_run_and_missing_pieces(tmp_path):
    run = tmp_path / "runs" / "fake"
    run.mkdir(parents=True)
    (run / "config.yaml").write_text("model_type: pse\n")
    lines = [{"setup": True, "model_type": "pse", "total_steps": 100}]
    for s in (20, 40, 60):
        lines.append({"step": s, "loss": 5.0, "hbar": 1.0 - s / 1000, "sigma_m": 0.5,
                      "hbar_over_sigma_m2": 4.0 - s / 100, "violations_total": 0})
    lines.append({"eval": True, "step": 60, "tokens": 1000, "tok_nll": 3.25, "tok_acc": 0.5,
                  "acc_typo": 0.125, "hbar": 0.94, "hbar_over_sigma_m2": 3.4, "hbar_over_nn2": 0.01,
                  "rec_loss": 7.0, "sent_acc": 0.9})
    (run / "log.jsonl").write_text("\n".join(json.dumps(l) for l in lines) + "\n")

    class M:
        ckpt_info = {"checkpoint": "x/ckpt/final", "checkpoint_step": 60}

    write_eval(run, "h2", M(), "pse", {"n_spans": 3},
               {"windows": [0, 1, 128],
                "entropy": [{"mean": 1.0, "lo": 0.9, "hi": 1.1, "n": 3}, {"mean": 1.5, "lo": 1.4, "hi": 1.6, "n": 3},
                            {"mean": 2.0, "lo": 1.9, "hi": 2.1, "n": 3}],
                "p_true": [{"mean": 0.5, "lo": 0.4, "hi": 0.6, "n": 3}] * 3,
                "acc": [{"mean": 0.5, "lo": 0.4, "hi": 0.6, "n": 3}] * 3,
                "entropy_minus_k0": [{"mean": 0.0, "lo": 0.0, "hi": 0.0}] * 3,
                "entropy_trend_spearman": 1.0, "frac_spans_entropy_max_gt_k0": 1.0})
    missing = tmp_path / "runs" / "does_not_exist"
    out = tmp_path / "report"
    p = build_report([(run, "FAKE"), (missing, "GHOST")], controls=[(run, "c0")],
                     ablations=[(missing, "abl")], out_dir=out)
    text = p.read_text()
    assert "not run" in text
    assert "3.25" in text and "0.125" in text                     # from the log, not invented
    assert "| GHOST |" in text
    assert (out / "fig" / "h2_entropy.png").exists()
    assert (out / "fig" / "h1_hbar.png").exists()
    assert not (out / "fig" / "h6_reliability.png").exists()
    # H5 for the fake run: not run (no file), never a number
    h5 = text.split("## H5")[1].split("##")[0]
    fake_row = [l for l in h5.splitlines() if l.startswith("| FAKE |")][0]
    assert fake_row.count("not run") == 6

"""S1 experiment pieces on a tiny random T5 (CPU, no network)."""
import numpy as np
import pytest
import torch
from transformers import T5Config

from codebook_geometry import stats
from codebook_geometry.experiments import s1_duality as s1
from codebook_geometry.models import from_config
from codebook_geometry.pairing import fit_correspondence

V = 60


def tiny(dtype=torch.float64):
    cfg = T5Config(vocab_size=V, d_model=16, d_kv=4, d_ff=32, num_layers=2, num_decoder_layers=2,
                   num_heads=4, feed_forward_proj="gated-gelu", decoder_start_token_id=0,
                   pad_token_id=0, eos_token_id=1, tie_word_embeddings=False,
                   attn_implementation="eager")
    cm = from_config(cfg, seed=0, dtype=dtype)
    # give the random model peaked-but-not-deterministic predictions
    with torch.no_grad():
        cm.model.lm_head.weight.mul_(0.3)
    return cm


def src():
    g = torch.Generator().manual_seed(1)
    x = torch.randint(2, V, (1, 7), generator=g)
    return x, torch.ones_like(x)


def test_decoder_inputs_embeds_reproduce_ids():
    for dtype in (torch.float32, torch.float64):
        cm = tiny(dtype)
        x, m = src()
        y = torch.tensor([[0, 5, 9, 3, 17, 2]])
        H = cm.encode(x, m)
        z_ids = cm.decode(H, m, y)
        z_emb = s1.decode_embeds(cm, H, m, cm.E[y])
        torch.testing.assert_close(z_emb, z_ids, rtol=0, atol=0)
        # batched with broadcast H
        z_b = s1.decode_embeds(cm, H, m, cm.E[y].repeat(3, 1, 1))
        torch.testing.assert_close(z_b[2], z_ids[0], rtol=1e-12 if dtype == torch.float64 else 1e-5,
                                   atol=1e-12 if dtype == torch.float64 else 1e-5)
        torch.testing.assert_close(cm.logits(z_emb), cm.hf_logits(x, m, y), rtol=0, atol=0)


def test_cluster_mean_ci_matches_stats():
    rng = np.random.default_rng(0)
    v = rng.exponential(size=300)
    g = rng.integers(0, 40, 300)
    a = s1.cluster_mean_ci(v, g, n_boot=300, seed=5)
    b = stats.bootstrap_ci(v, stat=np.mean, n_boot=300, seed=5, groups=g)
    assert a.estimate == pytest.approx(b.estimate)
    assert a.lo == pytest.approx(b.lo, rel=1e-10) and a.hi == pytest.approx(b.hi, rel=1e-10)


def test_s11_recovers_planted_map():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(400, 8))
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    E = 2.0 * W @ Q + 0.01 * rng.normal(size=(400, 8))
    g = np.ones(8)
    out = s1.s11_correspondence(E, W, g, {"all": None, "half": np.arange(200)}, n_perm=2, seed=0,
                                keep_fits={("all", "raw", True, "lstsq")})
    fits = {(f["direction"], f["rows"], f["coords"], f["center"], f["method"]): f for f in out["fits"]}
    f = fits[("E~W_U M", "all", "raw", True, "scaled_orthogonal")]
    assert f["r2_test"] > 0.99 and f["perm_r2_test_mean"] < 0.1
    assert f["map"]["dist_scaled_orthogonal"] < 0.01
    assert fits[("W_U~E N", "all", "raw", True, "lstsq")]["r2_test"] > 0.99
    assert ("all", "raw", True, "lstsq") in out["kept"]
    assert out["cosines"]["all/raw/after_lstsq_centred_test"]["mean"] > 0.99


def _builder(cm):
    E, W = cm.E, cm.W_U
    fl = fit_correspondence(E, W, method="lstsq", test_frac=0.0)
    fs = fit_correspondence(E, W, method="scaled_orthogonal", test_frac=0.0)
    uni = np.full(V, 1.0 / V)
    return s1.SoftInputBuilder(E, W, fl, fs, np.arange(2, V), uni, float(E.norm(dim=1).mean()))


def test_builder_conditions():
    cm = tiny()
    b = _builder(cm)
    p = torch.softmax(torch.randn(3, V, dtype=torch.float64), -1)
    z = torch.randn(3, 16, dtype=torch.float64)
    hard = p.argmax(-1)
    c = b.build(p, z, hard, torch.Generator().manual_seed(0))
    assert set(c) == set(s1.CONDITIONS)
    torch.testing.assert_close(c["a_mix"], p @ cm.E)
    torch.testing.assert_close(c["d_hard"], cm.E[hard])
    torch.testing.assert_close(c["c_latent"], z)
    torch.testing.assert_close(c["c_latent_rescaled"].norm(dim=1), torch.full((3,), b.target_norm,
                                                                               dtype=torch.float64))
    torch.testing.assert_close(s1.SoftInputBuilder.topk_mix(p, cm.E, V), p @ cm.E)
    torch.testing.assert_close(s1.SoftInputBuilder.topk_mix(p, cm.E, 1), cm.E[hard])
    eta = p @ cm.W_U
    torch.testing.assert_close(c["b_eta"], (eta - b.mx) @ b.M + b.my)
    torch.testing.assert_close(c["b_eta_inv"], (eta - b.mx) @ torch.linalg.inv(b.M) + b.my)


def test_soft_input_sentence_against_direct_computation():
    cm = tiny()
    b = _builder(cm)
    x, m = src()
    out = cm.greedy(x, m, max_new_tokens=6)
    steps, rows = s1.soft_input_sentence(cm, b, x, m, out, r2_k=V, r2_mass=1.0, max_tokens=40,
                                         gen=torch.Generator().manual_seed(0))
    D, _ = cm.teacher_forcing(out)
    T = D.shape[1]
    assert T >= 3 and len(steps) == T - 1
    H = cm.encode(x, m)
    lp0 = torch.log_softmax(cm.logits(cm.decode(H, m, D))[0], -1)
    # d_hard is the hard reference itself
    for r in rows:
        if r[1] == "d_hard":
            assert r[3] < 1e-10 and r[5] >= 0
    # a_mix at position i and offset o, recomputed directly
    i = 2
    p_prev = lp0[i - 1].exp()
    X = cm.E[D[0]].clone()
    X[i] = p_prev @ cm.E
    lp = torch.log_softmax(cm.logits(s1.decode_embeds(cm, H, m, X[None]))[0], -1)
    # R2 exact (full vocabulary, mass 1)
    mix = torch.zeros_like(lp0)
    for u in range(V):
        Xu = cm.E[D[0]].clone()
        Xu[i] = cm.E[u]
        mix += p_prev[u] * torch.softmax(cm.logits(s1.decode_embeds(cm, H, m, Xu[None]))[0], -1)
    lr2 = mix.log()
    for o in range(min(4, T - i)):
        got = [r for r in rows if r[0] == i and r[1] == "a_mix" and r[2] == o][0]
        kl1 = float((lp0[i + o].exp() * (lp0[i + o] - lp[i + o])).sum())
        kl1r = float((lp[i + o].exp() * (lp[i + o] - lp0[i + o])).sum())
        kl2 = float((lr2[i + o].exp() * (lr2[i + o] - lp[i + o])).sum())
        assert got[3] == pytest.approx(kl1, abs=1e-9)
        assert got[4] == pytest.approx(kl1r, abs=1e-9)
        assert got[5] == pytest.approx(kl2, abs=1e-9)
        assert got[7] == float(lp[i + o].argmax() == lp0[i + o].argmax())
    st = [s for s in steps if s["i"] == i][0]
    assert st["r2_cover"] == pytest.approx(1.0) and st["r2_k"] > 1 and st["entropy_prev"] > 0.05
    assert st["entropy_prev"] == pytest.approx(float(-(p_prev * lp0[i - 1]).sum()))
    # no row looks past the end of the sequence
    assert max(r[0] + r[2] for r in rows) <= T - 1


def test_r2_truncation_and_summary():
    import pandas as pd

    cm = tiny()
    b = _builder(cm)
    all_steps, all_rows = [], []
    for k in range(4):
        g = torch.Generator().manual_seed(k)
        x = torch.randint(2, V, (1, 6), generator=g)
        m = torch.ones_like(x)
        out = cm.greedy(x, m, max_new_tokens=5)
        steps, rows = s1.soft_input_sentence(cm, b, x, m, out, r2_k=4, r2_mass=0.5, max_tokens=30)
        assert all(1 <= s["r2_k"] <= 4 for s in steps)
        all_steps += [{"task": "t", "sent": k, **s} for s in steps]
        all_rows += [("t", k) + r for r in rows]
    sdf = pd.DataFrame(all_steps)
    rdf = pd.DataFrame(all_rows, columns=["task", "sent", "i", "cond", "offset", "kl_r1", "kl_r1_rev",
                                          "kl_r2", "kl_r2_rev", "top1_r1", "top1_r2"])
    summ = s1.summarize(rdf, sdf, n_boot=50)
    assert summ["strata"]["t/all"]["n_steps"] == len(sdf)
    n3 = sum(summ["strata"][f"t/T{j}"]["n_steps"] for j in (1, 2, 3))
    assert n3 == len(sdf)
    md = s1.s12_tables(summ)
    assert "KL(R1 ‖ soft)" in md


def test_prefix_cache_decode_matches_full():
    cm = tiny()
    x, m = src()
    H = cm.encode(x, m)
    y = torch.tensor([[0, 5, 9, 3, 17, 2, 8, 11]])
    X = cm.E[y]
    z_full, cache = s1.decode_embeds(cm, H, m, X, return_cache=True)
    for i in (1, 3, 6):
        Xs = X[:, i:i + 4].repeat(3, 1, 1)
        Xs[1, 0] = cm.E[40]                     # a perturbed row in the same batch
        z = s1.decode_embeds(cm, H, m, Xs, prefix_cache=cache.self_attention_cache, prefix_len=i)
        torch.testing.assert_close(z[0], z_full[0, i:i + 4], rtol=0, atol=1e-12)
        Xp = X.clone()
        Xp[0, i] = cm.E[40]
        zp = s1.decode_embeds(cm, H, m, Xp)
        torch.testing.assert_close(z[1], zp[0, i:i + 4], rtol=0, atol=1e-12)

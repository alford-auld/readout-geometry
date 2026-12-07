import json

import numpy as np
import pytest
import torch
from transformers import T5Config

from codebook_geometry import pairing as pg
from codebook_geometry.experiments import s5_pairings as s5
from codebook_geometry.models import from_config

V = 40


def tiny(seed=0):
    c = T5Config(vocab_size=V, d_model=24, d_kv=4, d_ff=32, num_layers=2, num_decoder_layers=2,
                 num_heads=3, feed_forward_proj="gated-gelu", decoder_start_token_id=0, pad_token_id=0,
                 eos_token_id=1, tie_word_embeddings=False, attn_implementation="eager")
    cm = from_config(c, seed=seed, dtype=torch.float32)
    # non-trivial layer-norm gains so that folding matters
    g = torch.Generator().manual_seed(seed + 7)
    for mod in cm.model.modules():
        if type(mod).__name__ == "T5LayerNorm":
            mod.weight.data = 0.5 + torch.rand(mod.weight.shape, generator=g)
    return cm


@pytest.fixture(scope="module")
def cm():
    return tiny()


def test_fold_matches_bilinear_form(cm):
    """folded B = diag(g) B_raw diag(g) for self-attention; Q-side only for cross."""
    for stack, kind, layer in [("encoder", "self", 1), ("decoder", "cross", 0)]:
        Wq_r, Wk_r = s5.head_weights(cm, stack, kind, layer, "raw")
        Wq_f, Wk_f = s5.head_weights(cm, stack, kind, layer, "folded")
        gq, gk = s5.module_gains(cm, stack, kind, layer)
        Br = Wq_r[0].T @ Wk_r[0]
        Bf = Wq_f[0].T @ Wk_f[0]
        Dk = np.diag(gk) if gk is not None else np.eye(len(gq))
        np.testing.assert_allclose(Bf, np.diag(gq) @ Br @ Dk, rtol=1e-6, atol=1e-8)
    assert gk is None  # cross: K reads the final-normed H, nothing folded


def test_part1_schema(cm):
    rows = s5.part1(cm, "x")
    assert len(rows) == (2 + 2 + 2) * 3 * 2      # modules * heads * variants
    for r in rows:
        assert {"type", "layer", "head", "variant", "ratio", "norm_S", "norm_Omega"} <= set(r)
        assert r["ratio"] > 0


def test_gaussian_ratio_near_one():
    g = s5.gaussian_ratio(8, 64, n_mc=200, seed=0)
    assert abs(g["mc_mean"] - g["analytic"]) < 0.02
    assert 0.95 < g["analytic"] < 1.0


def test_omega_stats():
    st = s5.omega_stats(np.array([2.0, 1.0, 1.0, 0.5]), ms=(1, 2))
    w2 = np.array([4, 1, 1, .25])
    assert st["pr"] == pytest.approx(w2.sum() ** 2 / (w2 ** 2).sum())
    assert st["share_1"] == pytest.approx(4 / w2.sum())
    assert st["gap_1"] == pytest.approx(2.0) and st["gap_2"] == pytest.approx(1.0)


def test_span_baseline_matches_mc():
    rng = np.random.default_rng(0)
    d, k = 30, 4
    a = pg.darboux_pairs(rng.standard_normal((k, d)), rng.standard_normal((k, d)))
    # head b shares half its span with a
    Wq = np.vstack([a.basis[:3] * 2, rng.standard_normal((1, d))])
    b = pg.darboux_pairs(Wq, rng.standard_normal((k, d)))
    m = 1
    exp = s5.span_baseline(a, b, m)
    from codebook_geometry.subspace import principal_angles, random_orthonormal_rows
    mc = np.mean([principal_angles(random_orthonormal_rows(2 * m, d, rng, a.basis),
                                   random_orthonormal_rows(2 * m, d, rng, b.basis))["mean_cos2"]
                  for _ in range(4000)])
    assert abs(mc - exp) < 0.01
    assert exp > 2 * m / d


def test_part2_schema(cm):
    rows, cons, spectra, keep = s5.part2(cm, "x", ms=(1, 2))
    assert ("cross", 1) in keep and ("enc_self", 0) in keep and len(keep[("cross", 1)]) == 3
    assert all(hasattr(r, "Wk") for r in keep[("enc_self", 0)])
    for c in cons:
        assert c["m"] in (1, 2) and 0 <= c["mean_cos2"] <= 1 and c["random"] == pytest.approx(2 * c["m"] / 24)
    assert spectra["x/folded/enc_self/0"].shape == (3, 4)


def test_null_matches_straddle_baseline():
    """The batched null in straddle_module has the same mean as pairing.straddle_baseline."""
    rng = np.random.default_rng(1)
    d = 24
    res = [pg.darboux_pairs(rng.standard_normal((4, d)), rng.standard_normal((4, d))) for _ in range(2)]
    vis = np.linalg.qr(rng.standard_normal((d, 6)))[0].T
    m = 2
    out = np.stack([s5.straddle_module(res, vis, m, 200, rng) for _ in range(10)]).mean(0)   # (H, C)
    ci = s5.COLS.index
    for h, r in enumerate(res):
        for within, src in ((None, "nall"), (r.basis, "nwin")):
            ref = pg.straddle_baseline(vis, m, n_draws=4000, rng=rng, within=within, weights=r.omega[:m])
            assert out[h, ci(f"{src}_w_score")] == pytest.approx(ref["mean_score"].mean(), abs=0.02)
            assert out[h, ci(f"{src}_w_straddle")] == pytest.approx(ref["frac_straddle"].mean(), abs=0.03)
        obs = pg.straddle_summary(pg.straddle_scores(r.U[:m], r.V[:m], vis))
        assert out[h, ci("obs_u_score")] == pytest.approx(obs["mean_score"])
        assert out[h, ci("obs_u_raw_straddle")] == pytest.approx(obs["frac_raw_straddle"])
    assert out[0, ci("rd")] == pytest.approx(6 / d)


def _items(n=3):
    g = torch.Generator().manual_seed(0)
    items = []
    for i in range(n):
        ids = torch.randint(2, V, (7,), generator=g).numpy()
        ids[-1] = 1
        pt = np.array([1, 1, 0, 0, 0, 0, 2], dtype=np.int8)
        items.append({"idx": i, "sentence": f"s{i}", "prompt": f"p{i}", "input_ids": ids, "pos_type": pt})
    return items


def test_pipeline_end_to_end(cm, tmp_path):
    outl = np.array([3, 5])
    darb = s5.part2(cm, "x", variants=("folded",), ms=(2,))[3]
    darb_no = s5.part2(cm, "x", variants=("folded",), ms=(2,), zero_cols=outl)[3]
    items = _items()
    kw = dict(matched_layers=[1], n_matched=2, m=2, nd=3, K=16, max_new_tokens=4)
    records, info = s5.run_straddle(cm, items, darb, tmp_path, overlap_fn=lambda a, b: {"exact": 0.0},
                                    darb_noout=darb_no, outliers=outl, **kw)
    exp = {f"{b}@{t}" for b in ("cross", "enc_matched") for t in (90, 95, 99)} | {"enc_mismatched@95"}
    assert set(records) == exp | {"cross@95/noout", "enc_matched@95/noout"}
    sent, meta, vals = records["enc_matched@95"]
    assert set(sent.tolist()) == {0, 1} and vals.shape[1] == len(s5.COLS)
    assert set(meta[:, 2].tolist()) == {1}
    assert set(records["cross@95"][1][:, 2].tolist()) == {0, 1}
    assert np.all((vals[:, s5.COLS.index("obs_w_score")] >= 0) & (vals[:, s5.COLS.index("obs_w_score")] <= 1 + 1e-9))
    # visible rank grows with the threshold
    r = {t: records[f"cross@{t}"][2][:, s5.COLS.index("r")].mean() for t in (90, 95, 99)}
    assert r[90] <= r[95] <= r[99]
    # no-outlier space: r/d is relative to d - |outliers|
    v = records["cross@95/noout"][2]
    np.testing.assert_allclose(v[:, s5.COLS.index("rd")], v[:, s5.COLS.index("r")] / (24 - 2))
    assert len(info) == 3 and "overlap_exact" in info[0] and "rank99_median_source" in info[0]
    # cache: files exist and a re-run reuses them
    assert (tmp_path / "H" / "s0000.npz").exists() and (tmp_path / "L01" / "s0001.npz").exists()
    assert not (tmp_path / "L01" / "s0002.npz").exists()
    z = np.load(tmp_path / "H" / "s0000.npz")
    assert z["vecs"].shape[0] == z["offsets"][-1] and z["lam"].shape[0] == 7
    assert np.all(z["rank_90"] <= z["rank_95"]) and np.all(z["rank_99"] == z["rank"])
    records2, _ = s5.run_straddle(cm, items, darb, tmp_path, **kw)
    np.testing.assert_array_equal(records2["cross@95"][1], records["cross@95"][1])
    # cached_only skips uncached sentences
    records3, info3 = s5.run_straddle(cm, _items(4), darb, tmp_path, cached_only=True, **kw)
    assert len(info3) == 3
    agg = s5.aggregate(records, n_boot=50, strata={"all": None, "a": {0, 1}, "b": {2}})
    keys = {(r["space"], r["layer"], r["pos_type"], r["stratum"]) for r in agg}
    assert ("cross@95", "all", "source", "all") in keys and ("enc_matched@90", 1, "prefix", "all") in keys
    assert ("cross@95", "all", "source", "b") in keys
    r = next(r for r in agg if r["space"] == "cross@95" and r["layer"] == "all" and r["pos_type"] == "source")
    assert len(r["obs_w_straddle"]) == 3 and r["n_sentences"] == 3
    json.dumps(agg)


def test_visible_ranks_old_cache():
    lam = np.array([[5.0, 3.0, 1.0, 0.4, 0.1]])
    fv = {"lam": lam, "rank": np.array([4])}       # old cache: vectors up to 95% only
    assert s5.visible_ranks(fv, 0.90)[0] == 3 and s5.visible_ranks(fv, 0.95)[0] == 4
    assert s5.visible_ranks(fv, 0.99) is None


def test_noout_straddle_and_weights(cm):
    outl = np.array([0, 7])
    Wq, Wk = s5.head_weights(cm, "encoder", "self", 0, "folded", zero_cols=outl)
    assert np.all(Wq[..., outl] == 0) and np.all(Wk[..., outl] == 0)
    res = s5.part2(cm, "x", variants=("folded",), ms=(1,), zero_cols=outl)[3][("enc_self", 0)]
    assert np.allclose(res[0].U[:, outl], 0, atol=1e-10) and np.allclose(res[0].basis[:, outl], 0, atol=1e-10)
    rng = np.random.default_rng(0)
    d = 24
    vecs = np.linalg.qr(rng.standard_normal((d, 5)))[0].T
    fv = {"vecs": vecs.astype(np.float16), "offsets": np.array([0, 5]), "rank": np.array([5]),
          "rank_95": np.array([5]), "lam": np.ones((1, d))}
    meta, vals = s5.straddle_sentence(fv, np.array([0]), {("enc_self", 0): res}, 1, 4, rng, outliers=outl)
    assert len(meta) == 3 and np.all(vals[:, s5.COLS.index("r")] == 5)


def test_outlier_coords(cm):
    class Tok:
        pass
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        cm.model.shared.weight[:, 4] += 50.0          # a massive coordinate in the embeddings
    try:
        cm.tokenize = lambda text: {"input_ids": torch.randint(2, V, (1, 6), generator=g),
                                    "attention_mask": torch.ones(1, 6, dtype=torch.long)}
        oc = s5.outlier_coords(cm, ["a", "b", "c"], lambda s: s, share=0.2)
    finally:
        with torch.no_grad():
            cm.model.shared.weight[:, 4] -= 50.0
        del cm.tokenize
    assert 4 in oc["coords"] and oc["total_share"] > 0.2
    assert set(oc["diagnostics"]) >= {"gain_z_gt6", "weight_energy_cross_z_gt6"}


def test_position_types():
    pytest.importorskip("transformers")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
    except Exception:
        pytest.skip("flan-t5-base tokenizer not cached")
    s = "The cat sat on the mat."
    p = f"Paraphrase the following sentence: {s}"
    ids = tok(p)["input_ids"]
    pt = s5.position_types(tok, p, s, ids)
    toks = tok.convert_ids_to_tokens(ids)
    assert pt[-1] == 2 and toks[-1] == "</s>"
    src = "".join(t for t, x in zip(toks, pt) if x == 0).replace("▁", " ").strip()
    assert src == s
    assert "".join(t for t, x in zip(toks, pt) if x == 1).replace("▁", " ").strip().startswith("Paraphrase")


def test_shuffled_pairing_null():
    """Each u visible, each v invisible: observed pairs all straddle; a random perfect matching of
    the 2m vectors pairs visible with invisible with probability m / (2m - 1)."""
    d, m, H = 20, 3, 2
    rng = np.random.default_rng(0)
    E = np.eye(d)
    U = np.concatenate([E[h * 2 * m: h * 2 * m + m] for h in range(H)])
    V = np.concatenate([E[h * 2 * m + m: (h + 1) * 2 * m] for h in range(H)])
    vis = np.concatenate([E[h * 2 * m: h * 2 * m + m] for h in range(H)])
    w = np.ones(H * m)
    out = s5.shuffled_pairing_null(U, V, w, H, m, vis, 4000, rng)
    k = s5.STATS.index("straddle")
    np.testing.assert_allclose(out[:, 0, k], m / (2 * m - 1), atol=0.02)
    obs = pg.straddle_summary(pg.straddle_scores(U, V, vis))
    assert obs["frac_straddle"] == 1.0

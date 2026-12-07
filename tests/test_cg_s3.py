"""experiments/s3_sense: pair statistics, overlap summaries, and an end-to-end run on a tiny random T5."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from codebook_geometry.experiments import s3_sense as s3
from codebook_geometry.subspace import principal_angles, random_orthonormal_rows


def _pos(h, V, lam, ranks=None):
    V = np.asarray(V, float)
    ranks = ranks or {t: V.shape[0] for t in s3.THRS}
    return s3.PosData(np.asarray(h, float), V.astype(np.float32), ranks, np.asarray(lam, float), float(np.sum(lam)))


def test_pair_stats_known_geometry():
    d = 20
    I = np.eye(d)
    hA, hB = I[0] + 0.5 * I[5], -I[1] + 0.5 * I[5]          # delta = e0 + e1
    A = s3.End("a", [_pos(hA, I[[0, 2]], [3.0, 1.0])], 4)
    B = s3.End("b", [_pos(hB, I[[1, 3]], [2.0, 2.0])], 1)
    C = s3.End("c", [_pos(hA, I[[6, 7]], [1.0, 1.0])], 0)
    D = s3.End("d", [_pos(hA, I[[0, 8]], [1.0, 1.0])], 0)
    pca = s3.PCABasis(np.random.default_rng(0).standard_normal((500, d)) * np.r_[10.0, 10.0, np.ones(d - 2)])
    st = s3.pair_stats(A, B, cross=[C], mis=[D], pca=pca)
    assert st["dspos"] == 3 and not st["multi"] and "mean_own_frac_95" not in st
    assert st["first_own_frac_95"] == pytest.approx(1.0) and st["first_own_r_95"] == 4
    assert st["first_own_enr_95"] == pytest.approx(d / 4)
    assert st["first_cross_frac_95"] == pytest.approx(0.0) and st["first_cross_r_95"] == 2
    assert st["first_mis_frac_95"] == pytest.approx(0.5) and st["first_mis_enr_95"] == pytest.approx(0.5 / (2 / d))
    # PCA: the top-4 directions contain e0 and e1 -> fraction ~1
    assert st["first_pca_frac_95"] > 0.95
    # q own: u = (e0 + e1)/sqrt2: u^T F_A u = 3/2, u^T F_B u = 2/2; traces 4 + 4
    assert st["q_own"] == pytest.approx((1.5 + 1.0) / (8.0 / d))
    assert st["q_cross"] == pytest.approx(0.0)
    assert st["first_norm"] == pytest.approx(np.sqrt(2))
    # multi-piece: mean variant appears, with summed piece bases
    A2 = s3.End("a", [_pos(hA, I[[0]], [1.0]), _pos(hA + I[9], I[[9]], [1.0])], 4)
    st2 = s3.pair_stats(A2, B)
    assert st2["multi"] and st2["mean_own_r_95"] == 4      # e0, e9 from A; e1, e3 from B


def test_pair_stats_random_delta_enrichment_near_one():
    d, rng = 64, np.random.default_rng(1)
    enr = []
    for _ in range(400):
        VA, VB = random_orthonormal_rows(5, d, rng), random_orthonormal_rows(5, d, rng)
        A = s3.End("a", [_pos(rng.standard_normal(d), VA, np.ones(5))], 0)
        B = s3.End("b", [_pos(rng.standard_normal(d), VB, np.ones(5))], 0)
        enr.append(s3.pair_stats(A, B, variants=("first",))["first_own_enr_95"])
        assert s3.pair_stats(A, B, variants=("first",))["q_own"] > 0
    assert np.mean(enr) == pytest.approx(1.0, abs=0.1)


def test_subspace_overlap_matches_principal_angles():
    rng = np.random.default_rng(2)
    d = 30
    Va, Vb = random_orthonormal_rows(8, d, rng), random_orthonormal_rows(5, d, rng)
    o = s3.subspace_overlap(Va[:6], Vb[:4], Va, Vb, 95, d)
    pa = principal_angles(Va[:6], Vb[:4])
    assert o["mc2_95"] == pytest.approx(pa["mean_cos2"]) and o["cos_top1_95"] == pytest.approx(pa["cos"][0])
    assert o["base_95"] == pytest.approx(6 / d) and o["r1_95"] == 6 and o["r2_95"] == 4
    assert o["mc2_matched_95"] == pytest.approx(principal_angles(Va[:4], Vb[:4])["mean_cos2"])
    same = s3.subspace_overlap(Va[:3], Va[:5], Va, Va, 95, d)
    assert same["mc2_95"] == pytest.approx(1.0) and same["mc2_matched_95"] == pytest.approx(1.0)


def test_summaries_and_ols():
    rng = np.random.default_rng(3)
    v = np.exp(rng.normal(0.5, 0.2, 200))
    g = np.repeat(np.arange(50), 4)
    s = s3.summarize(v, g, "gm", n_boot=200)
    assert s["lo"] < s["est"] < s["hi"] and s["est"] == pytest.approx(np.exp(0.5), rel=0.1) and s["clusters"] == 50
    assert s3.summarize([np.nan, -1.0, 2.0], None, "gm")["n"] == 1
    assert s3.summarize([], None, "mean")["n"] == 0
    X = np.column_stack([np.ones(200), rng.integers(0, 2, 200), rng.normal(size=200)])
    y = X @ np.array([1.0, -0.5, 2.0]) + 0.01 * rng.normal(size=200)
    o = s3.ols_boot(y, X, g, n_boot=100)
    assert np.allclose(o["coef"], [1.0, -0.5, 2.0], atol=0.01)
    assert all(lo <= c <= hi for c, lo, hi in zip(o["coef"], o["lo"], o["hi"]))
    # a constant (all-zero) term is not estimable, and does not disturb the others
    Xz = np.column_stack([X, np.zeros(200)])
    oz = s3.ols_boot(y, Xz, g, n_boot=100)
    assert np.isnan(oz["coef"][3]) and np.isnan(oz["lo"][3]) and oz["n_boot_valid"][3] == 0
    assert np.allclose(oz["coef"][:3], o["coef"])
    # a rare term: replicates without variation are dropped, not counted as 0
    Xr = np.column_stack([X, (np.arange(200) < 4).astype(float)])
    orr = s3.ols_boot(y, Xr, g, n_boot=200)
    assert orr["n_boot_valid"][3] < 200 and orr["n_boot_valid"][1] == 200


def test_task_pair_kind_and_seconds():
    assert s3.task_pair_kind("paraphrase_reword", 128, "paraphrase_reword", 64) == "floor_K"
    assert s3.task_pair_kind("paraphrase_reword", 128, "paraphrase_alt", 128) == "floor_template"
    assert s3.task_pair_kind("paraphrase_reword", 128, "translate_de", 128) == "cross_task"
    assert s3.parse_seconds("90m") == 5400 and s3.parse_seconds("2h") == 7200 and s3.parse_seconds(None) is None


# --------------------------------------------------------------------------------------------
# end to end on a tiny random T5 with the real tokenizer and synthetic WiC records


def _write_records(data_dir):
    recs, idx = [], 0
    words = ["bank", "plant", "spring", "match", "pitch", "seal"]
    ctx = ["We saw the {w} today.", "The old {w} was near the house.", "She liked that {w} a lot.",
           "A {w} can be very useful.", "They talked about the {w} again.", "Nobody found the {w} there.",
           "His {w} looked strange.", "Every {w} has a story."]
    for i, w in enumerate(words):
        for lab, (a, b) in ((1, (0, 1)), (0, (2, 3)), (1, (4, 5)), (0, (6, 7))):
            s1, s2 = ctx[a].format(w=w), ctx[b].format(w=w)
            s1 = s1.replace(".", f" {i}.") if lab == 0 else s1
            i1, i2 = s1.index(w), s2.index(w)
            recs.append({"word": w, "pos_tag": None, "sentence1": s1, "sentence2": s2, "label": lab,
                         "start1": i1, "end1": i1 + len(w), "start2": i2, "end2": i2 + len(w), "idx": idx,
                         "offsets_ok1": True, "offsets_ok2": True})
            idx += 1
    (data_dir / "wic").mkdir(parents=True)
    (data_dir / "wic" / "train.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")


def test_end_to_end_tiny(tmp_path):
    try:
        from transformers import AutoTokenizer, T5Config
        tok = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
    except Exception:
        pytest.skip("flan-t5-base tokenizer not cached")
    from codebook_geometry.models import from_config

    cfg = T5Config(vocab_size=len(tok), d_model=16, d_ff=32, d_kv=8, num_layers=1, num_decoder_layers=1,
                   num_heads=2, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
                   tie_word_embeddings=False, feed_forward_proj="gated-gelu")
    cm = from_config(cfg, seed=0, device="cpu")
    cm.tokenizer, cm.name = tok, "tiny"
    data_dir = tmp_path / "data"
    _write_records(data_dir)
    out = tmp_path / "s3"

    def args(**kw):
        base = dict(phase="extract", condition="wic", task="paraphrase_reword", n_pairs=6, K=128, max_new_tokens=4,
                    time_budget=None, device="cpu", model="tiny__random_init", seed=0, out=str(out),
                    report=str(tmp_path / "S3.md"), data_dir=str(data_dir), s2_cache=str(tmp_path / "nope"),
                    s2_max=None, n_boot=30, feas_n=4, tokenizer="google/flan-t5-base")
        base.update(kw)
        return SimpleNamespace(**base)

    s3.run_extract(args(), cm)
    s3.run_extract(args(task="translate_de", n_pairs=2), cm)
    s3.run_extract(args(task="paraphrase_alt", n_pairs=2), cm)
    s3.run_extract(args(K=4, n_pairs=2), cm)
    s3.run_extract(args(condition="shuffled", n_pairs=4), cm)
    # resumable: a second run only reads the cache
    s3.run_extract(args(n_pairs=2), cm)
    res = s3.run_analyse(args(phase="analyse"))
    sets = res["sets"]
    assert set(sets) == {"wic/paraphrase_reword/K128", "wic/translate_de/K128", "wic/paraphrase_alt/K128",
                         "wic/paraphrase_reword/K4", "shuffled/paraphrase_reword/K128"}
    main = sets["wic/paraphrase_reword/K128"]["summary"]
    assert main["n_blocks"] == 3 and main["n_pairs"] == 6
    assert main["by_label"]["diff"]["n"] == 3 and main["by_label"]["same"]["n"] == 3
    assert np.isfinite(main["by_label"]["diff"]["own_enr_95"]["est"])
    assert np.isfinite(main["by_label"]["diff"]["cross_enr_95"]["est"])
    assert sets["shuffled/paraphrase_reword/K128"]["summary"]["n_blocks"] == 2
    kinds = {v["kind"] for v in res["tasks"].values()}
    assert {"cross_task", "floor_K", "floor_template"} <= kinds
    assert any(k.startswith("(paraphrase_reword/K128 vs translate_de/K128)") for k in res["tasks_paired"])
    w = res["within"]["wic/paraphrase_reword"]
    assert w["n_pairs"] == 12                     # 4 cross-record pairs per block
    pairs = json.loads((out / "pairs_wic_paraphrase_reword_K128.json").read_text())
    assert len(pairs) == 6 and all(0 <= p["first_own_frac_95"] <= 1 + 1e-9 for p in pairs)
    assert "no S2 cache" in res["within"]["s2/paraphrase_reword"]["note"]
    # S2-layout cache (any <root>/<model>/paraphrase_reword/H): reuse the 12 WiC + 8 shuffled sentences
    res2 = s3.run_analyse(args(phase="analyse", s2_cache=str(out / "fisher")))
    s2w = res2["within"]["s2/paraphrase_reword"]
    assert s2w["n_pairs"] > 0 and s2w["n_sentences"] == 20 and s2w["n_with_ref"] > 0
    assert np.isfinite(s2w["within"]["own_enr_95"]["est"])
    md = (tmp_path / "S3.md").read_text()
    assert "H3 — wic/paraphrase_reword/K128" in md and "H4" in md

import json

import numpy as np
import pytest

from codebook_geometry import extract as ex
from codebook_geometry.experiments import s2_readout_rank as s2
from tests.test_cg_extract import tiny_cm


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("s2")
    cm = tiny_cm(seed=0)
    cm.random_init = False           # plays the "trained" model
    cmr = tiny_cm(seed=1)            # random-init control (tag tiny__random_init)
    base = ["--model", "tiny", "--cache", str(tmp / "cache"), "--out", str(tmp / "out"),
            "--report", str(tmp / "report.md"), "--K", "8", "--max-new-tokens", "5", "--max-src-tokens", "200",
            "--n-boot", "50", "--count-sentences", "200", "--null-max-positions", "20"]
    p = s2.build_parser()
    s2.run_extract(p.parse_args(base + ["--phase", "extract", "--n-sentences", "4", "--layers", "1",
                                        "--n-sentences-layers", "2"]), cm=cm)
    s2.run_extract(p.parse_args(base + ["--phase", "extract", "--n-sentences", "2", "--random-init"]), cm=cm, cmr=cmr)
    s2.run_extract(p.parse_args(base + ["--phase", "extract", "--n-sentences", "2", "--k-sweep",
                                        "--ksweep-values", "4,8,16", "--n-sentences-ksweep", "2"]), cm=cm)
    s2.run_analyse(p.parse_args(base + ["--phase", "analyse", "--n-sentences", "4"]), tokenizer=cm.tokenizer)
    return tmp, cm


def test_caches(run):
    tmp, cm = run
    c = tmp / "cache"
    assert len(list((c / "tiny" / "paraphrase_reword" / "H").glob("s*.npz"))) == 4
    assert len(list((c / "tiny" / "paraphrase_reword" / "L01").glob("s*.npz"))) == 2
    assert len(list((c / "tiny__random_init" / "paraphrase_reword" / "H").glob("s*.npz"))) == 2
    for K in (4, 16):
        assert len(list((c / "ksweep" / f"K{K}" / "tiny" / "paraphrase_reword" / "H").glob("s*.npz"))) == 2
    # forced outputs are identical to the trained greedy outputs
    a = ex.load_cached(c, "tiny", "paraphrase_reword", None, "s0000")
    b = ex.load_cached(c, "tiny__random_init", "paraphrase_reword", None, "s0000")
    l1 = ex.load_cached(c, "tiny", "paraphrase_reword", 1, "s0000")
    np.testing.assert_array_equal(a.out_ids, b.out_ids)
    np.testing.assert_array_equal(a.out_ids, l1.out_ids)
    assert (tmp / "out" / "outliers.json").exists()


def test_analysis_schema(run):
    tmp, _ = run
    res = json.loads((tmp / "out" / "s2_paraphrase_reword.json").read_text())
    for k in ("eps", "ranks", "ranks_by_copy", "growth", "spectrum_shape", "covariates", "structure", "layers",
              "ksweep", "random_init", "isotropic_null", "sentences", "outliers"):
        assert k in res, k
    s = res["ranks"]["sentence"]
    assert s["n_sentences"] == 4
    for k in ("pr", "r95", "r999", "nrank", "nrank_over_ceiling", "pr_over_d"):
        est, lo, hi = s[k]
        assert lo <= est + 1e-9 and est <= hi + 1e-9
    assert 1 <= s["pr"][0] <= res["d"]
    assert set(res["layers"]) == {"1"}
    assert [r["K"] for r in res["ksweep"]] == [4, 8, 16]
    assert res["random_init"]["n_sentences"] == 2
    st = res["structure"]
    assert st["variance_in_visible"] and st["similarity"]
    for r in st["variance_in_visible"]:
        assert 0 <= r["frac_visible"][0] <= 1
    cum = res["spectrum_shape"]["cumulative_share_at_rank"]["trained"]
    assert abs(cum["10"] - 1.0) < 1e-6 or cum["10"] <= 1.0
    md = (tmp / "report.md").read_text()
    assert "## A." in md and "## D." in md and "## E." in md


def test_cluster_ci_matches_stats():
    from codebook_geometry.stats import bootstrap_ci

    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), rng.integers(1, 8, 30))
    v = rng.standard_normal(len(g)) + g * 0.05
    a = s2.cluster_ci(v, g, n_boot=4000, seed=1)
    b = bootstrap_ci(v, np.mean, n_boot=4000, seed=2, groups=g)
    assert a[0] == pytest.approx(b.estimate)
    assert a[1] == pytest.approx(b.lo, abs=0.05) and a[2] == pytest.approx(b.hi, abs=0.05)


def test_isotropic_null_pr():
    rng = np.random.default_rng(0)
    d = 50
    s2_ = rng.exponential(size=300)
    prs = [s2._rank_fields(s2.isotropic_null(s2_, d, rng)[None], d, 3, 101)["pr"][0]
           for _ in range(30)]
    assert np.mean(prs) == pytest.approx(s2.isotropic_pr_analytic(s2_, d), rel=0.05)


def test_word_alignment():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
    sent = "Unbelievably, the cats sat."
    prompt = "Express the same idea in your own words: " + sent
    pl, pt, off = ex.prefix_len_for(tok, prompt, sent)
    widx, piece, npc, tag, cop = s2.word_alignment(sent, prompt, off, pt, "The cats were sitting.")
    sp = np.flatnonzero(pt == 0)
    assert np.all(widx[sp] >= 0) and np.all(widx[pt != 0] == -1)
    words = [m.group(0) for m in s2._WORD_RE.finditer(sent)]
    cats = words.index("cats")
    jc = np.flatnonzero(widx == cats)
    assert np.all(cop[jc] == 1.0)
    jsat = np.flatnonzero(widx == words.index("sat"))
    assert np.all(cop[jsat] == 0.0) and tag[jsat[0]] == "VERB"
    jp = np.flatnonzero(widx == words.index(","))
    assert np.all(np.isnan(cop[jp]))
    ju = np.flatnonzero(widx == 0)
    assert len(ju) == npc[ju[0]] and list(piece[ju]) == list(range(len(ju)))


def test_noout_all_thresholds_and_new_sections(run):
    tmp, _ = run
    res = json.loads((tmp / "out" / "s2_paraphrase_reword.json").read_text())
    rows = res["structure"]["variance_in_visible"]
    assert {r["thr"] for r in rows} == {90, 95, 99}
    # tiny model: every coordinate is an "outlier" (d=16, share > 0.02), so noout is undefined there;
    # it must then be NaN for every threshold, never only for some
    fin = [np.isfinite(r["noout_frac_visible"][0]) for r in rows]
    assert all(fin) or not any(fin)
    assert res["ksweep_extrapolation"]["K_values"] == [4, 8, 16]
    assert "random_init" in res["random_init_diagnostics"] and "trained" in res["random_init_diagnostics"]
    te = res["structure"]["top_eigvec"]
    assert 0 < te["second_moment_top1_ci"][0] <= 1


def test_noout_finite_when_outliers_are_few(tmp_path):
    """noout statistics are computed at every threshold (were NaN at 90/99)."""
    cm = tiny_cm(seed=0)
    cm.random_init = False
    for i, s in enumerate(["The cat sat on the mat.", "Rivers flow slowly to the sea.",
                           "We met at noon.", "Birds sing in the morning."]):
        ex.fisher_for_text(cm, s, task="paraphrase_reword", key=s2.skey(i), cache_dir=tmp_path, K=8, max_new_tokens=5)
    keys = [0, 1, 2, 3]
    _, _, Hs, _, _ = s2.pass1(tmp_path, "tiny", "paraphrase_reword", keys, words=False)
    st = s2.pass2(tmp_path, "tiny", "paraphrase_reword", keys, Hs, np.array([3, 7]), cm.d, n_boot=20)
    for r in st["variance_in_visible"]:
        assert np.isfinite(r["noout_frac_visible"][0]) and 0 <= r["noout_frac_visible"][0] <= 1


def test_ksweep_extrapolation_exact_on_linear():
    eps = {64: np.array([.1, .2]), 128: np.array([.05, .1]), 256: np.array([.02, .04])}
    per = {K: {"eps": e, "r95": 50 - 100 * e} for K, e in eps.items()}
    x = s2.ksweep_extrapolation(per, 128)
    assert x["r95"]["intercept_eps0"] == pytest.approx(50.0)
    assert x["r95"]["ratio_intercept_over_K_main"] == pytest.approx(np.mean(50 / (50 - 100 * eps[128])))

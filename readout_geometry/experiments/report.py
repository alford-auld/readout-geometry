"""Stage ``report``: ``report/rg/M1-results.md`` (smoke: ``report/rg/smoke/M1-results.md``) built only
from the JSON outputs of the other stages. No number in the report is typed by hand."""
from __future__ import annotations

import time

import numpy as np

from .. import stats as S
from . import common as C


def f(x, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(x):
        return "n/a"
    if x != 0 and (abs(x) < 10 ** (-nd) or abs(x) >= 1e5):
        return f"{x:.{max(nd - 1, 1)}e}"
    return f"{x:.{nd}f}"


def ci(d: dict | None, nd: int = 3) -> str:
    if not d:
        return "n/a"
    return f"{f(d.get('estimate'), nd)} [{f(d.get('lo'), nd)}, {f(d.get('hi'), nd)}]"


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def _holm(entries: list[tuple[str, float | None]]) -> dict:
    names = [n for n, p in entries if p is not None]
    ps = [p for n, p in entries if p is not None]
    if not ps:
        return {}
    return dict(zip(names, S.holm(ps)))


def build(cfg: C.Config) -> str:
    out = cfg.out
    e1 = C.read_json(out / "e1" / "summary.json")
    e2 = C.read_json(out / "e2" / "summary.json")
    wic = C.read_json(out / "wic" / "summary.json")
    pos = C.read_json(out / "extract" / "positions_summary.json")
    cons = C.read_json(out / "extract" / "consistency.json") if (out / "extract" / "consistency.json").exists() else {}
    disk = C.read_json(out / "extract" / "disk.json") if (out / "extract" / "disk.json").exists() else {}
    timings = C.read_json(out / "timings.json") if (out / "timings.json").exists() else {}
    L: list[str] = []
    L.append("# Readout geometry, milestone M1: results" + (" (SMOKE RUN)" if cfg.smoke else ""))
    L.append("")
    if cfg.smoke:
        L.append("**This is a smoke run on a tiny subset. Its numbers test the pipeline and are not results.**")
        L.append("")
    L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from the JSON outputs in `{out}` by "
             f"`readout_geometry/experiments/report.py`. Model `{cfg.model_name}` (`trained`) and the same "
             "architecture with random weights, seed 0 (`init`). Fisher in hidden space (F_h) unless "
             f"stated; top-K truncation K = {cfg.K}; visible-subspace threshold {cfg.threshold}. "
             f"Bootstrap: {cfg.n_boot} replicates, percentile 95% intervals. Conditions: `masked` "
             "(studied position replaced by [MASK], primary) and `visible` (input intact).")
    L.append("")

    # ---------------------------------------------------------------- verdicts
    H2, H3, H4, H4b = e1["H2"], e2["H3"], wic["H4"], wic["H4b"]
    holm = _holm([("H2 (perm)", H2["perm"]["trained"].get("p0")),
                  ("H2 (perm_freq)", H2["pf"]["trained"].get("p0")),
                  ("H3", H3["trained"].get("p1")),
                  ("H4 (masked)", H4["masked"]["trained"].get("p_half")),
                  ("H4b (masked, vis_frac)", H4b["masked"].get("vis_frac_95", {}).get("trained", {}).get("p0"))])
    L.append("## Verdicts")
    L.append("")
    L.append("Each verdict is computed: `fails` if the 95% CI criterion of the spec is not met; "
             "`fails H9 check` if it is met but the `init` model shows an effect of the same sign and at least "
             "half the size; `fails sensitivity sweep` if the point estimate changes side within the K sweep "
             "(H2) or the 0.9 / 0.99 threshold sweep (H3, H4), as spec section 7 requires; else `holds`. "
             "Holm-adjusted bootstrap p-values are over the five rows below (the M1 part of the confirmatory table).")
    L.append("")
    rows = [
        ["H2 (perm)", "masked, trained, F_h", "median log(PR/PR_perm)", ci(H2["perm"]["trained"]),
         ci(H2["perm"]["init"]), H2["perm"]["verdict"], f(holm.get("H2 (perm)"))],
        ["H2 (perm_freq)", "masked, trained, F_h", "median log(PR/PR_perm_freq)", ci(H2["pf"]["trained"]),
         ci(H2["pf"]["init"]), H2["pf"]["verdict"], f(holm.get("H2 (perm_freq)"))],
        ["H3", "masked, trained, threshold 0.95", "median phi_S over types", ci(H3["trained"]), ci(H3["init"]),
         H3["verdict"], f(holm.get("H3"))],
        ["H4", "masked, trained, single-subword pairs", "AUC of vis_frac", ci(H4["masked"]["trained"]),
         ci(H4["masked"]["init"]), H4["masked"]["verdict"], f(holm.get("H4 (masked)"))],
        ["H4 (visible)", "visible, trained, all pairs", "AUC of vis_frac", ci(H4["visible"]["trained"]),
         ci(H4["visible"]["init"]), H4["visible"]["verdict"], "not in family"],
    ]
    if "vis_frac_95" in H4b["masked"]:
        hb = H4b["masked"]["vis_frac_95"]
        rows.append(["H4b", "masked, trained, single-subword pairs", "validation AUC(cos+vis) - AUC(cos)",
                     ci(hb["trained"]), ci(hb["init"]), hb["verdict"], f(holm.get("H4b (masked, vis_frac)"))])
    L += table(["hypothesis", "condition / variant", "statistic", "trained estimate [95% CI]",
                "init estimate [95% CI]", "verdict", "Holm p (two-sided)"], rows)

    # ---------------------------------------------------------------- H2
    L.append("## H2: clustering of the alternatives (E1, `uniform` set)")
    L.append("")
    L.append("Statistic: median over positions of log(PR / PR_control), positions with a valid Fisher only, "
             "CI by cluster bootstrap over sentences. Negative = the trained alternatives are more clustered "
             "than the same p on random tokens. `perm`: uniform random codebook (specials excluded); "
             "`perm_freq`: random tokens from the same log-frequency decile.")
    L.append("")
    rows = []
    for ctrl, cname in (("perm", "perm"), ("pf", "perm_freq")):
        for vc in ("trained/masked", "init/masked", "trained/visible", "init/visible"):
            for s in ("h", "g"):
                d = e1["per"][vc]["spaces"][s][f"log_pr_ratio_{ctrl}"]
                rows.append([cname, vc, f"F_{s}", ci(d), f(d.get("pr_median"), 2), f(d.get("pr_ctrl_median"), 2),
                             f(d.get("n")), f(d.get("n_excluded_invalid"))])
    L += table(["control", "variant/condition", "space", "median log ratio [95% CI]", "median PR",
                "median PR_control", "n positions", "excluded (invalid)"], rows)
    L.append("K sweep (F_h, fixed subsample; median log ratio [95% CI], dropped mass median):")
    L.append("")
    rows = []
    for vc, sens in e1["sens"].items():
        for K, e in sens.items():
            rows.append([vc, K, f(e["n"]), ci(e["log_pr_ratio_perm"]), ci(e["log_pr_ratio_pf"]),
                         f(e["dropped"]["median"], 4), f(e["dropped"]["mean"], 4)])
    L += table(["variant/condition", "K", "n", "log(PR/PR_perm)", "log(PR/PR_perm_freq)", "dropped median",
                "dropped mean"], rows)
    L.append("Descriptive (D2): PR / exp H(p) (quartiles), Spearman correlations of PR with exp H(p), log "
             "frequency of the original token and the word-initial flag; F_h.")
    L.append("")
    rows = []
    for vc, b in e1["per"].items():
        sb = b["spaces"]["h"]
        q = sb["pr_over_expH"]
        sp = sb["spearman_pr"]
        rows.append([vc, f"{f(q['q25'])} / {f(q['median'])} / {f(q['q75'])}", f(sb["frac_pr_le_expH"]),
                     f(sp["expH"]), f(sp["log_freq"]), f(sp["word_initial"]),
                     f(sb["pr"]["median"], 2), f(sb["er"]["median"], 2),
                     " / ".join(f(sb["r"][t]["median"], 0) for t in sorted(sb["r"]))])
    L += table(["variant/condition", "PR/expH q25 / median / q75", "share PR <= exp H", "rho(PR, exp H)",
                "rho(PR, log freq)", "rho(PR, word-initial)", "median PR", "median entropy rank",
                "median r at 0.9 / 0.95 / 0.99"], rows)
    for vc in ("trained/masked", "init/masked"):
        bins = e1["per"][vc]["spaces"]["h"]["binned_by_expH"]
        if not bins:
            continue
        L.append(f"PR against exp H(p), 10 quantile bins, F_h, {vc} (medians per bin):")
        L.append("")
        L += table(["bin", "exp H range", "n", "PR", "PR_perm", "PR_perm_freq"],
                   [[b["bin"], f"{f(b['expH_lo'], 2)}-{f(b['expH_hi'], 2)}", b["n"], f(b["pr_median"], 2),
                     f(b["pr_perm_median"], 2), f(b["pr_pf_median"], 2)] for b in bins])

    # ---------------------------------------------------------------- H3
    L.append("## H3: contextual visibility ratio phi_S (E2, `types` set)")
    L.append("")
    L.append("phi_S = rho(Ū_S; Cov_S) / rho(Ū_S; Cov_all), Ū_S the visible subspace (0.95) of the type's mean "
             "F_h. Medians over types, CI by bootstrap over types. `shuffled` = shuffled-context control "
             "(visible input, own Fisher and Cov; Cov_all from the visible `uniform` set).")
    L.append("")
    rows = []
    for vc, b in e2["per"].items():
        t = b["thresholds"]["95"]
        rows.append([vc, f(b["n_types"]), f(t["r"]["median"], 0), ci(t["phi"]), ci(t["phi_random"]),
                     ci(t["phi_mismatched"]), ci(t["phi_perm"]),
                     f"{f(t['rho_pca_S']['median'])} / {f(t['rho_pca_all']['median'])}",
                     f"{f(t['eta_S']['median'], 2)} / {f(t['eta_all']['median'], 2)}",
                     f(b["kappa"]["median"], 4)])
    L += table(["variant/condition", "types", "median r_S", "phi [95% CI]", "phi random", "phi mismatched",
                "phi perm", "PCA rho Cov_S / Cov_all (ceiling)", "eta Cov_S / Cov_all", "median kappa"], rows)
    L.append("Paired differences per type (median [95% CI]) and the anisotropy rerun (top-3 principal directions "
             "of Cov_all removed, d' = d - 3):")
    L.append("")
    rows = []
    for vc, b in e2["per"].items():
        t = b["thresholds"]["95"]
        a = t["aniso"]
        rows.append([vc, ci(t["phi_minus_mismatched"]), ci(t["phi_minus_random"]), ci(t["phi_minus_perm"]),
                     ci(a["phi"]), ci(a["phi_minus_mismatched"]), ci(a["phi_minus_random"])])
    L += table(["variant/condition", "phi - phi_mismatched", "phi - phi_random", "phi - phi_perm",
                "aniso phi", "aniso phi - mismatched", "aniso phi - random"], rows)
    L.append("Split-half check (Ū_S from the mean Fisher of a random half of the type's positions; Cov_S from the "
             "other half = out-of-sample, or the same half = in-sample; threshold 0.95):")
    L.append("")
    rows = []
    for vc, b in e2["per"].items():
        sh = b["split_half_95"]
        rows.append([vc, ci(sh["phi_out_of_sample"]), ci(sh["phi_in_sample"]), ci(sh["in_minus_out"])])
    L += table(["variant/condition", "phi out-of-sample", "phi in-sample", "in - out"], rows)
    L.append("By token class (median phi at 0.95 [95% CI], n types):")
    L.append("")
    rows = []
    for vc, b in e2["per"].items():
        rows.append([vc] + [f"{ci(b['by_class'][c])} (n={b['by_class'][c].get('n', 0)})" if c in b["by_class"] else "n/a"
                            for c in ("word", "continuation", "other")])
    L += table(["variant/condition", "word", "continuation", "other"], rows)
    L.append("Partial Spearman correlation of phi_S (0.95) with the WordNet sense count, controlling for log "
             "corpus frequency (alphabetic whole-word types with at least one sense):")
    L.append("")
    rows = []
    for vc, b in e2["per"].items():
        ps = b["partial_spearman_phi_senses"]
        rows.append([vc, ci(ps), f(ps.get("raw_spearman")), f(ps.get("n"))])
    L += table(["variant/condition", "partial rho [95% CI]", "raw rho", "n types"], rows)
    rows = []
    for v in C.VARIANTS:
        x = e2["per"][f"{v}/visible"].get("visible_minus_shuffled_phi")
        rows.append([v, ci(x)])
    L.append("Shuffled-context contrast (per type, phi visible - phi shuffled, threshold 0.95):")
    L.append("")
    L += table(["variant", "median difference [95% CI]"], rows)
    L.append("Sanity check, random-subspace control (expected about 1): median over types of the mean over "
             f"{cfg.e2_n_random} draws, and the median of the ratio of mean rhos:")
    L.append("")
    L += table(["variant/condition", "median phi_random [95% CI]", "ratio-of-means median"],
               [[vc, ci(x["median_phi_random"]), f(x["ratio_of_means"]["median"])] for vc, x in e2["sanity_random_phi"].items()])

    # ---------------------------------------------------------------- H4
    L.append("## H4: visibility of sense changes (WiC)")
    L.append("")
    L.append("AUC for different-sense pairs (label 0 = positive class) with a fixed orientation (larger = more "
             "different; cosine reversed). CI by cluster bootstrap over target lemmas. Masked condition is "
             "reported on single-subword pairs only (for longer targets later subwords stay visible); visible on "
             "all usable pairs.")
    L.append("")
    feats = ("vis_frac_95", "vis_enrich_95", "fisher_norm", "sym_kl", "cosine", "l2", "vis_rand_95", "vis_mis_95",
             "vis_perm_95")
    rows = []
    from .e2_wic import PRIMARY
    for vc, b in wic["per"].items():
        sub = b["subsets"][PRIMARY[vc.split("/")[1]]]
        rows.append([vc, PRIMARY[vc.split("/")[1]], sub["n"]] + [ci(sub["auc"][k]) for k in feats])
    L += table(["variant/condition", "subset", "n pairs"] + list(feats), rows)
    L.append("vis_frac AUC by subset and threshold (all conditions; masked rows on `all` / `same_surface` include "
             "multi-subword targets and are not meaningful):")
    L.append("")
    rows = []
    for vc, b in wic["per"].items():
        for sname, sub in b["subsets"].items():
            rows.append([vc, sname, sub["n"], sub["n_words"]] + [ci(sub["auc"][f"vis_frac_{t}"]) for t in ("90", "95", "99")])
    L += table(["variant/condition", "subset", "n pairs", "lemmas", "vis_frac 0.9", "vis_frac 0.95", "vis_frac 0.99"], rows)

    L.append("## H4b: value beyond cosine (WiC)")
    L.append("")
    L.append("Logistic regression on standardised features (fisher_norm and sym_kl log-transformed), fit on WiC "
             "train and scored on validation; paired cluster bootstrap (lemmas) of the AUC difference; grouped "
             "5-fold cross-validation over train + validation with lemma groups.")
    L.append("")
    rows = []
    for vc, b in wic["per"].items():
        h = b["h4b"]
        if "skipped" in h:
            rows.append([vc, "skipped", "", "", "", ""])
            continue
        for k in ("vis_frac_95", "fisher_norm", "sym_kl"):
            rows.append([vc, f"cosine + {k}", f(h["validation_auc"]["cosine"]), f(h["validation_auc"][k]),
                         ci(h[f"validation_auc_diff_{k}"]),
                         f"{f(h['cv']['mean_auc_diff'][k])} ({h['cv']['fold_diffs_positive'][k]}/{len(h['cv']['fold_auc'][k])} folds > 0)"])
    L += table(["variant/condition", "model", "val AUC cosine", "val AUC model", "val AUC diff [95% CI]",
                "CV mean AUC diff"], rows)

    # ---------------------------------------------------------------- samples, exclusions
    L.append("## Sample sizes and exclusions")
    L.append("")
    L.append(f"Corpus: {pos['n_sentences']} sentences, {pos['n_nonspecial_tokens']} non-special tokens (max_len {cfg.max_len}). "
             f"`uniform`: {pos['uniform']['n']} positions in {pos['uniform']['n_sentences']} sentences (at most "
             f"{pos['uniform']['max_per_sentence']} per sentence). `types`: {pos['types']['n_types']} types "
             f"({', '.join(f'{k} {v}' for k, v in pos['types']['by_class'].items())}), {pos['types']['n_positions']} positions; "
             f"{pos['types']['n_types_fewer_than_per_type']} types had fewer than {cfg.types_per_type} occurrences. "
             f"WiC: {pos['wic']['n_ok']} of {pos['wic']['n_records']} pairs usable ({pos['wic']['n_excluded']} excluded: "
             f"target not found or offsets not verified); {pos['wic']['n_ok_train']} train, {pos['wic']['n_ok_validation']} "
             f"validation; {pos['wic']['n_single_subword']} single-subword, {pos['wic']['n_same_surface']} same surface form.")
    L.append("")
    rows = []
    for vc, b in e1["per"].items():
        rows.append([vc, b["n_positions"], b["spaces"]["h"]["n_invalid_fisher"], b["spaces"]["g"]["n_invalid_fisher"],
                     f(b["dropped"]["median"], 4), f(b["dropped"]["mean"], 4), f(b["dropped"]["q75"], 4), f(b["dropped"]["max"], 4),
                     f(b["entropy"]["median"], 3), f(b["top1_is_orig"])])
    L.append("E1 positions, invalid Fishers (tr F = 0) and dropped mass outside the top K = "
             f"{cfg.K} (median / mean / q75 / max), entropy H(p) in nats, share of positions whose top-1 is the original token:")
    L.append("")
    L += table(["variant/condition", "positions", "invalid F_h", "invalid F_g", "dropped median", "dropped mean",
                "dropped q75", "dropped max", "median H(p)", "top-1 = original"], rows)
    rows = [[vc, b["n_types"], b["n_positions"], b["n_invalid_fisher"], f(b["mean_dropped"]["median"], 4),
             f(b["mean_H"]["median"], 3)] for vc, b in e2["per"].items()]
    L.append("E2 types (invalid = mean Fisher with zero trace), median over types of the mean dropped mass and mean H(p):")
    L.append("")
    L += table(["variant/condition", "types", "positions", "invalid", "dropped", "H(p)"], rows)
    rows = [[vc, b["n_pairs"], b["n_invalid_fisher"], b["n_zero_delta"], f(b["r12_95"]["median"], 0),
             f(b["dropped"]["median"], 4)] for vc, b in wic["per"].items()]
    L.append("WiC pairs (invalid = a zero-trace Fisher at either occurrence; zero delta = identical states):")
    L.append("")
    L += table(["variant/condition", "pairs", "invalid Fisher", "zero delta", "median r12 (0.95)", "dropped median"], rows)
    if cons:
        L.append("Cache consistency (p from the live fp32 h against p from the fp16-cached h; first rows of each store):")
        L.append("")
        rows = [[k, v["n_rows"], f(v["kl_mean"]), f(v["kl_max"]), f(v["top1_agreement"], 4),
                 f(v["pr_h_rel_diff_median"]), f(v["pr_h_rel_diff_max"])] for k, v in cons.items()]
        L += table(["store", "rows", "KL mean", "KL max", "top-1 agreement", "PR(F_h) rel. diff median", "max"], rows)
    if timings or disk:
        L.append("Run: " + ", ".join(f"{k} {C.fmt_dt(v['seconds'])}" for k, v in timings.items())
                 + (f"; cache {disk.get('total_bytes', 0) / 2 ** 30:.2f} GiB" if disk else "") + ".")
        L.append("")
    return "\n".join(L)


def run(cfg: C.Config) -> None:
    with C.StageTimer(cfg, "report"):
        md = build(cfg)
        cfg.report_dir.mkdir(parents=True, exist_ok=True)
        p = cfg.report_dir / "M1-results.md"
        p.write_text(md)
        C.log(f"report written to {p}")

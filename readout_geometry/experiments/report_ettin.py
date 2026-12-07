"""Stage ``report`` of the Ettin run: ``report/rg/ettin-<size>-results.md`` (smoke:
``report/rg/smoke/ettin-<size>-results.md``), built only from the JSON outputs of the other stages
(and, as a reference column, from the existing M1 JSON in ``runs/rg/m1`` if present). No number is
typed by hand; verdicts use the M1 rules (:func:`common.verdict`)."""
from __future__ import annotations

import time
from pathlib import Path

from ..models import read_offset_for
from . import common as C
from . import report_followup as RF
from .report import _holm, ci, f, table

BERT_M1 = Path("runs/rg/m1")


# --------------------------------------------------------------------------------------------
# loading


def _load(cfg: C.Config) -> dict | None:
    out = cfg.out
    if not ((out / "e1" / "summary.json").exists() and (out / "e2" / "summary.json").exists()):
        return None
    j = lambda p: C.read_json(p) if p.exists() else {}  # noqa: E731
    return {"cfg": cfg, "e1": C.read_json(out / "e1" / "summary.json"), "e2": C.read_json(out / "e2" / "summary.json"),
            "ocheck": j(out / "extract" / "offset_check.json"), "cons": j(out / "extract" / "consistency.json"),
            "disk": j(out / "extract" / "disk.json"), "timings": j(out / "timings.json")}


def _hf_config_signature(name: str) -> dict:
    from transformers import AutoConfig
    d = AutoConfig.from_pretrained(name, local_files_only=True).to_dict()
    return {k: v for k, v in d.items() if k not in ("_name_or_path", "transformers_version")}


def _borrowed_init(R: dict, m: str) -> dict:
    """H9 inputs for model m: its own init, or the identical init of ``h9_from`` (checked: same HF
    config, read offset, conditions and position sets). Returns {"source": str | None, "e1": ..., "e2": ...}."""
    cfg = R[m]["cfg"]
    prim = cfg.primary
    if "init" in cfg.variants:
        return {"source": f"own init ({m})", "e1": R[m]["e1"]["per"].get(f"init/{prim}"),
                "e2": R[m]["e2"]["per"].get(f"init/{prim}")}
    ref = C.ETTIN_MODELS[m]["h9_from"]
    if ref is None or ref not in R or "init" not in R[ref]["cfg"].variants:
        return {"source": None, "e1": None, "e2": None}
    rc = R[ref]["cfg"]
    same = (_hf_config_signature(cfg.model_name) == _hf_config_signature(rc.model_name)
            and read_offset_for(cfg.model_name) == read_offset_for(rc.model_name)
            and tuple(cfg.conditions) == tuple(rc.conditions) and cfg.pdir == rc.pdir)
    if not same:
        return {"source": None, "e1": None, "e2": None}
    return {"source": f"init of {ref} (identical config, seed, read offset, inputs)",
            "e1": R[ref]["e1"]["per"].get(f"init/{prim}"), "e2": R[ref]["e2"]["per"].get(f"init/{prim}")}


def _hyp(R: dict, m: str) -> dict:
    """Verdict rows for model m (H2 perm, H2 perm_freq, H3), with H9 from :func:`_borrowed_init`."""
    e1, e2 = R[m]["e1"], R[m]["e2"]
    bi = _borrowed_init(R, m)
    rows = {}
    for ctrl in ("perm", "pf"):
        h = e1["H2"][ctrl]
        it = bi["e1"]["spaces"]["h"][f"log_pr_ratio_{ctrl}"] if bi["e1"] else None
        h9 = C.h9_check(h["trained"]["estimate"], it["estimate"]) if it else None
        rows[f"H2 ({'perm' if ctrl == 'perm' else 'perm_freq'})"] = {
            "statistic": f"median log(PR/PR_{'perm' if ctrl == 'perm' else 'perm_freq'})", "trained": h["trained"],
            "init": it, "h9": h9, "verdict": C.verdict(h["ci_excludes_0_negative"], h9, h["K_sweep_same_sign"]),
            "p": h["trained"].get("p0")}
    h = e2["H3"]
    it = bi["e2"]["thresholds"]["95"]["phi"] if bi["e2"] else None
    h9 = C.h9_check(h["trained"]["estimate"] - 1, it["estimate"] - 1) if it else None
    rows["H3"] = {"statistic": "median phi_S over types (0.95)", "trained": h["trained"], "init": it, "h9": h9,
                  "verdict": C.verdict(h["ci_below_1"], h9, h["threshold_sweep_same_sign"]), "p": h["trained"].get("p1")}
    return {"rows": rows, "init_source": bi["source"]}


def _bert_reference() -> dict | None:
    """M1 numbers for bert-base-uncased (masked, trained), read from JSON only."""
    p1, p2 = BERT_M1 / "e1" / "summary.json", BERT_M1 / "e2" / "summary.json"
    if not (p1.exists() and p2.exists()):
        return None
    e1, e2 = C.read_json(p1), C.read_json(p2)
    try:
        b = e1["per"]["trained/masked"]
        t = e2["per"]["trained/masked"]["thresholds"]["95"]
        return {"acc": b["top1_is_orig"], "nll": b.get("nll_mean"), "H": b["entropy"]["median"],
                "pr": b["spaces"]["h"]["pr"]["median"], "pr_over_expH": b["spaces"]["h"]["pr_over_expH"]["median"],
                "r": [b["spaces"]["h"]["r"][k]["median"] for k in sorted(b["spaces"]["h"]["r"])],
                "lr_perm": b["spaces"]["h"]["log_pr_ratio_perm"], "lr_pf": b["spaces"]["h"]["log_pr_ratio_pf"],
                "H2_perm": e1["H2"]["perm"]["verdict"], "H2_pf": e1["H2"]["pf"]["verdict"],
                "phi": t["phi"], "phi_mis": t["phi_mismatched"], "phi_rand": t["phi_random"],
                "pca": (t["rho_pca_S"]["median"], t["rho_pca_all"]["median"]), "H3": e2["H3"]["verdict"],
                "K": e1.get("K")}
    except KeyError:
        return None


# --------------------------------------------------------------------------------------------
# sections


def _short(m: str) -> str:
    return m.replace("ettin-", "")


def _summary_cells(R, m, variant, hyp=None, cond=None) -> list:
    e1, e2, cfg = R[m]["e1"], R[m]["e2"], R[m]["cfg"]
    prim = cfg.primary if cond is None else cond
    if prim != cfg.primary:
        hyp = None                 # verdicts are decided on the primary condition only
    b = e1["per"][f"{variant}/{prim}"]
    sb = b["spaces"]["h"]
    t = e2["per"][f"{variant}/{prim}"]["thresholds"]["95"]
    sens = e1["sens"].get(f"{variant}/{prim}", {})
    k256 = sens.get("256", {}).get("vs_exact", {})
    ex = sens.get("exact", {})
    rows = [prim, f(read_offset_for(cfg.model_name)),
            f(b["top1_is_orig"]), f(b.get("nll_mean")), f(b["entropy"]["median"]),
            f(sb["pr"]["median"], 2), f(sb["pr_over_expH"]["median"]),
            " / ".join(f(sb["r"][k]["median"], 0) for k in sorted(sb["r"])),
            ci(sb["log_pr_ratio_perm"]), ci(sb["log_pr_ratio_pf"]),
            hyp["rows"]["H2 (perm)"]["verdict"] if hyp else "(not primary)" if prim != cfg.primary else "",
            ci(t["phi"]), ci(t["phi_mismatched"]), ci(t["phi_random"]),
            f"{f(t['rho_pca_S']['median'])} / {f(t['rho_pca_all']['median'])}",
            hyp["rows"]["H3"]["verdict"] if hyp else "(not primary)" if prim != cfg.primary else "",
            f(k256.get("abs_log_pr_over_exact_median")),
            f"{f(sens.get('256', {}).get('log_pr_ratio_perm', {}).get('estimate'))} / "
            f"{f(ex.get('log_pr_ratio_perm', {}).get('estimate'))}"]
    return rows


SUMMARY_ROWS = ["condition", "read offset", "accuracy at read position (top-1 = studied token)",
                "NLL of studied token (nats, mean)", "median H(p) (nats)", "median PR (F_h)", "median PR / exp H(p)",
                "median r at 0.9 / 0.95 / 0.99", "median log(PR/PR_perm) [95% CI]", "median log(PR/PR_perm_freq) [95% CI]",
                "H2 (perm) verdict", "phi_S (0.95) [95% CI]", "phi_S mismatched [95% CI]", "phi_S random [95% CI]",
                "PCA rho Cov_S / Cov_all (ceiling)", "H3 verdict",
                "median abs log(PR_K256 / PR_exact), sens. subsample", "H2 statistic (perm) at K = 256 / exact, sens. subsample"]


def _cross_model(R, H, bert) -> list[str]:
    L = []
    cols, cells = [], []
    for m in C.ETTIN_ORDER:
        if m in R:
            for c in R[m]["cfg"].conditions:
                cols.append(f"{_short(m)} {c} (trained)")
                cells.append(_summary_cells(R, m, "trained", H[m], cond=c))
    for m in C.ETTIN_ORDER:
        if m in R and "init" in R[m]["cfg"].variants:
            for c in R[m]["cfg"].conditions:
                cols.append(f"{_short(m)} {c} (init)")
                cells.append(_summary_cells(R, m, "init", cond=c))
    if bert:
        cols.append("bert-base-uncased M1 (reference)")
        cells.append(["masked", "0", f(bert["acc"]), f(bert["nll"]), f(bert["H"]), f(bert["pr"], 2),
                      f(bert["pr_over_expH"]), " / ".join(f(x, 0) for x in bert["r"]), ci(bert["lr_perm"]),
                      ci(bert["lr_pf"]), bert["H2_perm"], ci(bert["phi"]), ci(bert["phi_mis"]), ci(bert["phi_rand"]),
                      f"{f(bert['pca'][0])} / {f(bert['pca'][1])}", bert["H3"], "n/a", "n/a"])
    rows = [[name] + [c[i] for c in cells] for i, name in enumerate(SUMMARY_ROWS)]
    L += table(["quantity"] + cols, rows)
    if bert:
        L.append(f"The BERT column is copied from `{BERT_M1}/e1/summary.json` and `{BERT_M1}/e2/summary.json` (top-K "
                 f"Fisher, K = {bert['K']}, masked condition, WordPiece tokens, all positions >= 1); n/a where that JSON "
                 "has no such number. It is a reference, not part of any test here.")
        L.append("")
    return L


def _grid(R, title: str, fn) -> list[str]:
    """2x2 grid: rows = final attention / objective, columns = original pretraining."""
    def cell(m):
        return fn(m) if m in R else "not run"
    L = [title, ""]
    L += table(["final model \\ pretrained as", "encoder (MLM)", "decoder (CLM)"],
               [["bidirectional, MLM / MNTP", f"encoder: {cell('ettin-encoder')}", f"enc-from-dec: {cell('ettin-enc-from-dec')}"],
                ["causal, CLM", f"dec-from-enc: {cell('ettin-dec-from-enc')}", f"decoder: {cell('ettin-decoder')}"]])
    return L


def _k_table(R) -> list[str]:
    rows = []
    for m in C.ETTIN_ORDER:
        if m not in R:
            continue
        cfg = R[m]["cfg"]
        for v in cfg.variants:
            sens = R[m]["e1"]["sens"].get(f"{v}/{cfg.primary}", {})
            for K, e in sens.items():
                vx = e.get("vs_exact", {})
                rows.append([_short(m), f"{v}/{cfg.primary}", K, e["n"], f(e["dropped"]["median"], 4), f(e["dropped"]["mean"], 4),
                             f(e["pr"]["median"], 2),
                             f(vx.get("log_pr_over_exact", {}).get("median")),
                             f(vx.get("abs_log_pr_over_exact_median")),
                             f(vx.get("spearman_pr_with_exact")),
                             f(vx.get("r95", {}).get("median"), 0),
                             f(vx.get("r95_minus_exact", {}).get("median"), 1),
                             ci(e["log_pr_ratio_perm"]), ci(e["log_pr_ratio_pf"])])
    return table(["model", "variant/condition", "K", "n", "dropped median", "dropped mean", "median PR",
                  "median log(PR_K/PR_exact)", "median abs log(PR_K/PR_exact)", "Spearman(PR_K, PR_exact)",
                  "median r95", "median r95 - r95_exact", "log(PR/PR_perm)", "log(PR/PR_perm_freq)"], rows)


def _model_section(R, m, hyp) -> list[str]:
    d = R[m]
    cfg, e1, e2 = d["cfg"], d["e1"], d["e2"]
    L = [f"## {cfg.model_name}", ""]
    spec = C.ETTIN_MODELS[m]
    L.append(f"Final model: {spec['attention']} attention, {spec['objective']}; pretrained as {spec['pretrained_as']}. "
             f"Conditions: {', '.join(f'`{c}`' for c in cfg.conditions)} (primary `{cfg.primary}`). Variants: "
             f"{', '.join(f'`{v}`' for v in cfg.variants)}. H9 reference: {hyp['init_source'] or 'none (not evaluated)'}.")
    L.append("")
    vcs = [f"{v}/{c}" for v in cfg.variants for c in cfg.conditions]
    # H2
    L.append(f"### H2 (E1, `uniform` set)")
    L.append("")
    rows = []
    for ctrl, cname in (("perm", "perm"), ("pf", "perm_freq")):
        for vc in vcs:
            for s in ("h", "g"):
                x = e1["per"][vc]["spaces"][s][f"log_pr_ratio_{ctrl}"]
                rows.append([cname, vc, f"F_{s}", ci(x), f(x.get("pr_median"), 2), f(x.get("pr_ctrl_median"), 2),
                             f(x.get("n")), f(x.get("n_excluded_invalid"))])
    L += table(["control", "variant/condition", "space", "median log ratio [95% CI]", "median PR",
                "median PR_control", "n positions", "excluded (invalid)"], rows)
    L.append("Descriptive (D2), F_h:")
    L.append("")
    rows = []
    for vc in vcs:
        b = e1["per"][vc]
        sb = b["spaces"]["h"]
        q, sp = sb["pr_over_expH"], sb["spearman_pr"]
        rows.append([vc, f(b["top1_is_orig"]), f(b.get("nll_mean")), f(b["entropy"]["median"]),
                     f"{f(q['q25'])} / {f(q['median'])} / {f(q['q75'])}", f(sb["frac_pr_le_expH"]),
                     f(sp["expH"]), f(sp["log_freq"]), f(sp["word_initial"]), f(sb["pr"]["median"], 2),
                     f(sb["er"]["median"], 2), " / ".join(f(sb["r"][t]["median"], 0) for t in sorted(sb["r"])),
                     f(sb["tr"]["median"], 4)])
    L += table(["variant/condition", "accuracy", "NLL mean", "median H(p)", "PR/expH q25 / median / q75",
                "share PR <= exp H", "rho(PR, exp H)", "rho(PR, log freq)", "rho(PR, word-initial)", "median PR",
                "median entropy rank", "median r at 0.9 / 0.95 / 0.99", "median tr F_h"], rows)
    for vc in (f"trained/{cfg.primary}", f"init/{cfg.primary}"):
        if vc not in e1["per"]:
            continue
        bins = e1["per"][vc]["spaces"]["h"]["binned_by_expH"]
        if not bins:
            continue
        L.append(f"PR against exp H(p), 10 quantile bins, F_h, {vc} (medians per bin):")
        L.append("")
        L += table(["bin", "exp H range", "n", "PR", "PR_perm", "PR_perm_freq"],
                   [[b["bin"], f"{f(b['expH_lo'], 2)}-{f(b['expH_hi'], 2)}", b["n"], f(b["pr_median"], 2),
                     f(b["pr_perm_median"], 2), f(b["pr_pf_median"], 2)] for b in bins])
    # H3
    L.append("### H3 (E2, `types` set)")
    L.append("")
    rows = []
    for vc, b in e2["per"].items():
        t = b["thresholds"]["95"]
        rows.append([vc, f(b["n_types"]), f(t["r"]["median"], 0), ci(t["phi"]), ci(t["phi_random"]),
                     ci(t["phi_mismatched"]), ci(t["phi_perm"]),
                     f"{f(t['rho_pca_S']['median'])} / {f(t['rho_pca_all']['median'])}",
                     f"{f(t['eta_S']['median'], 2)} / {f(t['eta_all']['median'], 2)}", f(b["kappa"]["median"], 4)])
    L += table(["variant/condition", "types", "median r_S", "phi [95% CI]", "phi random", "phi mismatched",
                "phi perm", "PCA rho Cov_S / Cov_all (ceiling)", "eta Cov_S / Cov_all", "median kappa"], rows)
    L.append("Threshold sweep (median phi_S [95% CI] at 0.9 / 0.95 / 0.99), paired differences and the anisotropy "
             "rerun (top-3 principal directions of Cov_all removed):")
    L.append("")
    rows = []
    for vc, b in e2["per"].items():
        th = b["thresholds"]
        t = th["95"]
        a = t["aniso"]
        rows.append([vc, " / ".join(ci(th[k]["phi"]) for k in ("90", "95", "99")), ci(t["phi_minus_mismatched"]),
                     ci(t["phi_minus_random"]), ci(t["phi_minus_perm"]), ci(a["phi"]), ci(a["phi_minus_mismatched"])])
    L += table(["variant/condition", "phi at 0.9 / 0.95 / 0.99", "phi - phi_mismatched", "phi - phi_random",
                "phi - phi_perm", "aniso phi", "aniso phi - mismatched"], rows)
    rows = []
    for vc, b in e2["per"].items():
        sh = b["split_half_95"]
        rows.append([vc, ci(sh["phi_out_of_sample"]), ci(sh["phi_in_sample"]), ci(sh["in_minus_out"])]
                    + [f"{ci(b['by_class'][c])} (n={b['by_class'][c].get('n', 0)})" if c in b["by_class"] else "n/a"
                       for c in ("word", "continuation", "other")]
                    + [f"{ci(b['partial_spearman_phi_senses'])} (n={b['partial_spearman_phi_senses'].get('n')})"])
    L.append("Split-half check (0.95), phi by token class, and partial Spearman of phi with the WordNet sense count "
             "(controlling for log frequency):")
    L.append("")
    L += table(["variant/condition", "phi out-of-sample", "phi in-sample", "in - out", "word", "continuation",
                "other", "partial rho phi ~ senses"], rows)
    if cfg.e2_shuffled:
        rows = [[v, ci(e2["per"][f"{v}/visible"].get("visible_minus_shuffled_phi"))] for v in cfg.variants]
        L.append("Shuffled-context contrast (per type, phi visible - phi shuffled, threshold 0.95):")
        L.append("")
        L += table(["variant", "median difference [95% CI]"], rows)
    else:
        L.append("Shuffled-context control: not run for this model (see Notes).")
        L.append("")
    # samples / checks
    oc = d["ocheck"]
    if oc:
        rows = []
        for v, x in oc.items():
            for c, y in x["conditions"].items():
                rows.append([v, c, x["read_offset"], f(y["acc_read_offset"]), x["wrong_offset"], f(y["acc_wrong_offset"]),
                             f(y["nll_read_offset"]), f(x["max_abs_logit_diff_split_vs_hf"]), f(x["head_split_ok"]),
                             f(x["offset_ok"]) if v == "trained" else "not required"])
        L.append(f"Read-offset and head-split check (first {next(iter(oc.values()))['n_rows']} `uniform` rows, HF logits):")
        L.append("")
        L += table(["variant", "condition", "read offset", "accuracy", "wrong offset", "accuracy at wrong offset",
                    "NLL at read offset", "max abs logit diff split vs HF", "head split ok", "offset ok"], rows)
    rows = [[vc, b["n_positions"], b["spaces"]["h"]["n_invalid_fisher"], b["spaces"]["g"]["n_invalid_fisher"],
             f(b["entropy"]["median"], 3), f(b["top1_is_orig"])] for vc, b in e1["per"].items()]
    L.append("E1 positions and invalid Fishers (tr F = 0):")
    L.append("")
    L += table(["variant/condition", "positions", "invalid F_h", "invalid F_g", "median H(p)", "top-1 = studied token"], rows)
    rows = [[vc, b["n_types"], b["n_positions"], b["n_invalid_fisher"], f(b["mean_H"]["median"], 3)]
            for vc, b in e2["per"].items()]
    L.append("E2 types:")
    L.append("")
    L += table(["variant/condition", "types", "positions", "invalid", "median of mean H(p)"], rows)
    L.append("Random-subspace sanity check (expected about 1):")
    L.append("")
    L += table(["variant/condition", "median phi_random [95% CI]", "ratio-of-means median"],
               [[vc, ci(x["median_phi_random"]), f(x["ratio_of_means"]["median"])] for vc, x in e2["sanity_random_phi"].items()])
    if d["cons"]:
        rows = [[k, v["n_rows"], f(v["kl_mean"]), f(v["kl_max"]), f(v["top1_agreement"], 4),
                 f(v["pr_h_rel_diff_median"]), f(v["pr_h_rel_diff_max"])] for k, v in d["cons"].items()]
        L.append("Cache consistency (p from the live fp32 h against p from the fp16-cached h; PR from top-256 F_h):")
        L.append("")
        L += table(["store", "rows", "KL mean", "KL max", "top-1 agreement", "PR rel. diff median", "max"], rows)
    if d["timings"] or d["disk"]:
        L.append("Run: " + ", ".join(f"{k} {C.fmt_dt(v['seconds'])}" for k, v in d["timings"].items())
                 + (f"; cache {d['disk'].get('total_bytes', 0) / 2 ** 30:.3f} GiB" if d["disk"] else "") + ".")
        L.append("")
    return L


# --------------------------------------------------------------------------------------------


def build(size: str = "17m", smoke: bool = False, out: str | Path | None = None) -> str:
    cfgs = {m: C.get_ettin_config(m, size, smoke, out) for m in C.ETTIN_ORDER}
    R = {m: x for m, x in ((m, _load(c)) for m, c in cfgs.items()) if x is not None}
    if not R:
        raise FileNotFoundError("no Ettin model has both E1 and E2 summaries")
    H = {m: _hyp(R, m) for m in R}
    any_cfg = next(iter(R.values()))["cfg"]
    root = any_cfg.out.parent
    psum_p = any_cfg.pdir / "positions_summary.json"
    psum = C.read_json(psum_p) if psum_p.exists() else {}
    bert = _bert_reference()
    L = [f"# Readout geometry on Ettin {size}: E1 and E2" + (" (SMOKE RUN)" if smoke else ""), ""]
    if smoke:
        L += ["**This is a smoke run on a tiny subset. Its numbers test the pipeline and are not results.**", ""]
    L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from the JSON outputs under `{any_cfg.out.parent}` by "
             "`readout_geometry/experiments/report_ettin.py`. Models: "
             + ", ".join(f"`{R[m]['cfg'].model_name}`" for m in C.ETTIN_ORDER if m in R)
             + (f" (not run: {', '.join(m for m in C.ETTIN_ORDER if m not in R)})" if len(R) < 4 else "")
             + f". Fisher in hidden space (F_h) unless stated, {any_cfg.fisher_label}; the top-K values "
             f"K = {', '.join(str(k) for k in any_cfg.e1_Ks)} are compared with it on a fixed subsample of "
             f"{any_cfg.e1_sens_n} positions. Visible-subspace threshold {any_cfg.threshold}. Bootstrap: "
             f"{any_cfg.n_boot} replicates, percentile 95% intervals (E1 clustered by sentence, E2 over types). "
             "`init`: same architecture with random weights, seed 0.")
    L.append("")
    L.append("Studied position i = the token whose identity is predicted; all token-keyed quantities (type, frequency, "
             "word-initial flag) refer to it. The hidden state is read at i + read offset. Conditions: `masked` (token i "
             "replaced by the mask token), `visible` (input intact), `next` (input intact, causal model: the state at "
             f"i - 1 cannot see token i). All four models use the same position sets (seed {any_cfg.seed}, i >= "
             f"{any_cfg.min_pos}, so the read position is never [CLS]).")
    L.append("")
    rows = []
    for m in C.ETTIN_ORDER:
        if m not in R:
            continue
        c, s = R[m]["cfg"], C.ETTIN_MODELS[m]
        oc = R[m]["ocheck"].get("trained", {})
        rows.append([_short(m), s["attention"], s["objective"], s["pretrained_as"], f(oc.get("read_offset")),
                     ", ".join(c.conditions), ", ".join(c.variants), H[m]["init_source"] or "none"])
    L += table(["model", "attention", "final objective", "pretrained as", "read offset", "conditions (primary first)",
                "variants", "H9 reference"], rows)

    # verdicts
    entries = []
    for m in R:
        for k, r in H[m]["rows"].items():
            entries.append((f"{m} {k}", r["p"]))
    holm = _holm(entries)
    L.append("## Verdicts")
    L.append("")
    L.append("Computed with the M1 rules on the primary condition of each model: `fails` if the 95% CI criterion is not "
             "met; `fails H9 check` if it is met but the random-init control shows an effect of the same sign and at "
             "least half the size; `fails sensitivity sweep` if the point estimate changes side within the K sweep "
             "(H2: K = 64, 256, 1024 and exact) or the 0.9 / 0.99 threshold sweep (H3); `holds (H9 not evaluated)` "
             "where no matching random-init control exists; else `holds`. Holm-adjusted bootstrap p-values over all rows "
             "of this table.")
    L.append("")
    rows = []
    for m in C.ETTIN_ORDER:
        if m not in R:
            continue
        for k, r in H[m]["rows"].items():
            rows.append([_short(m), k, R[m]["cfg"].primary, r["statistic"], ci(r["trained"]), ci(r["init"]) if r["init"] else "n/a",
                         r["verdict"], f(holm.get(f"{m} {k}"))])
    L += table(["model", "hypothesis", "condition", "statistic", "trained estimate [95% CI]", "init estimate [95% CI]",
                "verdict", "Holm p (two-sided)"], rows)

    L.append("## Cross-model summary")
    L.append("")
    L.append("Every condition of each model (the bidirectional models: `masked` and `visible` side by side; verdicts "
             "only on the primary condition), trained and the two random-init controls; E1 quantities on the "
             "`uniform` set, E2 quantities (phi_S, PCA rho) as medians over token types. Columns in 2x2-grid order "
             "(see below).")
    L.append("")
    L += _cross_model(R, H, bert)
    L += _grid(R, "2x2 grid, median log(PR/PR_perm) [95% CI], primary condition, trained (H2 verdict):",
               lambda m: f"{ci(R[m]['e1']['per'][f'trained/{R[m]['cfg'].primary}']['spaces']['h']['log_pr_ratio_perm'])} "
                         f"({H[m]['rows']['H2 (perm)']['verdict']})")
    L += _grid(R, "2x2 grid, median phi_S (0.95) [95% CI], primary condition, trained (H3 verdict):",
               lambda m: f"{ci(R[m]['e2']['per'][f'trained/{R[m]['cfg'].primary}']['thresholds']['95']['phi'])} "
                         f"({H[m]['rows']['H3']['verdict']})")
    L += _grid(R, "2x2 grid, accuracy / NLL at the read position, primary condition, trained:",
               lambda m: f"{f(R[m]['e1']['per'][f'trained/{R[m]['cfg'].primary}']['top1_is_orig'])} / "
                         f"{f(R[m]['e1']['per'][f'trained/{R[m]['cfg'].primary}'].get('nll_mean'))}")

    L.append("## Top-K truncation against the exact Fisher (E1 sensitivity subsample, F_h)")
    L.append("")
    L.append("Same positions for every K. `exact` is the full-vocabulary Fisher; `log(PR_K/PR_exact)` is per position. "
             "The last two columns are the H2 statistic computed at that K (median [95% CI]).")
    L.append("")
    L += _k_table(R)
    L += RF.section_e(root, [m for m in C.ETTIN_ORDER if m in R])

    models = [m for m in C.ETTIN_ORDER if m in R]
    L += RF.section_a(root)
    L += RF.section_b(root, models)
    L += RF.section_c(root, models)
    L += RF.section_d(root)
    L += RF.section_samples(root, models)
    for m in C.ETTIN_ORDER:
        if m in R:
            L += _model_section(R, m, H[m])
    L += RF.section_walltime(root, [Path("runs/rg/ettin17m.out") if not smoke else Path("runs/rg/ettin17m_smoke.out")]
                             + sorted(Path("runs/rg/followup").glob("*.out")))

    L.append("## Notes")
    L.append("")
    notes = [
        "Read offsets are set per model (`readout_geometry.models.READ_OFFSETS`), not inferred; the extraction stage "
        "checks for each trained model that the primary condition is far more accurate at the configured offset than at "
        "the other one, and that the split head reproduces the HF logits (tables in the model sections).",
        "Shuffled-context control (E2): defined for a visible token read at its own position, so it is run for the "
        "encoder only. For the causal models the state at i - 1 does not depend on token i at all, so inserting the "
        "token into a random sentence would only relabel random states. For enc-from-dec the visible state at i - 1 "
        "does see token i (bidirectional attention), so an analogue (insert the token at a random host position j and "
        "read at j - 1) can be defined, but it changes the token at the read position as well; it is not run here.",
        "enc-from-dec `visible`: with the input intact the state at i - 1 sees token i through bidirectional "
        "attention and predicts it almost always (a copy task), which is the analogue of the encoder's `visible` "
        "condition (the encoder copies the token at its own position). `masked` is primary for both.",
        "H9 for enc-from-dec is not evaluated: its random-init model has the same weights as the encoder's init, but it "
        "is read at i - 1 under the mask, which the encoder's init (read at i) does not cover. dec-from-enc uses the "
        "decoder's init, which is the identical computation (same config hence same random weights at seed 0, same "
        "read offset, same condition and positions).",
        "Exact Fisher: F_g = W^T (diag(p) - p p^T) W over the full vocabulary (256 most probable tokens as a centred "
        "factor, the rest with one GEMM, p renormalised in fp32); permuted-codebook controls permute the probabilities "
        "of all non-special ids (uniformly or within log-frequency deciles). The top-K sweep uses the M1 top-K code.",
        "Token classes for the BPE vocabulary: alphabetic tokens with the `Ġ` marker are words; unmarked alphabetic "
        "tokens are words if at least half of their corpus occurrences start a word (`word_ids()`), else continuations.",
    ]
    if psum:
        notes.append(f"Corpus: {psum['n_sentences']} sentences, {psum['n_nonspecial_tokens']} non-special tokens, "
                     f"{psum.get('n_candidate_tokens')} at i >= {psum.get('min_pos')}. `uniform`: {psum['uniform']['n']} "
                     f"positions in {psum['uniform']['n_sentences']} sentences. `types`: {psum['types']['n_types']} types "
                     f"({', '.join(f'{k} {v}' for k, v in psum['types']['by_class'].items())}), "
                     f"{psum['types']['n_positions']} positions; {psum['types']['n_types_fewer_than_per_type']} types had "
                     f"fewer than {any_cfg.types_per_type} occurrences.")
    for n in notes:
        L.append(f"- {n}")
    L.append("")
    return "\n".join(L)


def run(size: str = "17m", smoke: bool = False, out: str | Path | None = None) -> None:
    t0 = time.time()
    md = build(size, smoke, out)
    rd = Path("report/rg/smoke") if smoke else Path("report/rg")
    rd.mkdir(parents=True, exist_ok=True)
    p = rd / f"ettin-{size}-results.md"
    p.write_text(md)
    C.log(f"report written to {p} ({time.time() - t0:.1f}s)")

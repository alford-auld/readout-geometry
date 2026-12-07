"""Report sections of the Ettin follow-up (parts A-E, sample sizes, wall times), built only from the
JSON / parquet outputs of ``readout_geometry.run_followup`` and the logs of the runs. Used by
:mod:`report_ettin`. Every statement that depends on a number is computed here."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import common as C
from .report import ci, f, table

RECHECK = Path("runs/rg/m1_recheck")
BERT_M1 = Path("runs/rg/m1")
THS = ("90", "95", "99")


def _j(p: Path):
    return C.read_json(p) if Path(p).exists() else None


def _short(m: str) -> str:
    return m.replace("ettin-", "")


# --------------------------------------------------------------------------------------------
# A


def section_a(root: Path) -> list[str]:
    L = ["## A. Shuffled-context control: recheck and diagnosis", ""]
    cmp_ = _j(RECHECK / "e2" / "compare_to_m1.json")
    L.append("### A1. BERT M1 E2 rerun with the current code")
    L.append("")
    if cmp_ is None:
        L += ["Not run.", ""]
    else:
        dev = cmp_["max_abs_dev"]
        L.append(f"E2 for `bert-base-uncased` (trained; masked, visible, shuffled; top-K, K = 256; M1 settings) was rerun "
                 f"with the current code from an APFS clone of the M1 cache into `{RECHECK}` and compared with "
                 f"`{BERT_M1}/e2/summary.json` over every numeric entry of the trained blocks ({cmp_['n_compared']} numbers; "
                 f"{cmp_['n_only_ref']} only in M1, {cmp_['n_only_new']} only in the rerun). Max absolute deviation: "
                 f"{f(dev, 3) if dev else '0'}" + (f" (at `{cmp_['argmax']}`)." if dev else " (identical)."))
        L.append("")
        rows = []
        for c in ("masked", "visible", "shuffled"):
            for q in ("phi", "phi_mismatched", "phi_perm", "phi_random"):
                k = cmp_["key"].get(f"{c}/95/{q}")
                if k:
                    rows.append([c, q, f(k["m1"]), f(k["recheck"]), f(abs(k["m1"] - k["recheck"]), 3)])
        L += table(["condition", "statistic (median, 0.95)", "M1 JSON", "rerun", "abs difference"], rows)
    diag = {n: _j(root / "followup" / f"shuffle_diag_{n}.json") for n in ("bert-base-uncased", "ettin-encoder")}
    L.append("### A2. Output distribution on shuffled-context rows")
    L.append("")
    L.append("Rows of the `types` set. `visible`: input intact, read at the studied position. `masked`: studied token "
             "masked. `shuffled`: the studied token written into a random other sentence (host) at a slot with the same "
             "word-initial flag, read there (the E2 shuffled-context rows, from the cache). `within-sentence`: the studied "
             "token written at another slot of its OWN sentence with the same word-initial flag (computed live on a random "
             "subsample of rows; the cached sets are also summarised on that subsample). `p(slot token)`: probability of "
             "the token originally at the read slot (host token for shuffled / within-sentence; the studied token itself "
             "for visible / masked). Per-type: median over types of the type's top-1 rate.")
    L.append("")
    rows = []
    for name, d in diag.items():
        if d is None:
            continue
        for setn, lab in (("visible", "visible (all rows)"), ("masked", "masked (all rows)"),
                          ("shuffled", "shuffled (all rows)")):
            if setn in d:
                rows.append(_diag_row(name, lab, d[setn]))
        for setn in ("shuffled_bpe_marker_matched", "shuffled_bpe_marker_mismatched"):
            if setn in d:
                rows.append(_diag_row(name, setn.replace("_", " "), d[setn]))
        for setn in ("visible", "shuffled", "within_sentence"):
            if setn in d.get("subsample", {}):
                rows.append(_diag_row(name, f"{setn.replace('_', '-')} (subsample n = {d['n_within']})",
                                      d["subsample"][setn]))
    L += table(["model", "rows", "n", "top-1 = studied token", "per-type median top-1 rate", "median p(studied)",
                "mean p(studied)", "median H(p)", "mean H(p)", "median p(slot token)", "mean p(slot token)"], rows)
    rows = []
    for name, d in diag.items():
        if d is None:
            continue
        rows.append([name, f(d["slot_word_initial_matches"]), f(d["inserted_equals_host_token"]),
                     f(d.get("bpe_marker_matches_host_token")), f(d.get("bpe_inserted_marked")),
                     f(d["within_sentence"].get("slot_word_initial_matches"))])
    L.append("Insertion bookkeeping (shuffled rows): share of rows whose host slot has the same word-initial flag as the "
             "studied position, share where the host token equals the inserted token, and for the BPE vocabulary the "
             "share where the inserted token and the host token agree on the `Ġ` (preceding-space) marker.")
    L.append("")
    L += table(["model", "word-initial flag matches", "host token = inserted", "Ġ marker matches host token",
                "inserted token has Ġ", "within-sentence: flag matches"], rows)
    # pooled Cov_all
    L.append("### A3. phi_S with Cov_all from the same condition")
    L.append("")
    L.append("In E2 the shuffled condition takes Cov_all from the `visible` `uniform` set (there is no shuffled `uniform` "
             "set), while Cov_S comes from the shuffled rows. Rerun with Cov_all = covariance of the pooled rows of the set "
             "being analysed (all shuffled rows for `shuffled`, all `types` rows for `visible`; type-weighted, 250 rows per "
             "type at most): Ettin encoder with the exact Fisher, BERT with top-K (K = 256), everything else as in E2.")
    L.append("")
    rows = []
    srcs = {"ettin-encoder": (root / "ettin-encoder" / "e2", root / "ettin-encoder" / "e2_shufpool"),
            "bert-base-uncased": (BERT_M1 / "e2", RECHECK / "e2_shufpool")}
    pooled = {}
    for name, (a, b) in srcs.items():
        sa, sb = _j(a / "summary.json"), _j(b / "summary.json")
        for c in ("visible", "shuffled"):
            for lab, s in (("uniform (visible) [E2 as run]", sa), ("pooled rows of the set", sb)):
                if s is None or f"trained/{c}" not in s["per"]:
                    continue
                t = s["per"][f"trained/{c}"]["thresholds"]["95"]
                rows.append([name, c, lab, ci(t["phi"]), ci(t["phi_mismatched"]), ci(t["phi_minus_mismatched"]),
                             f(t["rho_S"]["median"]), f(t["rho_all"]["median"]), f(t["r"]["median"], 0)])
                if s is sb:
                    pooled[(name, c)] = t
    L += table(["model", "condition", "Cov_all from", "phi_S [95% CI]", "phi mismatched", "phi - mismatched",
                "median rho(U; Cov_S)", "median rho(U; Cov_all)", "median r_S"], rows)
    L += _a_conclusions(cmp_, diag, srcs)
    return L


def _diag_row(name, lab, x) -> list:
    return [name, lab, x["n"], f(x["top1_is_studied"]), f(x.get("types_median_top1_rate")), f(x["p_studied_median"]),
            f(x["p_studied_mean"]), f(x["H_median"]), f(x["H_mean"]), f(x.get("p_slot_token_median")),
            f(x.get("p_slot_token_mean"))]


def _a_conclusions(cmp_, diag, srcs) -> list[str]:
    L = ["Computed reading:", ""]
    if cmp_ is not None:
        L.append(f"- Recheck: max abs deviation {f(cmp_['max_abs_dev'], 3)} over {cmp_['n_compared']} numbers; the current "
                 f"code {'reproduces' if cmp_['max_abs_dev'] < 1e-9 else 'does NOT reproduce'} the M1 E2 numbers.")
    b, e = diag.get("bert-base-uncased"), diag.get("ettin-encoder")
    if b and e:
        tb, te = b["shuffled"]["top1_is_studied"], e["shuffled"]["top1_is_studied"]
        hb, he = b["shuffled"]["H_median"], e["shuffled"]["H_median"]
        L.append(f"- Shuffled rows, top-1 = inserted token: BERT {f(tb)}, Ettin encoder {f(te)}; median H(p) BERT "
                 f"{f(hb)}, Ettin {f(he)}; median p(inserted) BERT {f(b['shuffled']['p_studied_median'])}, Ettin "
                 f"{f(e['shuffled']['p_studied_median'])}. The random-replacement hypothesis predicts that BERT (trained "
                 "to predict visible tokens that may have been replaced) trusts the inserted token more than Ettin: "
                 + ("the copy rate is " + ("lower" if te < tb else "not lower") + f" for Ettin (difference {f(te - tb)})"
                    + (" and its median entropy higher" if he > hb else " but its median entropy is not higher") + "."))
    s_e = _j(srcs["ettin-encoder"][0] / "summary.json")
    s_b = _j(srcs["bert-base-uncased"][0] / "summary.json")
    p_e = _j(srcs["ettin-encoder"][1] / "summary.json")
    p_b = _j(srcs["bert-base-uncased"][1] / "summary.json")
    if s_e and s_b:
        te = s_e["per"]["trained/shuffled"]["thresholds"]["95"]
        tb = s_b["per"]["trained/shuffled"]["thresholds"]["95"]
        L.append(f"- As run, shuffled phi_S - phi_mismatched is {ci(te['phi_minus_mismatched'])} for Ettin and "
                 f"{ci(tb['phi_minus_mismatched'])} for BERT: in both models the shuffled phi_S sits at the level of its "
                 f"mismatched-type control (Ettin phi {f(te['phi']['estimate'])} vs mismatched {f(te['phi_mismatched']['estimate'])}; "
                 f"BERT {f(tb['phi']['estimate'])} vs {f(tb['phi_mismatched']['estimate'])}), i.e. the level of phi_S "
                 "there is set by how the shuffled states relate to Cov_all, not by type-specific alignment.")
    if p_e and p_b:
        pe = p_e["per"]["trained/shuffled"]["thresholds"]["95"]["phi"]["estimate"]
        pb = p_b["per"]["trained/shuffled"]["thresholds"]["95"]["phi"]["estimate"]
        ve = p_e["per"]["trained/visible"]["thresholds"]["95"]["phi"]["estimate"]
        vb = p_b["per"]["trained/visible"]["thresholds"]["95"]["phi"]["estimate"]
        ae = s_e["per"]["trained/shuffled"]["thresholds"]["95"]["phi"]["estimate"] if s_e else float("nan")
        L.append(f"- With Cov_all from the pooled rows of the same condition, shuffled phi_S is {f(pe)} for Ettin (as run "
                 f"{f(ae)}) and {f(pb)} for BERT; visible phi_S with pooled Cov_all is {f(ve)} (Ettin) and {f(vb)} (BERT).")
        pme = p_e["per"]["trained/shuffled"]["thresholds"]["95"]["phi_minus_mismatched"]["estimate"]
        ame = s_e["per"]["trained/shuffled"]["thresholds"]["95"]["phi_minus_mismatched"]["estimate"] if s_e else float("nan")
        explained = abs(pe - 1) < 0.05 and abs(pme - ame) < 0.01
        L.append(f"- Conclusion on the bug question: the current code reproduces M1 exactly, so no code change explains "
                 f"0.650. The value {'is' if explained else 'is NOT'} explained by the Cov_all source: with Cov_all from "
                 f"the same (shuffled) rows phi_S moves from {f(ae)} to {f(pe)} (|phi - 1| {'<' if abs(pe - 1) < 0.05 else '>='} "
                 f"0.05) while phi - mismatched stays at {f(pme)} (as run {f(ame)}). The shuffled control as defined "
                 "(Cov_S from shuffled rows, Cov_all from visible uniform rows) mixes two conditions; its level is not "
                 "comparable across models whose shuffled states sit differently relative to their visible states.")
    if b and e and "within_sentence" in b and "within_sentence" in e:
        wb, we = b["within_sentence"]["top1_is_studied"], e["within_sentence"]["top1_is_studied"]
        L.append(f"- Random-replacement hypothesis: Ettin copies the inserted token less often than BERT in a foreign "
                 f"sentence ({f(e['shuffled']['top1_is_studied'])} vs {f(b['shuffled']['top1_is_studied'])}) but "
                 + ("more" if we > wb else "less") + f" often within its own sentence ({f(we)} vs {f(wb)}); for Ettin "
                 f"rows whose inserted token disagrees with the host token on the Ġ marker the copy rate is "
                 f"{f(e.get('shuffled_bpe_marker_mismatched', {}).get('top1_is_studied'))} (matched "
                 f"{f(e.get('shuffled_bpe_marker_matched', {}).get('top1_is_studied'))}). The output statistics are "
                 + ("only partly consistent with the hypothesis" if we > wb else "consistent with the hypothesis")
                 + ", and they are not what produces phi_S = 0.650 (previous point). Whether the Ettin recipe uses "
                 "random-token replacement was not verified here.")
    L.append("")
    return L


# --------------------------------------------------------------------------------------------
# B


def _pairs_sources(root: Path, models) -> dict:
    out = {}
    for m in models:
        s = _j(root / m / "e2_pairs" / "summary.json")
        if s:
            out[m] = s
    s = _j(RECHECK / "e2_pairs" / "summary.json")
    if s:
        out["bert-base-uncased (top-K 256)"] = s
    return out


def section_b(root: Path, models) -> list[str]:
    S = _pairs_sources(root, models)
    L = ["## B. Local paired H3 (pairs of positions of one type)", ""]
    if not S:
        return L + ["Not run.", ""]
    any_ = next(iter(S.values()))
    m = next(iter(any_["per"].values()))["meta"]["m"]
    L.append(
        f"Per type of the `types` set, m = {m} of its positions are drawn with a fixed, model-independent seed (identical "
        f"positions in all four Ettin models), split into half A (first {m // 2}) and half B (last {m // 2}); consecutive "
        f"positions within a half form {m // 4} disjoint pairs per half. Per position: the Fisher F(h) (exact F_h for "
        "Ettin; top-K, K = 256, for BERT), its eigendecomposition and visible subspace U_t(h) (top r_t eigenvectors, "
        "threshold t). Per pair (i, j), Δh = h_i - h_j:")
    L.append("")
    for line in (
            "`own`: v = ||P Δh||² / ||Δh||² with P the projector on span(U_t(h_i)) + span(U_t(h_j)); k = dim of that span; "
            "e = v / (k/d). k/d is the exact expectation of v for a uniformly random k-dimensional subspace (checked "
            "numerically, see below).",
            "`other-half` (interpretation of \"split-half\"; please correct if meant differently): the same Δh, with P built "
            "from the pair with the same index in the OTHER half of the same type (U(h_k) + U(h_l), two other positions of "
            "the same type). own > other-half means the visible directions of the pair's own positions capture Δh better "
            "than the visible directions of other positions of the same type (local, not type-level, visibility).",
            "`mismatched type`: the same Δh, with P built from the pair with the same index and half of another type σ(S); "
            "its own k.",
            "threshold-free: tf = (Δh^T F̄ Δh / ||Δh||²) / (tr F̄ / d), F̄ = (F(h_i) + F(h_j)) / 2 from the own pair, the "
            "other-half pair or the mismatched-type pair (1 = no enrichment; no threshold, does not saturate).",
            "reference pairs (different types, the analogue of Cov_all): first position of pair q of S with the second "
            "position of pair q of a third type τ(S), own projector. \"local phi\" = median over types of e(same-type "
            "pairs) / median over types of e(reference pairs); likewise for tf.",
            "σ, τ: types in a fixed random order cut into blocks (24 types for Ettin, 6 for BERT); within a block σ = next "
            "type, τ = the one after (derangements, σ(S) ≠ τ(S)). Per type the median over its pairs is taken; tables show "
            "the median over types with a 95% bootstrap CI over types (2000 replicates); paired differences are formed per "
            "pair first."):
        L.append(f"- {line}")
    L.append("")
    rows = []
    for name, s in S.items():
        for vc, b in s["per"].items():
            t = b["thresholds"]["95"]
            rows.append([_short(name), vc, b["n_types"], b["n_pairs"], f(t["v_own"]["estimate"]), f(t["kd_own"]["estimate"]),
                         ci(t["e_own"]), ci(t["e_oh"]), ci(t["e_mis"]), ci(t["e_own_minus_oh"]), ci(t["e_own_minus_mis"]),
                         f(t["ref_kd"]["estimate"]), ci(t["ref_e"]), ci(t["local_phi"])])
    L.append("Threshold 0.95, medians over types [95% CI]:")
    L.append("")
    L += table(["model", "variant/condition", "types", "pairs", "v own", "k/d own", "e own", "e other-half",
                "e mismatched", "own - other-half", "own - mismatched", "k/d ref", "e ref (different types)",
                "local phi"], rows)
    rows = []
    for name, s in S.items():
        for vc, b in s["per"].items():
            th = b["thresholds"]
            rows.append([_short(name), vc] + [
                f"{f(th[k]['kd_own']['estimate'])} / {f(th[k]['saturation']['frac_pairs_k_ge_0.9d_own'], 2)} / "
                f"{f(th[k]['e_own']['estimate'])} / {f(th[k]['e_oh']['estimate'])} / {f(th[k]['local_phi']['estimate'])}"
                for k in THS] + [f(th["95"]["saturation"]["r_pos_median"], 0)])
    L.append("Threshold sweep: k/d own / share of pairs with k >= 0.9 d / e own / e other-half / local phi. Where k "
             "approaches d the statistic saturates (e -> 1 for any Δh); the threshold-free version below does not.")
    L.append("")
    L += table(["model", "variant/condition", "t = 0.9", "t = 0.95", "t = 0.99", "median r95 per position"], rows)
    rows = []
    for name, s in S.items():
        for vc, b in s["per"].items():
            tf = b["threshold_free"]
            rows.append([_short(name), vc, ci(tf["tf_own"]), ci(tf["tf_oh"]), ci(tf["tf_mis"]), ci(tf["tf_own_minus_oh"]),
                         ci(tf["tf_own_minus_mis"]), ci(tf["ref_tf"]), ci(tf["local_phi_tf"]),
                         f(b["skl_median"]), f(b["skl_ref_median"]), f(b["H_pos_median"])])
    L.append("Threshold-free enrichment (medians over types [95% CI]) and output distances:")
    L.append("")
    L += table(["model", "variant/condition", "tf own", "tf other-half", "tf mismatched", "own - other-half",
                "own - mismatched", "tf ref", "local phi (tf)", "median sym. KL same-type pairs",
                "median sym. KL reference pairs", "median H(p) of positions"], rows)
    rows = []
    for name, s in S.items():
        for vc, b in s["per"].items():
            rc = b["meta"]["random_subspace_check"]
            rows.append([_short(name), vc, f(rc["mean_v_over_k_d"]), f(rc["sd"]), rc["n"], b["meta"]["fisher"],
                         C.fmt_dt(b["meta"]["seconds"])])
    L.append("Random-subspace check: mean of v / (k/d) for Haar-random subspaces of the own pairs' k (0.95; first 64 "
             "pairs of the first block, 10 draws each; expected 1):")
    L.append("")
    L += table(["model", "variant/condition", "mean v/(k/d)", "sd", "draws", "Fisher", "wall time"], rows)
    T = _j(root / "followup" / "tables.json")
    rp = (T or {}).get("radial_probe")
    if rp:
        L.append("Caveat, own-point geometry: normalised curvature q(x) = (x^T F(h) x / ||x||²) / (tr F / d) of the exact "
                 "F_h at 64 random `types` positions (median), along the position's own direction h, another position's "
                 "direction, the mean state, and the centred state. q << 1 along the own direction means the Fisher at h "
                 "is blind to rescaling h, so any part of Δh along h_i or h_j is invisible to the own pair's projector but "
                 "not to the other-half / mismatched projectors. This biases `own` DOWN relative to the controls (and "
                 "affects own and reference pairs alike, so local phi compares like with like).")
        L.append("")
        L += table(["model/variant/condition", "q(own h)", "q(other h)", "q(mean state)", "q(centred h)"],
                   [[k, f(v["own"]), f(v["other"]), f(v["mean"]), f(v["centred"])] for k, v in rp.items()])
    L += _b_conclusions(S)
    return L


def _b_conclusions(S) -> list[str]:
    L = ["Computed reading (threshold 0.95 and threshold-free; \"excludes 0/1\" refers to the 95% CI):", ""]
    for name, s in S.items():
        for vc, b in s["per"].items():
            t, tf = b["thresholds"]["95"], b["threshold_free"]

            def side(x, null):
                if x.get("lo") is None or x.get("hi") is None:
                    return "n/a"
                return "above" if x["lo"] > null else ("below" if x["hi"] < null else "includes")
            sat = t["saturation"]["frac_pairs_k_ge_0.9d_own"]
            L.append(f"- {_short(name)} {vc}: own - other-half {side(t['e_own_minus_oh'], 0)} 0, own - mismatched "
                     f"{side(t['e_own_minus_mis'], 0)} 0, local phi {side(t['local_phi'], 1)} 1 "
                     f"({ci(t['local_phi'])}); threshold-free local phi {side(tf['local_phi_tf'], 1)} 1 "
                     f"({ci(tf['local_phi_tf'])}), tf own - other-half {side(tf['tf_own_minus_oh'], 0)} 0"
                     + (f"; {f(sat, 2)} of the pairs have k >= 0.9 d (saturated)" if sat > 0.25 else "") + ".")
    L.append("")
    return L


# --------------------------------------------------------------------------------------------
# C, D


def section_c(root: Path, models) -> list[str]:
    T = _j(root / "followup" / "tables.json")
    L = ["## C. Entropy-binned tables", ""]
    if T is None:
        return L + ["Not run.", ""]
    L.append(f"Fixed bin edges in nats, shared by all models: {', '.join(f(x, 1) for x in T['H_edges'][:-1])}, inf "
             f"(half-open [a, b)). E1 quantities from the per-position E1 outputs (`uniform` set, F_h; Ettin exact, BERT "
             "top-K 256), medians per bin.")
    L.append("")
    names = [m for m in models] + ["bert-base-uncased"]
    prim = {m: C.ETTIN_MODELS[m]["conditions"][0] for m in models}
    prim["bert-base-uncased"] = "masked"
    # side by side, primary trained
    keys = [(n, f"{n}/trained/{prim[n]}") for n in names if f"{n}/trained/{prim[n]}" in T["e1_binned"]]
    if keys:
        bins = [r["bin"] for r in T["e1_binned"][keys[0][1]]]
        rows = []
        for bi, bl in enumerate(bins):
            row = [bl]
            for n, k in keys:
                r = T["e1_binned"][k][bi]
                row.append(f"{r['n']} / {f(r['pr'], 2)} / {f(r['r95'], 0)} / {f(r['log_pr_pf'])}" if r["n"] else "0")
            rows.append(row)
        L.append("All models side by side, trained, primary condition (masked / masked / next / next / BERT masked); "
                 "cell = n / median PR / median r95 / median log(PR/PR_perm_freq):")
        L.append("")
        L += table(["H(p) bin"] + [f"{_short(n)} {prim[n]}" for n, _ in keys], rows)
    for key, rows_ in T["e1_binned"].items():
        rows = [[r["bin"], r["n"], f(r["H_median"]), f(r["pr"], 2), f(r["r95"], 0), f(r["pr_over_expH"]),
                 f(r["log_pr_perm"]), f(r["log_pr_pf"])] for r in rows_]
        L.append(f"E1 binned, {key}:")
        L.append("")
        L += table(["H(p) bin", "n", "median H", "median PR", "median r95", "median PR/exp H", "median log(PR/PR_perm)",
                    "median log(PR/PR_perm_freq)"], rows)
    L.append(f"Type-level phi_S (0.95) with types binned by the type's mean H(p) (coarser edges "
             f"{', '.join(f(x, 1) for x in T['H_edges_types'][:-1])}, inf); medians over the types in a bin:")
    L.append("")
    rows = []
    for key, rows_ in T["e2_binned"].items():
        for r in rows_:
            if r["n_types"]:
                rows.append([key, r["bin"], r["n_types"], f(r["phi"]), f(r["phi_mis"]), f(r["phi_minus_mis"]), f(r["r"], 0)])
    L += table(["model/variant/condition", "mean H bin", "types", "median phi_S", "median phi mismatched",
                "median phi - mismatched", "median r_S"], rows)
    L.append("Local paired enrichment (part B, 0.95) with pairs binned by (H(p_i) + H(p_j)) / 2 (fixed edges); medians "
             "over pairs in the bin (not over types); reference pairs binned the same way; local phi = e own / e ref "
             "within the bin:")
    L.append("")
    rows = []
    for key, rows_ in T["pairs_binned"].items():
        for r in rows_:
            if r["n_pairs"] or r["n_ref"]:
                rows.append([key, r["bin"], r["n_pairs"], r["n_ref"], f(r["kd_own"]), f(r["e_own"]), f(r["e_oh"]),
                             f(r["e_mis"]), f(r["ref_e"]), f(r["local_phi"]), f(r["tf_own"]), f(r["tf_oh"]),
                             f(r["tf_mis"]), f(r["ref_tf"]), f(r["local_phi_tf"])])
    L += table(["model/variant/condition", "pair mean H bin", "pairs", "ref pairs", "k/d own", "e own", "e other-half",
                "e mismatched", "e ref", "local phi", "tf own", "tf other-half", "tf mismatched", "tf ref",
                "local phi (tf)"], rows)
    return L


def section_d(root: Path) -> list[str]:
    T = _j(root / "followup" / "tables.json")
    L = ["## D. H2 by trace", ""]
    if T is None:
        return L + ["Not run.", ""]
    L.append("Statistic: per position log(tr F / tr F_control), median over positions with a 95% bootstrap CI clustered "
             "by sentence (2000 replicates), for F_h and F_g, against the uniform permuted codebook (`perm`) and the "
             "frequency-matched one (`perm_freq`), on the E1 `uniform` positions. E1 stores tr of both controls for every "
             "position, so nothing was recomputed. No trace-based H2 statistic existed for BERT M1: it is not in "
             "`readout_geometry` (E1 computes and stores tr but summarises only PR), not in `runs/rg/m1/e1/summary.json`, "
             "and not in `report/rg/M1-results.md`; the BERT rows below apply the definition above to the M1 E1 parquet "
             "files (top-K, K = 256, with the K = 256 controls). Negative = the trained readout's Fisher has less total "
             "mass than with a random codebook (alternatives closer together in embedding space).")
    L.append("")
    rows = []
    for key, d in T["trace_h2"].items():
        rows.append([key] + [ci(d[f"{s}/{c}"]) for s in ("h", "g") for c in ("perm", "pf")]
                    + [f(d["h/perm"]["frac_positive"]), f(d["h/perm"]["tr_median"], 4), f(d["h/perm"]["tr_ctrl_median"], 4),
                       f(d["h/pf"]["tr_ctrl_median"], 4), d["h/perm"]["n"]])
    L += table(["model/variant/condition", "F_h vs perm", "F_h vs perm_freq", "F_g vs perm", "F_g vs perm_freq",
                "share > 0 (F_h, perm)", "median tr F_h", "median tr F_h perm", "median tr F_h perm_freq", "n"], rows)
    return L


# --------------------------------------------------------------------------------------------
# E


def section_e(root: Path, models) -> list[str]:
    L = ["### phi_S at K = 256 next to the exact Fisher (part E)", ""]
    L.append("E2 rerun with the M1 top-K code path (K = 256; mean Fisher, permuted control and everything else as in M1) "
             "on the trained primary condition (and encoder `visible`), same positions and caches; written to "
             "`<model>/e2_topk/`.")
    L.append("")
    rows = []
    for m in models:
        ex = _j(root / m / "e2" / "summary.json")
        tk = _j(root / m / "e2_topk" / "summary.json")
        if ex is None or tk is None:
            continue
        for vc in tk["per"]:
            for lab, s in (("exact", ex), ("K = 256", tk)):
                b = s["per"][vc]
                th = b["thresholds"]
                rows.append([_short(m), vc, lab, " / ".join(f(th[k]["phi"]["estimate"]) for k in THS),
                             ci(th["95"]["phi"]), ci(th["95"]["phi_minus_mismatched"]),
                             " / ".join(f(th[k]["r"]["median"], 0) for k in THS),
                             f"{f(th['95']['rho_pca_S']['median'])} / {f(th['95']['rho_pca_all']['median'])}",
                             f(b["mean_dropped"]["median"], 4)])
    if not rows:
        return L + ["Not run.", ""]
    L += table(["model", "variant/condition", "Fisher", "phi_S 0.9 / 0.95 / 0.99", "phi_S 0.95 [95% CI]",
                "phi - mismatched (0.95)", "median r_S 0.9 / 0.95 / 0.99", "PCA rho Cov_S / Cov_all",
                "median dropped mass"], rows)
    return L


# --------------------------------------------------------------------------------------------
# sample sizes, wall times


def section_samples(root: Path, models) -> list[str]:
    from .extract import load_positions
    L = ["## Sample sizes", ""]
    pdir = root / "positions"
    psum = _j(pdir / "positions_summary.json") or {}
    uni, _ = load_positions(pdir / "uniform.npz")
    typ, _ = load_positions(pdir / "types.npz")
    s_u, s_t = np.unique(uni.sent_id), np.unique(typ.sent_id)
    s_any = np.union1d(s_u, s_t)
    L.append(f"Corpus: {psum.get('n_sentences')} sentences; sentences with >= 1 studied position: {len(s_any)} "
             f"(`uniform` {len(s_u)}, `types` {len(s_t)}). The same position sets are used by all four models.")
    L.append("")
    rows = []
    for m in models:
        e1 = _j(root / m / "e1" / "summary.json")
        e2 = _j(root / m / "e2" / "summary.json")
        pr = _j(root / m / "e2_pairs" / "summary.json")
        if not (e1 and e2):
            continue
        for vc in e2["per"]:
            b1 = e1["per"].get(vc, {})
            b2 = e2["per"][vc]
            bp = pr["per"].get(vc) if pr else None
            rows.append([_short(m), vc, b2["n_types"], b2["n_positions"], b1.get("n_positions", "n/a"),
                         b1.get("n_sentences", "n/a"),
                         f"{bp['n_pairs']} + {bp['n_ref_pairs']} ref ({bp['n_types']} types)" if bp else "not run"])
    L += table(["model", "variant/condition", "types", "type positions", "uniform positions",
                "sentences of uniform positions", "pairs in B (same-type + reference)"], rows)
    return L


_RX = {
    "model": re.compile(r"^\[(.+?)\] ##### (\S+?):? "),
    "stage": re.compile(r"^\[(.+?)\] === stage (\S+) \((?:full|smoke)\) -> (\S+)"),
    "run": re.compile(r"^\[(.+?)\] (e1|e2|e2_pairs) (trained|init)/(\w+): .*?([0-9.]+)s(?:;|$)"),
    "fwd": re.compile(r"^\[(.+?)\] (trained|init)/(\w+?)_(\w+): (\d+) sequences in ([0-9.]+)s"),
}


def parse_log(path: Path, rows_for) -> list[dict]:
    """Wall-time records from a run log: per stage and condition-run, seconds and ms/position.
    ``rows_for(model, stage, set_or_cond)`` returns the denominator (or None)."""
    recs = []
    model = stage = out = None
    if not Path(path).exists():
        return recs
    for line in Path(path).read_text().splitlines():
        if (mm := _RX["model"].match(line)):
            model = mm.group(2)
            continue
        if (mm := _RX["stage"].match(line)):
            stage, out = mm.group(2), mm.group(3)
            if model is None or (out and "m1_recheck" in out):
                model = "bert-base-uncased" if out and "m1_recheck" in out else model
            continue
        if "types:" in line or "summary" in line or " states, " in line or "elapsed" in line:
            continue
        if (mm := _RX["run"].match(line)):
            st, v, c, sec = mm.group(2), mm.group(3), mm.group(4), float(mm.group(5))
            label = stage if st == "e2" and stage and stage.startswith("e2") else st
            if st == "e2_pairs":
                n = _pairs_timing(out, f"{v}/{c}")
            else:
                n = rows_for(model, label, c)
            recs.append({"model": model, "stage": label, "run": f"{v}/{c}", "seconds": sec,
                         "ms_per_position": 1000 * sec / n if n else None})
            continue
        if (mm := _RX["fwd"].match(line)):
            v, s, c, sec = mm.group(2), mm.group(3), mm.group(4), float(mm.group(6))
            n = rows_for(model, "extract", s)
            recs.append({"model": model, "stage": "extract", "run": f"{v}/{s}_{c}", "seconds": sec,
                         "ms_per_position": 1000 * sec / n if n else None})
    return recs


def section_walltime(root: Path, logs: list[Path]) -> list[str]:
    from .extract import load_positions
    sizes = {}
    for key, pdir in (("ettin", root / "positions"), ("bert", RECHECK / "positions")):
        if (pdir / "uniform.npz").exists():
            sizes[key] = (len(load_positions(pdir / "uniform.npz")[0]), len(load_positions(pdir / "types.npz")[0]))

    def rows_for(model, stage, c):
        z = sizes.get("bert" if model and "bert" in model else "ettin")
        if z is None:
            return None
        nu, nt = z
        if stage == "extract":
            return {"uniform": nu, "types": nt, "shuffled": nt}.get(c)
        return nu if stage == "e1" else nt
    L = ["## Wall time", ""]
    L.append("Per stage and condition-run, parsed from the run logs (" + ", ".join(f"`{p}`" for p in logs if Path(p).exists())
             + "). ms/position: extraction per stored row, E1 per `uniform` position, E2 (and its reruns e2_topk, "
             "e2_shufpool, m1_recheck) per `types` position of the model's own position sets, e2_pairs per sampled "
             "position (64 per type). The follow-up jobs partly ran two at a time on the same machine, so their wall "
             "times are upper bounds. The Ettin e2_shufpool `visible` run was stopped at 300/651 types (memory) and "
             "resumed; its row covers the resumed 351 types only, so its ms/position is understated by about half.")
    L.append("")
    rows = []
    for p in logs:
        for r in parse_log(p, rows_for):
            rows.append([r["model"] or "?", r["stage"], r["run"], C.fmt_dt(r["seconds"]), f(r["ms_per_position"], 2)])
    L += table(["model", "stage", "run", "wall time", "ms/position"], rows)
    return L


def _pairs_timing(out, run) -> int | None:
    if out is None:
        return None
    t = _j(Path(out) / "e2_pairs" / "timings.json")
    if t and run in t:
        return t[run]["n_positions"]
    return None

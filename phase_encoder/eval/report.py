"""Build ``report/REPORT.md`` and ``report/fig/*.png`` from logged JSON only (nothing is rerun).

    uv run python -m phase_encoder.eval.report --run runs/pse_100m:PSE --run runs/bert_100m:BERT \
        [--control runs/abl_control_s0 --control ...] [--ablation runs/abl_hbar_frozen:"hbar frozen" ...] \
        [--out report]

``DIR:LABEL`` sets the label (default: the directory name). Sources per run: ``eval/h*.json``
(written by hypotheses.py / sampling.py / sts.py), and the last ``"eval": true`` line and last
training line of ``log.jsonl``. Anything missing is printed as "not run" and never filled in;
"n/a" marks a hypothesis that does not apply to the model type.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import read_log

NOT_RUN = "not run"
NA = "n/a"
KINDS = ("clean", "typo", "synonym", "random", "mask")


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def parse_spec(spec: str) -> tuple[Path, str]:
    d, sep, label = spec.partition(":")
    return Path(d), (label if sep and label else Path(d).name)


def load_run_record(run_dir, label: str | None = None) -> dict:
    run_dir = Path(run_dir)
    rec = {"dir": str(run_dir), "label": label or run_dir.name, "evals": {}, "final_eval": None,
           "last_train": None, "setup": None, "model_type": None, "exists": run_dir.exists()}
    for p in sorted((run_dir / "eval").glob("*.json")) if (run_dir / "eval").exists() else []:
        try:
            rec["evals"][p.stem] = json.loads(p.read_text())
        except json.JSONDecodeError:
            pass
    for r in read_log(run_dir):
        if r.get("setup"):
            rec["setup"] = r
        elif r.get("eval"):
            rec["final_eval"] = r
        elif "step" in r and not r.get("abort"):
            rec["last_train"] = r
    if rec["setup"]:
        rec["model_type"] = rec["setup"].get("model_type")
    cfgp = run_dir / "config.yaml"
    if rec["model_type"] is None and cfgp.exists():
        import yaml
        rec["model_type"] = (yaml.safe_load(cfgp.read_text()) or {}).get("model_type")
    return rec


def res(rec, name):
    """Results dict of an eval, or None if not run."""
    e = rec["evals"].get(name)
    return None if e is None else e.get("results")


def get(d, *path):
    for p in path:
        if d is None:
            return None
        if isinstance(d, dict):
            d = d.get(p)
        elif isinstance(d, (list, tuple)) and isinstance(p, int) and -len(d) <= p < len(d):
            d = d[p]
        else:
            return None
    return d


# --------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------

def fmt(x, nd=4, missing=NOT_RUN):
    if x is None:
        return missing
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if not np.isfinite(x):
        return "nan"
    return f"{x:.{nd}g}"


def fmt_ci(d, nd=4):
    if d is None or d.get("mean") is None:
        return NOT_RUN
    return f"{d['mean']:.{nd}g} [{d['lo']:.{nd}g}, {d['hi']:.{nd}g}]"


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _na_or(rec, name, fn):
    r = res(rec, name)
    if r is None:
        return NOT_RUN
    if "not_applicable" in r:
        return NA
    return fn(r)


# --------------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------------

def section_runs(recs) -> str:
    rows = []
    for r in recs:
        fe, lt = r["final_eval"], r["last_train"]
        pse_miss = NOT_RUN if r["model_type"] in (None, "pse") else NA     # PSE-only fields
        rows.append([r["label"], f"`{r['dir']}`", fmt(r["model_type"]), fmt(get(fe, "step")),
                     fmt(get(fe, "tokens")), fmt(get(fe, "tok_nll")), fmt(get(fe, "tok_acc")),
                     *[fmt(get(fe, f"acc_{k}")) for k in KINDS[1:]],
                     fmt(get(fe, "rec_loss"), missing=pse_miss), fmt(get(fe, "sent_acc"), missing=pse_miss),
                     fmt(get(lt, "violations_total"), missing=pse_miss)])
    hdr = ["run", "dir", "type", "step", "tokens", "tok NLL", "tok acc", *[f"acc {k}" for k in KINDS[1:]],
           "L_rec", "sent acc", "violations"]
    return ("## Training summary (last held-out evaluation in log.jsonl)\n\n"
            "Token metrics over loss positions of the training-time evaluation batches (corrupted views).\n\n"
            + table(hdr, rows))


def section_h1(recs) -> str:
    rows, blk = [], []
    for r in recs:
        h = res(r, "h1")
        fe = r["final_eval"]
        if h is not None and "not_applicable" in h:
            rows.append([r["label"]] + [NA] * 8)
            continue
        rows.append([r["label"], fmt(get(h, "final", "hbar") or get(fe, "hbar")),
                     fmt(get(h, "final", "sigma_m") or get(fe, "sigma_m")),
                     fmt(get(h, "final", "hbar_over_sigma_m2") or get(fe, "hbar_over_sigma_m2")),
                     fmt(get(h, "final", "hbar_over_nn2") or get(fe, "hbar_over_nn2")),
                     fmt(get(h, "frac_near_bound", "clean", "output")),
                     fmt(get(h, "frac_near_bound", "corrupted", "output")),
                     fmt(get(h, "rho", "all_modes", "quantiles", "0.5")),
                     "not run" if h is None else
                     f"{fmt(get(h, 'rho', 'all_modes', 'quantiles', '0.05'))} .. "
                     f"{fmt(get(h, 'rho', 'all_modes', 'quantiles', '0.95'))}"])
        fb = get(h, "frac_near_bound", "clean")
        if fb:
            blk.append([r["label"], fmt(fb["embed"])] +
                       [f"{fmt(a, 3)} / {fmt(b, 3)}" for a, b in zip(fb["after_A"], fb["after_B"])])
    out = ("## H1: ambiguity is irreducible\n\n"
           "hbar values from eval/h1.json if run, otherwise from the last held-out evaluation in log.jsonl. "
           "Near bound: fraction of real output modes with D <= 1.05 hbar^2/4. rho = rho_min + softplus(P) "
           "over the regular vocabulary, all modes. The frozen-hbar ablation is judged by the "
           "ablation table below. Trajectories: `fig/h1_hbar.png`.\n\n"
           + table(["run", "hbar", "sigma_m", "hbar/sigma_m^2", "hbar/NN^2", "near bound (clean)",
                    "near bound (corrupted)", "rho median", "rho 5%..95%"], rows))
    if blk:
        nb = max(len(b) for b in blk) - 2
        out += ("\n\nNear-bound fraction per block on clean input (after A / after B):\n\n"
                + table(["run", "embed"] + [f"block {i}" for i in range(nb)], blk))
    return out


def section_h2(recs) -> str:
    windows = None
    for r in recs:
        w = get(res(r, "h2"), "windows")
        if w:
            windows = w
            break
    if windows is None:
        return "## H2: more context, broader form\n\n" + NOT_RUN + " for every run."
    parts = ["## H2: more context, broader form\n\n"
             "Clean held-out spans, attention restricted to |i - j| <= k. Mean over spans of the per-span "
             "mean, bootstrap 95% CI over spans. Figure: `fig/h2_entropy.png`."]
    for key, title in (("entropy", "Entropy of p(.|i) (nats)"), ("p_true", "Probability of the true token"),
                       ("acc", "Top-1 accuracy")):
        rows = []
        for r in recs:
            h = res(r, "h2")
            if h is None or "not_applicable" in h:
                rows.append([r["label"]] + [NOT_RUN if h is None else NA] * len(windows))
                continue
            rows.append([r["label"]] + [fmt_ci(get(h, key, j), 3) for j in range(len(windows))])
        parts.append(f"**{title}**\n\n" + table(["run"] + [f"k={k}" for k in windows], rows))
    rows = []
    for r in recs:
        h = res(r, "h2")
        if h is None or "not_applicable" in h:
            continue
        rows.append([r["label"], fmt_ci(get(h, "entropy_minus_k0", -1), 3), fmt(get(h, "entropy_trend_spearman")),
                     fmt(get(h, "frac_spans_entropy_max_gt_k0")), fmt(get(r["evals"]["h2"], "settings", "n_spans"))])
    if rows:
        parts.append("**Trend**\n\n" + table(["run", f"H(k={windows[-1]}) - H(k=0)", "Spearman(k, mean H)",
                                              "share of spans with H(max k) > H(0)", "spans"], rows))
    return "\n\n".join(parts)


def section_h3(recs) -> str:
    rows = []
    for r in recs:
        h = res(r, "h3")
        if h is None:
            rows.append([r["label"], NOT_RUN] + [NOT_RUN] * (len(KINDS) + 1))
            continue
        for name, v in (h.get("variants") or {}).items():
            if "not_applicable" in v:
                rows.append([r["label"], name] + [NA] * (len(KINDS) + 1))
                continue
            rows.append([r["label"], name] + [fmt(v.get(f"acc_{k}")) for k in KINDS] + [fmt(v.get("nll_typo"))])
    out = ("## H3: typo correction goes through the correlation c\n\n"
           "Recovery accuracy (argmax == clean token) by corruption kind on fixed-seed corrupted held-out "
           "batches (both views, all positions of that kind); `zero_c_inference` = same weights with c := 0 "
           "after every operation; `compare:*` = other runs on the same batches.\n\n"
           + table(["run", "variant"] + [f"acc {k}" for k in KINDS] + ["NLL typo"], rows))
    mrows = []
    for r in recs:
        m = get(res(r, "h3"), "mechanism")
        if not m:
            continue
        for k in KINDS:
            v = m.get(k)
            if v:
                mrows.append([r["label"], k, fmt(v["corr_channel_shift"]), fmt(v["block_B_shift"]),
                              fmt(v["corr_share"]), fmt(v["net_shift"]), fmt(v["n"])])
    if mrows:
        out += ("\n\nMechanism: mean per position of sum over blocks of ||Delta a|| in block A (the Kalman "
                "correlation term kappa c (beta - b), the only change of a in A) and in block B; share = "
                "A / (A + B).\n\n" + table(["run", "kind", "corr channel", "block B", "share", "net norm(a_out - a_emb)",
                                            "positions"], mrows))
    return out


def section_h4(recs) -> str:
    names = ("independent", "z_first", "mh", "original", "random")
    rows, drows = [], []
    for r in recs:
        h = res(r, "h4")
        if h is None or "not_applicable" in h:
            rows.append([r["label"]] + [NOT_RUN if h is None else NA] * (len(names) + 4))
            continue
        s = r["evals"]["h4"]["settings"]
        rows.append([r["label"]] + [fmt_ci(get(h, "pll_per_token", k), 3) for k in names]
                    + [fmt(h.get("mh_accept_rate"), 3), fmt(h.get("rec_nll_clean_input")),
                       fmt(h.get("rec_nll_masked_input")),
                       f"{s.get('n_spans')} x {s.get('n_samples')}, T={s.get('mh_steps')}"])
        for k, v in (h.get("paired_differences") or {}).items():
            drows.append([r["label"], k, fmt_ci(v, 3)])
    out = ("## H4: z absorbs the total correlation\n\n"
           "PLL per reference token under distilroberta-base (higher = more coherent); mean over spans of the "
           "per-span mean over samples, bootstrap 95% CI. original / random = upper / lower references. "
           "L_rec NLL of the clean tokens given z from the clean or 50%-masked input.\n\n"
           + table(["run"] + [f"PLL {k}" for k in names] + ["MH accept", "L_rec NLL (clean in)",
                                                           "L_rec NLL (masked in)", "spans x samples"], rows))
    if drows:
        out += "\n\nPaired differences over spans:\n\n" + table(["run", "difference", "mean [95% CI]"], drows)
    return out


def section_h5(recs) -> str:
    sims = ("cos_pooled", "cos_mu_K", "log_kernel")
    rows = []
    for r in recs:
        h = res(r, "h5")
        if h is None:
            rows.append([r["label"]] + [NOT_RUN] * (2 * len(sims)))
            continue
        rows.append([r["label"]] + [fmt(get(h, sp, s), 4, NA) for sp in ("test", "validation") for s in sims])
    return ("## H5: sentence embedding quality (STS-B Spearman)\n\n"
            "cos_pooled: cosine of the pooled embedding (baselines: mean pooling; PSE: mean of [a; b] over "
            "tokens); cos_mu_K: cosine of mu_K; log_kernel: log N(mu_1; mu_2, Sigma_1 + Sigma_2). PSE only for "
            "the last two.\n\n"
            + table(["run"] + [f"{sp} {s}" for sp in ("test", "val") for s in sims], rows))


def section_h6(recs) -> str:
    rows, srows = [], []
    for r in recs:
        h = res(r, "h6")
        cal = get(h, "calibration")
        if h is None or cal is None or "not_applicable" in cal:
            rows.append([r["label"]] + [NOT_RUN if h is None else NA] * (3 + len(KINDS)))
        else:
            rows.append([r["label"], fmt(get(cal, "all_positions", "ece")), fmt(get(cal, "loss_positions", "ece")),
                         fmt(get(cal, "all_positions", "n"))]
                        + [fmt(get(cal, "by_kind", k, "ece")) for k in KINDS])
        sp = get(h, "spread")
        if sp:
            for name in ("views_mean_tr", "clean_tr"):
                b = sp[name]
                srows.append([r["label"], name, fmt(b["spearman_tr_spread"]),
                              f"[{fmt(b['ci_tr_spread'][0], 3)}, {fmt(b['ci_tr_spread'][1], 3)}]",
                              fmt(b["spearman_tr_length"]), fmt(b["spearman_spread_length"]),
                              fmt(b["partial_spearman_tr_spread_given_length"]),
                              f"[{fmt(b['ci_partial'][0], 3)}, {fmt(b['ci_partial'][1], 3)}]", fmt(b["n"])])
            st = get(h, "sts_paraphrases")
            if st and "error" not in st:
                srows.append([r["label"], "STS-B pairs >= 4", fmt(st["spearman_tr_spread"]),
                              f"[{fmt(st['ci_tr_spread'][0], 3)}, {fmt(st['ci_tr_spread'][1], 3)}]",
                              fmt(st["spearman_tr_length"]), fmt(st["spearman_spread_length"]),
                              fmt(st["partial_spearman_tr_spread_given_length"]),
                              f"[{fmt(st['ci_partial'][0], 3)}, {fmt(st['ci_partial'][1], 3)}]", fmt(st["n"])])
    out = ("## H6: uncertainty is calibrated\n\n"
           "Token ECE, 15 equal-width bins, confidence = max_v p(v|i), real positions with a regular target "
           "of both corrupted views. Reliability diagrams: `fig/h6_reliability.png`.\n\n"
           + table(["run", "ECE all", "ECE loss pos.", "positions"] + [f"ECE {k}" for k in KINDS], rows))
    if srows:
        out += ("\n\ntr(Sigma_K) vs spread of mu_K over 8 corrupted views (Spearman, bootstrap 95% CI), "
                "with span length as a confounder:\n\n"
                + table(["run", "tr source", "rho(tr, spread)", "CI", "rho(tr, len)", "rho(spread, len)",
                         "partial rho given len", "CI", "spans"], srows))
    return out


ABLATION_METRICS = [
    ("held-out tok NLL", lambda r: get(r["final_eval"], "tok_nll"), "lower"),
    ("typo recovery", lambda r: get(r["final_eval"], "acc_typo"), "higher"),
    ("STS-B test (cos mu_K)", lambda r: get(res(r, "h5"), "test", "cos_mu_K"), "higher"),
    ("STS-B test (log kernel)", lambda r: get(res(r, "h5"), "test", "log_kernel"), "higher"),
    ("ECE all", lambda r: get(res(r, "h6"), "calibration", "all_positions", "ece"), "lower"),
    ("hbar/sigma_m^2", lambda r: get(r["final_eval"], "hbar_over_sigma_m2"), None),
    ("hbar/NN^2", lambda r: get(r["final_eval"], "hbar_over_nn2"), None),
    ("violations", lambda r: get(r["last_train"], "violations_total"), None),
]


def control_band(controls) -> list[dict]:
    out = []
    for name, fn, _ in ABLATION_METRICS:
        vals = [fn(c) for c in controls]
        vals = [float(v) for v in vals if v is not None]
        out.append({"metric": name, "n": len(vals), "mean": float(np.mean(vals)) if vals else None,
                    "min": min(vals) if vals else None, "max": max(vals) if vals else None})
    return out


def section_ablations(controls, ablations) -> str:
    if not controls and not ablations:
        return "## Ablations against the control band\n\nNo control or ablation runs given."
    band = control_band(controls)
    hdr = ["metric", "control mean (n)", "control min..max"] + [a["label"] for a in ablations]
    rows = []
    for (name, fn, _), b in zip(ABLATION_METRICS, band):
        row = [name, f"{fmt(b['mean'])} ({b['n']})" if b["n"] else NOT_RUN,
               f"{fmt(b['min'])} .. {fmt(b['max'])}" if b["n"] else NOT_RUN]
        for a in ablations:
            v = fn(a)
            if v is None:
                row.append(NOT_RUN)
            elif b["n"] >= 2:
                outside = v < b["min"] or v > b["max"]
                row.append(f"{fmt(v)}{' (outside)' if outside else ''}")
            else:
                row.append(fmt(v))
        rows.append(row)
    labels = ", ".join(f"{c['label']} (`{c['dir']}`)" for c in controls) or "none"
    return ("## Ablations against the control band\n\n"
            f"Control runs: {labels}. \"(outside)\" marks a value outside the control min..max (needs >= 2 "
            "controls); only those deltas count as real (PLAN §4).\n\n" + table(hdr, rows))


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_h2(recs, path) -> bool:
    data = [(r["label"], res(r, "h2")) for r in recs]
    data = [(l, h) for l, h in data if h and "not_applicable" not in h]
    if not data:
        return False
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for label, h in data:
        w = np.array(h["windows"], dtype=float)
        x = np.where(w == 0, 0.5, w)
        m = np.array([e["mean"] for e in h["entropy"]])
        lo = np.array([e["lo"] for e in h["entropy"]])
        hi = np.array([e["hi"] for e in h["entropy"]])
        ax.plot(x, m, marker="o", label=label)
        ax.fill_between(x, lo, hi, alpha=0.2)
    ax.set_xscale("log", base=2)
    ws = data[0][1]["windows"]
    ax.set_xticks([0.5 if k == 0 else k for k in ws])
    ax.set_xticklabels([str(k) for k in ws])
    ax.set_xlabel("attention window k (|i - j| <= k)")
    ax.set_ylabel("mean entropy of p(. | i) (nats)")
    ax.set_title("H2: predictive entropy vs. context window (clean input)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def fig_h6(recs, path) -> bool:
    data = []
    for r in recs:
        cal = get(res(r, "h6"), "calibration")
        if cal and "all_positions" in cal:
            data.append((r["label"], cal))
    if not data:
        return False
    plt = _plt()
    cols = ("all_positions",) + KINDS
    fig, axes = plt.subplots(len(data), len(cols), figsize=(2.6 * len(cols), 2.8 * len(data)), squeeze=False)
    for i, (label, cal) in enumerate(data):
        for j, c in enumerate(cols):
            ax = axes[i, j]
            b = cal[c] if c == "all_positions" else cal["by_kind"].get(c)
            ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
            if b and b["n"] > 0:
                e = np.array(b["edges"])
                mids = 0.5 * (e[1:] + e[:-1])
                acc = np.array([np.nan if a is None else a for a in b["accuracy"]], dtype=float)
                ax.bar(mids, np.nan_to_num(acc), width=e[1] - e[0], edgecolor="black", lw=0.4, alpha=0.7)
                ax.set_title(f"{label}: {c.replace('_positions', '')}\nECE {b['ece']:.3f}, n={b['n']}", fontsize=8)
            else:
                ax.set_title(f"{label}: {c}\nno positions", fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if i == len(data) - 1:
                ax.set_xlabel("confidence")
            if j == 0:
                ax.set_ylabel("accuracy")
    fig.suptitle("H6: reliability diagrams (15 bins)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def _traj(r):
    h = res(r, "h1")
    t = get(h, "trajectories")
    if t:
        return t
    from .hypotheses import h1_trajectories
    return h1_trajectories(r["dir"]) if Path(r["dir"]).exists() else None


def fig_h1(recs, path) -> bool:
    data = []
    for r in recs:
        if r["model_type"] not in (None, "pse"):
            continue
        t = _traj(r)
        if t and t["train"]["step"]:
            data.append((r["label"], t))
    if not data:
        return False
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for label, t in data:
        tr, ev = t["train"], t["eval"]
        axes[0].plot(tr["step"], tr["hbar"], label=label)
        axes[1].plot(tr["step"], tr["hbar_over_sigma_m2"], label=label)
        if ev["step"]:
            axes[2].plot(ev["step"], ev["hbar_over_nn2"], marker="o", label=label)
    for ax, title in zip(axes, ("hbar", "hbar / sigma_m^2", "hbar / median NN^2 of E_U (eval steps)")):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("step")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("H1: hbar trajectories", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------

def build_report(runs, controls=(), ablations=(), out_dir="report") -> Path:
    """runs / controls / ablations: lists of (dir, label). Returns the REPORT.md path."""
    out = Path(out_dir)
    (out / "fig").mkdir(parents=True, exist_ok=True)
    R = [load_run_record(d, l) for d, l in runs]
    C = [load_run_record(d, l) for d, l in controls]
    A = [load_run_record(d, l) for d, l in ablations]
    allr = R + [x for x in C + A if x["dir"] not in {r["dir"] for r in R}]
    figs = {"h2_entropy.png": fig_h2(R, out / "fig" / "h2_entropy.png"),
            "h6_reliability.png": fig_h6(R, out / "fig" / "h6_reliability.png"),
            "h1_hbar.png": fig_h1(allr, out / "fig" / "h1_hbar.png")}
    prov = []
    for r in allr:
        ev = ", ".join(f"{k} (step {fmt(v.get('checkpoint_step'))})" for k, v in sorted(r["evals"].items())) or "none"
        prov.append([r["label"], f"`{r['dir']}`", "yes" if r["exists"] else "missing", ev])
    parts = ["# Phase-Space Encoder: evaluation report",
             "Generated by `phase_encoder/eval/report.py` from the JSON files in each run's `eval/` directory "
             "and its `log.jsonl`. \"not run\" = no logged result; \"n/a\" = does not apply to the model type.",
             "## Sources\n\n" + table(["run", "dir", "dir exists", "evals (checkpoint step)"], prov),
             section_runs(allr), section_h1(allr), section_h2(R), section_h3(R), section_h4(R), section_h5(allr),
             section_h6(R), section_ablations(C, A),
             "## Figures\n\n" + "\n".join(f"- `fig/{k}`: {'written' if v else NOT_RUN + ' (no data)'}"
                                         for k, v in figs.items())]
    for k, v in figs.items():
        if v:
            parts.append(f"![{k}](fig/{k})")
    p = out / "REPORT.md"
    p.write_text("\n\n".join(parts) + "\n")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], metavar="DIR[:LABEL]")
    ap.add_argument("--control", action="append", default=[], metavar="DIR[:LABEL]")
    ap.add_argument("--ablation", action="append", default=[], metavar="DIR[:LABEL]")
    ap.add_argument("--out", default="report")
    a = ap.parse_args(argv)
    p = build_report([parse_spec(s) for s in a.run], [parse_spec(s) for s in a.control],
                     [parse_spec(s) for s in a.ablation], a.out)
    print(p)


if __name__ == "__main__":
    main()

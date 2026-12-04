"""Evaluation of hypotheses H1-H6 (spec §10, PLAN §2, §3, §5).

    uv run python -m phase_encoder.eval.hypotheses --run runs/NAME --which h1,h2,h3,h4,h5,h6
        [--compare runs/OTHER ...] [--ckpt NAME] [--n-spans N] [--chunk 8] ...

Each hypothesis writes ``runs/NAME/eval/<h>.json`` (see common.write_eval). PSE evaluation uses
cov_mode="exact". Baselines run the hypotheses that apply to them (H2, H3, H6 calibration: BERT and
SimCSE's BERT; H5: every type); the others are recorded as not applicable.

H1  ``log.jsonl`` trajectories of hbar, hbar/sigma_m^2 and hbar/(median squared NN distance of
    E_U) (eval lines); at the checkpoint: fraction of real modes with D <= 1.05 hbar^2/4 after the
    embedding, after every block A and B, and at the output (clean and corrupted held-out input);
    distribution of rho = rho_min + softplus(P) over the regular vocabulary (all modes, and the per
    token mean over modes).
H2  Clean held-out spans, attention restricted to |i - j| <= k, k in {0,1,2,4,8,16,32,128}: mean
    entropy of p(.|i) over real positions, probability of the true token and top-1 accuracy (real
    positions with a regular target); per-span means, bootstrap 95% CI over spans; also the paired
    per-span difference to k = 0.
H3  Recovery accuracy / NLL by corruption kind on fixed-seed corrupted held-out batches (built by
    ``train.eval_batches``, aggregated by ``train.evaluate``): (a) the model, (b) the same weights
    with ``zero_c=True`` (PSE), (c) every --compare run on the same batches. Mechanism check (PSE):
    in block A the only change of the form mean is the Kalman term a' - a = kappa * c * (beta - b),
    i.e. the correlation channel; block B changes a by mixing, squeezing and the drift. Per position
    we sum over blocks ||Delta a_A|| (correlation channel) and ||Delta a_B|| and report means by kind
    and the share corr / (corr + B), plus ||a_out - a_embed||.
H4  see sampling.py.  H5  see sts.py.
H6  Token ECE (15 equal-width bins) with reliability bins: over all real positions (both corrupted
    views), over loss positions, and by corruption kind. PSE: for >= 500 clean spans, 8 independently
    corrupted views; Spearman of tr(Sigma_K) (mean over the views; also of the clean span) with the
    spread of mu_K (mean squared distance to the view centroid), Spearman of each with span length,
    and the partial Spearman controlling for length. Optional: STS-B test pairs with score >= 4 as
    natural paraphrases (spread = ||mu1 - mu2||^2 / 4, the mean squared distance to the pair centroid).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..config import N_SPECIAL
from ..losses import target_ok
from ..train import KIND_NAMES, evaluate
from .common import (EVAL_COV_MODE, H2_WINDOWS, bootstrap_ci, clone_with, ece_bins,
                     entropy_from_logp, fixed_corrupted_batches, heldout_chunks, load_run,
                     partial_spearman, pse_trace, read_log, spearman, token_encoder,
                     token_log_probs, write_eval)

ALL = ("h1", "h2", "h3", "h4", "h5", "h6")


def _ci(x) -> dict:
    m, lo, hi = bootstrap_ci(x)
    return {"mean": m, "lo": lo, "hi": hi, "n": int(np.isfinite(np.asarray(x, float)).sum())}


def _not_applicable(run_dir, name, model, model_type, why):
    return write_eval(run_dir, name, model, model_type, {}, {"not_applicable": why})


# --------------------------------------------------------------------------------------------
# H1
# --------------------------------------------------------------------------------------------

def h1_trajectories(run_dir) -> dict:
    tr = {"step": [], "hbar": [], "sigma_m": [], "hbar_over_sigma_m2": []}
    ev = {"step": [], "hbar": [], "hbar_over_sigma_m2": [], "nn_median_sq_dist": [],
          "hbar_over_nn2": [], "frac_near_bound": [], "tok_nll": []}
    for r in read_log(run_dir):
        if r.get("setup") or r.get("abort"):
            continue
        dst = ev if r.get("eval") else tr
        if "hbar" not in r:
            continue
        for k in dst:
            dst[k].append(r.get(k))
    return {"train": tr, "eval": ev}


def _near_bound_stages(model, ids, pm, kind=None):
    """Counts (near, total) of real modes with D <= 1.05 hbar^2/4 at every stage, optionally split
    by corruption kind. Returns dict stage -> [near, total] and min D / (hbar^2/4) at the output."""
    tr = pse_trace(model, ids, pm, cov_mode=EVAL_COV_MODE)
    hb = model.hbar
    bound = hb * hb / 4
    stages = [("embed", tr["embed"])]
    for i, (sa, sb) in enumerate(zip(tr["after_A"], tr["after_B"])):
        stages += [(f"A{i}", sa), (f"B{i}", sb)]
    m = pm[..., None]
    out = {}
    for name, st in stages:
        close = (st.det <= 1.05 * bound) & m
        out[name] = [float(close.sum()), float(m.sum()) * st.a.shape[-1]]
    fin = tr["after_B"][-1]
    ratio = mx.min(mx.where(m, fin.det / bound, mx.inf))
    return out, float(ratio)


def run_h1(run_dir, model, cfg, mt, args) -> Path:
    t0 = time.time()
    traj = h1_trajectories(run_dir)
    if mt != "pse":
        return write_eval(run_dir, "h1", model, mt, {}, {"not_applicable": "PSE only", "trajectories": traj}, t0)
    batches = fixed_corrupted_batches(cfg, args.n_spans, args.chunk)
    acc = {"clean": {}, "corrupted": {}}
    min_ratio = {"clean": np.inf, "corrupted": np.inf}
    for b in batches:
        for name, key in (("clean", "ids"), ("corrupted", "v1_ids")):
            cnt, r = _near_bound_stages(model, b[key], b["pad_mask"])
            min_ratio[name] = min(min_ratio[name], r)
            for st, (a, n) in cnt.items():
                acc[name].setdefault(st, [0.0, 0.0])
                acc[name][st][0] += a
                acc[name][st][1] += n
    frac = {k: {st: a / max(n, 1.0) for st, (a, n) in v.items()} for k, v in acc.items()}
    nb = cfg.model.n_blocks
    by_block = {k: {"after_A": [frac[k][f"A{i}"] for i in range(nb)],
                    "after_B": [frac[k][f"B{i}"] for i in range(nb)],
                    "embed": frac[k]["embed"], "output": frac[k][f"B{nb - 1}"]} for k in frac}
    # rho over the regular vocabulary
    emb = model.encoder.embedding
    rho = np.array(emb.rho_min + nn.softplus(emb.P[N_SPECIAL:]), dtype=np.float64)
    q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    tokmean = rho.mean(1)
    hist, edges = np.histogram(rho.ravel(), bins=40)
    hist_t, edges_t = np.histogram(tokmean, bins=40)
    from ..train import nn_median_sq_dist, pse_scalars
    sc = pse_scalars(model)
    nn2 = nn_median_sq_dist(model.E_U)
    res = {"trajectories": traj,
           "final": {**sc, "nn_median_sq_dist": nn2, "hbar_over_nn2": sc["hbar"] / nn2},
           "frac_near_bound": by_block, "min_det_ratio_output": min_ratio,
           "rho": {"all_modes": {"mean": float(rho.mean()), "std": float(rho.std()),
                                 "quantiles": dict(zip(map(str, q), np.quantile(rho, q).tolist())),
                                 "hist": hist.tolist(), "edges": edges.tolist()},
                   "token_mean": {"mean": float(tokmean.mean()), "std": float(tokmean.std()),
                                  "quantiles": dict(zip(map(str, q), np.quantile(tokmean, q).tolist())),
                                  "hist": hist_t.tolist(), "edges": edges_t.tolist()},
                   "rho_min": emb.rho_min}}
    settings = {"n_spans": sum(int(b["ids"].shape[0]) for b in batches), "cov_mode": EVAL_COV_MODE,
                "near_bound": "D <= 1.05 hbar^2/4", "corruption_seed": cfg.eval_seed}
    return write_eval(run_dir, "h1", model, mt, settings, res, t0)


# --------------------------------------------------------------------------------------------
# H2
# --------------------------------------------------------------------------------------------

def window_stats(model, mt, ids, pm, windows=H2_WINDOWS):
    """Per-span means for every window: dict of arrays (B, len(windows)) for entropy (all real
    positions), p_true and acc (real positions with a regular target)."""
    ids, pm = mx.array(ids), mx.array(pm)
    ok = pm & target_ok(ids)
    pmf, okf = pm.astype(mx.float32), ok.astype(mx.float32)
    out = {"entropy": [], "p_true": [], "acc": []}
    for k in windows:
        logp = token_log_probs(model, mt, ids, pm, attn_window=k)
        H = entropy_from_logp(logp)
        lt = mx.take_along_axis(logp, ids[..., None], axis=-1)[..., 0]
        hit = (mx.argmax(logp, axis=-1) == ids).astype(mx.float32)
        e = (H * pmf).sum(1) / mx.maximum(pmf.sum(1), 1)
        p = (mx.exp(lt) * okf).sum(1) / mx.maximum(okf.sum(1), 1)
        a = (hit * okf).sum(1) / mx.maximum(okf.sum(1), 1)
        mx.eval(e, p, a)
        out["entropy"].append(np.array(e))
        out["p_true"].append(np.array(p))
        out["acc"].append(np.array(a))
    return {k: np.stack(v, axis=1) for k, v in out.items()}


def run_h2(run_dir, model, cfg, mt, args) -> Path:
    t0 = time.time()
    if token_encoder(model, mt) is None:
        return _not_applicable(run_dir, "h2", model, mt, "no per-position token posterior")
    windows = tuple(args.windows)
    acc = {"entropy": [], "p_true": [], "acc": []}
    lengths = []
    for _, ids, pm in heldout_chunks(cfg, args.n_spans, args.chunk):
        r = window_stats(model, mt, ids, pm, windows)
        for k in acc:
            acc[k].append(r[k])
        lengths.append(pm.sum(1))
    arr = {k: np.concatenate(v) for k, v in acc.items()}
    res = {"windows": list(windows)}
    for k, a in arr.items():
        res[k] = [_ci(a[:, j]) for j in range(len(windows))]
        res[f"{k}_minus_k0"] = [_ci(a[:, j] - a[:, 0]) for j in range(len(windows))]
    # does entropy grow with k? Spearman of window rank vs per-window mean, and share of spans with
    # H(k=max) > H(k=0)
    means = [r["mean"] for r in res["entropy"]]
    res["entropy_trend_spearman"] = spearman(np.arange(len(windows)), means)
    res["frac_spans_entropy_max_gt_k0"] = float((arr["entropy"][:, -1] > arr["entropy"][:, 0]).mean())
    res["per_span"] = {k: v.tolist() for k, v in arr.items()} if args.save_per_span else None
    settings = {"n_spans": int(arr["entropy"].shape[0]), "windows": list(windows),
                "input": "clean held-out spans (no corruption, no mask)", "cov_mode": EVAL_COV_MODE,
                "mean_span_length": float(np.concatenate(lengths).mean()),
                "bootstrap": "percentile, 2000 resamples over spans"}
    return write_eval(run_dir, "h2", model, mt, settings, res, t0)


# --------------------------------------------------------------------------------------------
# H3
# --------------------------------------------------------------------------------------------

def _by_kind(model, cfg, batches, chunk) -> dict:
    import dataclasses
    c2 = dataclasses.replace(cfg, eval_chunk=chunk, eval_cov_mode=EVAL_COV_MODE)
    try:
        r = evaluate(c2, model, batches)
    finally:
        model.eval()           # train.evaluate switches the model back to training mode
    keys = ["tok_nll", "tok_acc"] + [f"{p}_{k}" for k in KIND_NAMES.values() for p in ("acc", "nll", "n")]
    return {k: r.get(k) for k in keys}


def corr_channel_shift(model, ids, pm, kind) -> dict:
    """Per kind: sums over positions of sum_blocks ||Delta a_A|| (correlation channel),
    sum_blocks ||Delta a_B||, ||a_out - a_embed||, and counts."""
    tr = pse_trace(model, ids, pm, cov_mode=EVAL_COV_MODE)
    prev = tr["embed"].a
    dA = dB = 0.0
    for sa, sb in zip(tr["after_A"], tr["after_B"]):
        dA = dA + mx.linalg.norm(sa.a - prev, axis=-1)
        dB = dB + mx.linalg.norm(sb.a - sa.a, axis=-1)
        prev = sb.a
    net = mx.linalg.norm(prev - tr["embed"].a, axis=-1)
    mx.eval(dA, dB, net)
    dA, dB, net = np.array(dA), np.array(dB), np.array(net)
    pm, kind = np.array(pm), np.array(kind)
    out = {}
    for k, name in KIND_NAMES.items():
        sel = pm & (kind == k)
        out[name] = np.array([dA[sel].sum(), dB[sel].sum(), net[sel].sum(), sel.sum()], dtype=np.float64)
    return out


def run_h3(run_dir, model, cfg, mt, args) -> Path:
    t0 = time.time()
    batches = fixed_corrupted_batches(cfg, args.n_spans, args.chunk)
    variants = {}
    if token_encoder(model, mt) is not None:
        variants["as_is"] = {"run": str(run_dir), "model_type": mt, **_by_kind(model, cfg, batches, args.chunk)}
    else:
        variants["as_is"] = {"run": str(run_dir), "model_type": mt, "not_applicable": "no token posterior"}
    mech = None
    if mt == "pse":
        zc, zcfg = clone_with(model, cfg, zero_c=True)
        variants["zero_c_inference"] = {"run": str(run_dir), "model_type": mt,
                                        **_by_kind(zc, zcfg, batches, args.chunk)}
        del zc
        sums = {name: np.zeros(4) for name in KIND_NAMES.values()}
        for b in batches:
            for c in range(0, b["ids"].shape[0], args.chunk):
                sl = slice(c, c + args.chunk)
                r = corr_channel_shift(model, b["v1_ids"][sl], b["pad_mask"][sl], b["v1_kind"][sl])
                for k in sums:
                    sums[k] += r[k]
        mech = {}
        for k, (a, bb, net, n) in sums.items():
            mech[k] = None if n == 0 else {
                "corr_channel_shift": a / n, "block_B_shift": bb / n, "net_shift": net / n,
                "corr_share": a / max(a + bb, 1e-30), "n": int(n)}
    for cdir in args.compare or []:
        m2, c2cfg, mt2 = load_run(cdir)
        name = f"compare:{Path(cdir).name}"
        if token_encoder(m2, mt2) is None:
            variants[name] = {"run": str(cdir), "model_type": mt2, "not_applicable": "no token posterior"}
        else:
            variants[name] = {"run": str(cdir), "model_type": mt2,
                              "checkpoint_step": m2.ckpt_info["checkpoint_step"],
                              **_by_kind(m2, c2cfg, batches, args.chunk)}
        del m2
    settings = {"n_spans": sum(int(b["ids"].shape[0]) for b in batches), "views": "v1 and v2",
                "corruption_seed": cfg.eval_seed, "batches": "train.eval_batches(batch_size=chunk)",
                "cov_mode": EVAL_COV_MODE, "noise": cfg.noise.__dict__,
                "mechanism": "view v1; corr = sum_blocks ||a_after_A - a_before_A||_2 (Kalman c-term), "
                             "B = sum_blocks ||a_after_B - a_after_A||_2"}
    return write_eval(run_dir, "h3", model, mt, settings, {"variants": variants, "mechanism": mech}, t0)


# --------------------------------------------------------------------------------------------
# H6
# --------------------------------------------------------------------------------------------

def _conf_correct(model, mt, ids, pm, tgt):
    logp = token_log_probs(model, mt, ids, pm)
    mxlp = mx.max(logp, axis=-1)
    hit = mx.argmax(logp, axis=-1) == tgt
    mx.eval(mxlp, hit)
    return np.exp(np.array(mxlp, dtype=np.float64)), np.array(hit)


def calibration(model, mt, batches, chunk) -> dict:
    conf, corr, kinds, lms = [], [], [], []
    for b in batches:
        for c in range(0, b["ids"].shape[0], chunk):
            sl = slice(c, c + chunk)
            tgt, pm = b["ids"][sl], b["pad_mask"][sl]
            ok = np.array(pm & target_ok(tgt))
            for v in ("v1", "v2"):
                cf, h = _conf_correct(model, mt, b[f"{v}_ids"][sl], pm, tgt)
                conf.append(cf[ok])
                corr.append(h[ok])
                kinds.append(np.array(b[f"{v}_kind"][sl])[ok])
                lms.append(np.array(b[f"{v}_loss_mask"][sl])[ok])
    conf, corr = np.concatenate(conf), np.concatenate(corr)
    kinds, lms = np.concatenate(kinds), np.concatenate(lms)
    out = {"all_positions": ece_bins(conf, corr), "loss_positions": ece_bins(conf[lms], corr[lms])}
    out["by_kind"] = {name: ece_bins(conf[kinds == k], corr[kinds == k]) for k, name in KIND_NAMES.items()}
    return out


def view_spread(model, cfg, n_spans, chunk, n_views=8):
    """Per span: length, tr(Sigma_K) of the clean span, mean tr(Sigma_K) over the views, and the
    spread of mu_K over n_views independently corrupted views."""
    from ..noise import load_corruptor
    cor = load_corruptor(cfg.data_dir, cfg.model.vocab_size, cfg.noise)
    L, trc, trv, spr = [], [], [], []
    for ci, (_, ids, pm) in enumerate(heldout_chunks(cfg, n_spans, chunk)):
        rng = np.random.default_rng([cfg.eval_seed, 2, ci])
        pmm = mx.array(pm)
        _, S = model.sentence(mx.array(ids), pmm, cov_mode=EVAL_COV_MODE)
        mus, trs = [], []
        for _ in range(n_views):
            c = cor.corrupt(ids, pm, rng)
            mu, Sv = model.sentence(mx.array(c.ids.astype(np.int32)), pmm, cov_mode=EVAL_COV_MODE)
            mx.eval(mu, Sv)
            mus.append(np.array(mu, dtype=np.float64))
            trs.append(np.array(Sv.sum(-1), dtype=np.float64))
        mus = np.stack(mus)                                   # (V, B, n)
        cen = mus.mean(0, keepdims=True)
        spr.append(((mus - cen) ** 2).sum(-1).mean(0))
        trv.append(np.stack(trs).mean(0))
        trc.append(np.array(S.sum(-1), dtype=np.float64))
        L.append(pm.sum(1).astype(np.float64))
    return {k: np.concatenate(v) for k, v in
            {"length": L, "tr_clean": trc, "tr_views": trv, "spread": spr}.items()}


def _corr_block(tr, spread, length, n_boot=1000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(tr)
    bs, bsp = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        bs.append(spearman(tr[i], spread[i]))
        bsp.append(partial_spearman(tr[i], spread[i], length[i]))
    q = lambda a: [float(np.nanquantile(a, 0.025)), float(np.nanquantile(a, 0.975))]
    return {"spearman_tr_spread": spearman(tr, spread), "ci_tr_spread": q(bs),
            "spearman_tr_length": spearman(tr, length), "spearman_spread_length": spearman(spread, length),
            "partial_spearman_tr_spread_given_length": partial_spearman(tr, spread, length),
            "ci_partial": q(bsp), "n": int(n)}


def sts_paraphrase_spread(model, chunk, min_score=4.0):
    from .sts import encode_texts, load_stsb
    try:
        rows = load_stsb("test")
    except Exception as e:                                   # dataset not available offline
        return {"error": repr(e)}
    s1 = [r[0] for r in rows if r[2] >= min_score]
    s2 = [r[1] for r in rows if r[2] >= min_score]
    if not s1:
        return {"error": "no pairs"}
    e1 = encode_texts(model, "pse", s1, chunk)
    e2 = encode_texts(model, "pse", s2, chunk)
    tr = 0.5 * (e1["S_K"].sum(1) + e2["S_K"].sum(1))
    spread = ((e1["mu_K"] - e2["mu_K"]) ** 2).sum(1) / 4.0
    length = 0.5 * (e1["length"] + e2["length"])
    return {**_corr_block(tr, spread, length), "min_score": min_score}


def run_h6(run_dir, model, cfg, mt, args) -> Path:
    t0 = time.time()
    res = {}
    if token_encoder(model, mt) is not None:
        batches = fixed_corrupted_batches(cfg, args.n_spans, args.chunk)
        res["calibration"] = calibration(model, mt, batches, args.chunk)
        n_cal = sum(int(b["ids"].shape[0]) for b in batches)
    else:
        res["calibration"] = {"not_applicable": "no token posterior"}
        n_cal = 0
    if mt == "pse":
        d = view_spread(model, cfg, args.n_spread, args.chunk, args.n_views)
        res["spread"] = {"views_mean_tr": _corr_block(d["tr_views"], d["spread"], d["length"]),
                         "clean_tr": _corr_block(d["tr_clean"], d["spread"], d["length"]),
                         "mean_tr_views": float(d["tr_views"].mean()), "mean_spread": float(d["spread"].mean())}
        if args.sts_paraphrases:
            res["sts_paraphrases"] = sts_paraphrase_spread(model, args.chunk)
    settings = {"n_spans_calibration": n_cal, "n_bins": 15, "corruption_seed": cfg.eval_seed,
                "n_spans_spread": args.n_spread if mt == "pse" else 0, "n_views": args.n_views,
                "cov_mode": EVAL_COV_MODE,
                "confidence": "max_v p(v|i); correct = argmax == clean token; real positions with a "
                              "regular target, both corrupted views",
                "spread": "mean over views of ||mu_K(view) - centroid||^2; tr = sum of diag Sigma_K"}
    return write_eval(run_dir, "h6", model, mt, settings, res, t0)


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--which", default="h1,h2,h3,h6")
    ap.add_argument("--compare", action="append", default=[], help="H3: other runs on the same batches")
    ap.add_argument("--ckpt", default=None, help="checkpoint name under ckpt/ (default final, else latest)")
    ap.add_argument("--chunk", type=int, default=8, help="spans per forward (memory)")
    ap.add_argument("--n-spans", type=int, default=256, help="H1/H2/H3/H6-calibration spans")
    ap.add_argument("--windows", type=int, nargs="+", default=list(H2_WINDOWS))
    ap.add_argument("--save-per-span", action="store_true")
    ap.add_argument("--n-spread", type=int, default=512, help="H6 spans for the view spread")
    ap.add_argument("--n-views", type=int, default=8)
    ap.add_argument("--no-sts-paraphrases", dest="sts_paraphrases", action="store_false")
    # H4 (sampling.py)
    ap.add_argument("--h4-spans", type=int, default=500)
    ap.add_argument("--h4-samples", type=int, default=4)
    ap.add_argument("--mh-steps", type=int, default=200)
    ap.add_argument("--mask-frac", type=float, default=0.5)
    ap.add_argument("--energy-positions", choices=("masked", "all"), default="masked")
    ap.add_argument("--energy-cov-mode", default="exact")
    ap.add_argument("--ref-model", default="distilroberta-base")
    ap.add_argument("--ref-device", default="cpu")
    ap.add_argument("--ref-batch", type=int, default=16)
    # H5 (sts.py)
    ap.add_argument("--sts-splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--sts-max-pairs", type=int, default=None)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    which = [w.strip().lower() for w in args.which.split(",") if w.strip()]
    bad = set(which) - set(ALL)
    if bad:
        raise SystemExit(f"unknown hypotheses {sorted(bad)}; choose from {ALL}")
    model, cfg, mt = load_run(args.run, args.ckpt)
    print(f"[eval] {args.run}: {mt}, checkpoint {model.ckpt_info['checkpoint']}")
    for w in which:
        t0 = time.time()
        if w == "h1":
            p = run_h1(args.run, model, cfg, mt, args)
        elif w == "h2":
            p = run_h2(args.run, model, cfg, mt, args)
        elif w == "h3":
            p = run_h3(args.run, model, cfg, mt, args)
        elif w == "h4":
            from .sampling import run_h4
            p = run_h4(args.run, model, cfg, mt, args)
        elif w == "h5":
            from .sts import run_h5
            p = run_h5(args.run, model, cfg, mt, args)
        else:
            p = run_h6(args.run, model, cfg, mt, args)
        mx.clear_cache()
        print(f"[eval] {w} -> {p} ({time.time() - t0:.0f}s, peak {mx.get_peak_memory() / 1e9:.2f} GB)",
              flush=True)


if __name__ == "__main__":
    main()

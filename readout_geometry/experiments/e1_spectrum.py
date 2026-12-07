"""Stage ``e1``: per-position Fisher spectra on the ``uniform`` set (spec E1; H2 and its H9 check).

For every variant (trained, init), condition (masked, visible) and position, from the cached h
(fp16 on disk, used as float32), p = softmax(head(h)) is truncated to the top K and

* H(p) (nats, full distribution), dropped mass, log p(original token), top-1 id;
* for F_h = (A J)^T (A J) and F_g = A^T A: tr F, visible rank r at 0.9 / 0.95 / 0.99, participation
  ratio PR, spectral-entropy rank;
* PR (and tr F) of two controls with the same p and, for F_h, the same J:
  ``perm`` (``fisher.permute_codebook``, specials excluded) and ``perm_freq``
  (:func:`common.permute_codebook_freq`: each of the K ids replaced by a random id from the same
  log-frequency decile of the corpus counts, zero-count ids forming their own bin).

``cfg.fisher_mode == "exact"`` (Ettin runs): p is not truncated; F_g is the full-vocabulary Fisher
(:class:`readout_geometry.fisher.ExactFisher`), F_h = J^T F_g J, and the two controls permute the
probabilities of the whole vocabulary (specials fixed): uniformly over all non-special ids
(``perm``) or within log-frequency deciles (``perm_freq``), i.e. the K = V case of the top-K controls.
``dropped`` is 0. The K sweep then also contains the exact Fisher (key ``exact``) and per-position
r95, so that top-K results can be compared with the exact ones on the same subsample.

Controls' PR is computed from the Gram matrix (tr(F^2) = ||M M^T||_F^2), which needs no
eigendecomposition; the original's PR comes from its eigenvalues (both agree to ~1e-6).

Outputs (``<out>/e1/``): ``<variant>_<cond>.parquet`` (one row per position),
``sens_<variant>_<cond>.parquet`` (K sweep on a fixed subsample), ``summary.json``.
"""
from __future__ import annotations

import shutil
import time

import numpy as np
import torch

from .. import data as D
from .. import fisher as fz
from .. import stats as S
from ..cache import PositionStore
from . import common as C
from .extract import load_positions

SPACES = ("h", "g")


def _spectral(lam: torch.Tensor, thresholds) -> dict:
    out = {"tr": fz.trace(lam), "pr": fz.participation_ratio(lam), "er": fz.entropy_rank(lam)}
    for t in thresholds:
        out[f"r{int(round(t * 100))}"] = fz.visible_rank(lam, t)
    return out


@torch.no_grad()
def compute_chunk(rm, h: torch.Tensor, orig_id: np.ndarray, K: int, bins: np.ndarray, special,
                  gen: torch.Generator, thresholds) -> dict:
    """All E1 per-position quantities for one chunk of cached states ``h`` (N, d)."""
    h = h.to(rm.device, torch.float32)
    logp = torch.log_softmax(rm.logits(h), -1)
    tk = fz.topk_from_logprobs(logp, K)
    oid = torch.as_tensor(orig_id, dtype=torch.long, device=logp.device)
    out = {"entropy": tk.entropy, "dropped": tk.dropped,
           "logp_orig": logp.gather(-1, oid[:, None]).squeeze(-1), "top1": tk.idx[:, 0]}
    idx_perm = fz.permute_codebook(tk.idx, rm.vocab_size, generator=gen, exclude_special=special)
    idx_pf = C.permute_codebook_freq(tk.idx, bins, generator=gen, exclude_special=special)
    for s in SPACES:
        M = fz.fisher_factors_from_topk(rm, h, tk.p_top, tk.idx, space=s)
        lam = fz.spectrum(M, eigvals_only=True).lam
        for k, v in _spectral(lam, thresholds).items():
            out[f"{k}_{s}"] = v
        for name, ii in (("perm", idx_perm), ("pf", idx_pf)):
            Mc = fz.fisher_factors_from_topk(rm, h, tk.p_top, ii, space=s)
            tr, pr = C.pr_from_factor(Mc)
            out[f"tr_{name}_{s}"], out[f"pr_{name}_{s}"] = tr, pr
            del Mc
        del M
    return {k: v.detach().cpu().numpy() for k, v in out.items()}


@torch.no_grad()
def compute_chunk_exact(rm, ef, h: torch.Tensor, orig_id: np.ndarray, groups_perm, groups_pf,
                        gen: torch.Generator, thresholds) -> dict:
    """As :func:`compute_chunk`, with the exact (full-vocabulary) Fisher and K = V controls."""
    h = h.to(rm.device, torch.float32)
    logp = torch.log_softmax(rm.logits(h), -1)
    p = logp.exp()
    oid = torch.as_tensor(orig_id, dtype=torch.long, device=logp.device)
    out = {"entropy": fz.entropy_from_logprobs(logp), "dropped": torch.zeros(len(h), device=logp.device),
           "logp_orig": logp.gather(-1, oid[:, None]).squeeze(-1), "top1": logp.argmax(-1)}
    del logp
    p_perm = fz.permute_within_groups(p, groups_perm, gen)
    p_pf = fz.permute_within_groups(p, groups_pf, gen)
    Fgs = ef.fg([p, p_perm, p_pf])
    del p, p_perm, p_pf
    u = rm.head.head_u(h)
    for name, Fg in zip(("orig", "perm", "pf"), Fgs):
        for s in SPACES:
            F = Fg if s == "g" else fz.pullback_matrix(Fg, u, rm.head)
            if name == "orig":
                lam = fz.eigvals_from_matrix(F)
                for k, v in _spectral(lam, thresholds).items():
                    out[f"{k}_{s}"] = v
            else:
                tr, pr = fz.pr_from_matrix(F)
                out[f"tr_{name}_{s}"], out[f"pr_{name}_{s}"] = tr, pr
    return {k: v.detach().cpu().numpy() for k, v in out.items()}


def perm_groups(bins: np.ndarray, special, V: int) -> tuple[np.ndarray, np.ndarray]:
    """Group labels for the K = V permuted codebooks: (uniform: 0 for every non-special id, -1 for
    specials; frequency-matched: the log-frequency bin, -1 for specials)."""
    g_perm = np.zeros(V, dtype=np.int64)
    g_pf = np.asarray(bins[:V], dtype=np.int64).copy()
    sp = np.asarray(list(special), dtype=np.int64)
    g_perm[sp] = -1
    g_pf[sp] = -1
    return g_perm, g_pf


def _per_position(cfg, rm, variant, cond, pos, counts, bins, special):
    import pandas as pd
    final = cfg.out / "e1" / f"{variant}_{cond}.parquet"
    if final.exists():
        C.log(f"e1 {variant}/{cond}: done, skipping")
        return
    st = PositionStore.open(C.store_path(cfg, variant, "uniform", cond))
    n = st.n
    pdir = cfg.out / "e1" / "parts" / f"{variant}_{cond}"
    pdir.mkdir(parents=True, exist_ok=True)
    parts = list(range(0, n, cfg.e1_part_rows))
    done_rows = sum(min(cfg.e1_part_rows, n - a) for a in parts if (pdir / f"{a:07d}.parquet").exists())
    prog = C.Progress(n, f"e1 {variant}/{cond}", done=done_rows)
    checked = False
    exact = cfg.fisher_mode == "exact"
    if exact:
        ef = fz.ExactFisher(rm.W, k_head=cfg.exact_k_head)
        g_perm, g_pf = perm_groups(bins, special, rm.vocab_size)
    chunk = cfg.exact_batch if exact else cfg.fisher_chunk
    for a in parts:
        f = pdir / f"{a:07d}.parquet"
        if f.exists():
            continue
        b = min(n, a + cfg.e1_part_rows)
        recs = []
        for c0 in range(a, b, chunk):
            c1 = min(b, c0 + chunk)
            h = torch.from_numpy(st.get("h", slice(c0, c1)))
            gen = C.torch_gen(cfg.seed, "e1", variant, cond, c0)
            if exact:
                r = compute_chunk_exact(rm, ef, h, pos.orig_id[c0:c1], g_perm, g_pf, gen, cfg.thresholds)
            else:
                r = compute_chunk(rm, h, pos.orig_id[c0:c1], cfg.K, bins, special, gen, cfg.thresholds)
            if not checked and not exact:  # PR from eigenvalues vs Gram route on the original factor
                M = fz.fisher_factors_from_topk(rm, h.to(rm.device), *_topk(rm, h, cfg.K), space="h")
                pr_g = C.pr_from_factor(M)[1].cpu().numpy()
                ok = r["pr_h"] > 0
                rel = np.abs(pr_g[ok] - r["pr_h"][ok]) / r["pr_h"][ok]
                C.log(f"e1 check: PR eig vs Gram max rel diff {rel.max() if ok.any() else float('nan'):.2e}")
                checked = True
            r["row"] = np.arange(c0, c1)
            recs.append(r)
            prog.update(c1 - c0)
        cat = {k: np.concatenate([x[k] for x in recs]) for k in recs[0]}
        C.write_parquet(f, pd.DataFrame(cat))
    df = pd.concat([pd.read_parquet(pdir / f"{a:07d}.parquet") for a in parts], ignore_index=True)
    assert np.array_equal(df["row"].to_numpy(), np.arange(n))
    lf = D.log_frequency(counts)
    df.insert(1, "sent_id", pos.sent_id)
    df.insert(2, "pos", pos.pos)
    df.insert(3, "orig_id", pos.orig_id)
    df.insert(4, "word_initial", pos.word_initial)
    df.insert(5, "log_freq", lf[pos.orig_id])
    C.write_parquet(final, df)
    shutil.rmtree(pdir)


def _topk(rm, h, K):
    tk = fz.topk_probs(rm.logits(h.to(rm.device)), K)
    return tk.p_top, tk.idx


def _sensitivity(cfg, rm, variant, cond, bins, special, n_total):
    import pandas as pd
    f = cfg.out / "e1" / f"sens_{variant}_{cond}.parquet"
    if f.exists():
        return
    st = PositionStore.open(C.store_path(cfg, variant, "uniform", cond))
    rows = np.sort(C.np_rng(cfg.seed, "e1_sens").choice(n_total, min(cfg.e1_sens_n, n_total), replace=False))
    H = torch.from_numpy(st.get("h", rows))
    out = []
    prog = C.Progress(len(rows) * (len(cfg.e1_Ks) + bool(cfg.e1_sens_exact)), f"e1 K-sweep {variant}/{cond}")
    if cfg.e1_sens_exact:
        ef = fz.ExactFisher(rm.W, k_head=cfg.exact_k_head)
        g_perm, g_pf = perm_groups(bins, special, rm.vocab_size)
        for c0 in range(0, len(rows), cfg.exact_batch):
            h = H[c0:c0 + cfg.exact_batch].to(rm.device)
            gen = C.torch_gen(cfg.seed, "e1_sens", variant, cond, "exact", c0)
            with torch.no_grad():
                p = torch.softmax(rm.logits(h), -1)
                Fgs = ef.fg([p, fz.permute_within_groups(p, g_perm, gen), fz.permute_within_groups(p, g_pf, gen)])
                del p
                u = rm.head.head_u(h)
                rec = {"row": rows[c0:c0 + len(h)], "K": np.full(len(h), rm.vocab_size),
                       "dropped": np.zeros(len(h))}
                for name, Fg in zip(("orig", "perm", "pf"), Fgs):
                    F = fz.pullback_matrix(Fg, u, rm.head)
                    tr, pr = fz.pr_from_matrix(F)
                    sfx = "" if name == "orig" else f"_{name}"
                    rec[f"tr{sfx}_h"], rec[f"pr{sfx}_h"] = tr.cpu().numpy(), pr.cpu().numpy()
                    if name == "orig":
                        rec["r95_h"] = fz.visible_rank(fz.eigvals_from_matrix(F), 0.95).numpy()
                del Fgs
            out.append(rec)
            prog.update(len(h))
    for K in cfg.e1_Ks:
        ch = max(8, cfg.fisher_chunk * 256 // K)
        for c0 in range(0, len(rows), ch):
            h = H[c0:c0 + ch].to(rm.device)
            with torch.no_grad():
                tk = fz.topk_probs(rm.logits(h), K)
                gen = C.torch_gen(cfg.seed, "e1_sens", variant, cond, K, c0)
                rec = {"row": rows[c0:c0 + ch], "K": np.full(len(h), K), "dropped": tk.dropped.cpu().numpy()}
                ids = {"orig": tk.idx,
                       "perm": fz.permute_codebook(tk.idx, rm.vocab_size, generator=gen, exclude_special=special),
                       "pf": C.permute_codebook_freq(tk.idx, bins, generator=gen, exclude_special=special)}
                for name, ii in ids.items():
                    M = fz.fisher_factors_from_topk(rm, h, tk.p_top, ii, space="h")
                    tr, pr = C.pr_from_factor(M)
                    sfx = "" if name == "orig" else f"_{name}"
                    rec[f"tr{sfx}_h"], rec[f"pr{sfx}_h"] = tr.cpu().numpy(), pr.cpu().numpy()
                    if name == "orig" and cfg.e1_sens_exact:
                        rec["r95_h"] = fz.visible_rank(fz.spectrum(M, eigvals_only=True).lam, 0.95).numpy()
                    del M
            out.append(rec)
            prog.update(len(h))
    cat = {k: np.concatenate([x[k] for x in out]) for k in out[0]}
    C.write_parquet(f, pd.DataFrame(cat))


# --------------------------------------------------------------------------------------------
# summaries


def _log_ratio(df, s, ctrl):
    pr, prc = df[f"pr_{s}"].to_numpy(), df[f"pr_{ctrl}_{s}"].to_numpy()
    ok = (pr > 0) & (prc > 0) & np.isfinite(pr) & np.isfinite(prc)
    lr = np.full(len(pr), np.nan)
    lr[ok] = np.log(pr[ok] / prc[ok])
    return lr, ok


def _binned(df, s, ok, n_bins=10):
    eh = np.exp(df["entropy"].to_numpy())[ok]
    cols = {k: df[c].to_numpy()[ok] for k, c in (("pr", f"pr_{s}"), ("pr_perm", f"pr_perm_{s}"),
                                                ("pr_pf", f"pr_pf_{s}"))}
    if len(eh) < n_bins:
        return []
    edges = np.quantile(eh, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, eh, side="right") - 1, 0, n_bins - 1)
    rows = []
    for i in range(n_bins):
        m = b == i
        rows.append({"bin": i, "expH_lo": float(edges[i]), "expH_hi": float(edges[i + 1]), "n": int(m.sum()),
                     "expH_median": float(np.median(eh[m])) if m.any() else float("nan"),
                     **{f"{k}_median": float(np.median(v[m])) if m.any() else float("nan") for k, v in cols.items()}})
    return rows


def _sens_key(K: int, V: int | None) -> str:
    return "exact" if V is not None and int(K) >= V else str(int(K))


def summarise(cfg) -> dict:
    import pandas as pd
    res = {"K": cfg.K, "fisher_mode": cfg.fisher_mode, "thresholds": list(cfg.thresholds),
           "n_boot": cfg.n_boot, "per": {}, "sens": {}}
    V = None
    for v in cfg.variants:
        for c in cfg.conditions:
            df = pd.read_parquet(cfg.out / "e1" / f"{v}_{c}.parquet")
            g = df["sent_id"].to_numpy()
            blk = {"n_positions": int(len(df)), "n_sentences": int(len(np.unique(g))),
                   "dropped": {**C.quartiles(df["dropped"]), "mean": float(df["dropped"].mean()),
                               "max": float(df["dropped"].max())},
                   "entropy": C.quartiles(df["entropy"]),
                   "top1_is_orig": float((df["top1"] == df["orig_id"]).mean()),
                   "nll_mean": float(-df["logp_orig"].mean()),
                   "nll_median": float(-df["logp_orig"].median()),
                   "spaces": {}}
            for s in SPACES:
                valid = (df[f"tr_{s}"] > 0).to_numpy()
                sb = {"n_invalid_fisher": int((~valid).sum()),
                      "tr": C.quartiles(df[f"tr_{s}"][valid]),
                      "pr": C.quartiles(df[f"pr_{s}"][valid]), "er": C.quartiles(df[f"er_{s}"][valid]),
                      "r": {str(t): C.quartiles(df[f"r{int(round(t * 100))}_{s}"][valid]) for t in cfg.thresholds}}
                eh = np.exp(df["entropy"].to_numpy())
                ratio = np.where(valid, df[f"pr_{s}"].to_numpy() / eh, np.nan)
                sb["pr_over_expH"] = C.quartiles(ratio)
                sb["frac_pr_le_expH"] = float(np.mean(ratio[valid] <= 1.0)) if valid.any() else float("nan")
                for ctrl in ("perm", "pf"):
                    lr, ok = _log_ratio(df, s, ctrl)
                    ci = C.median_ci(lr, cfg.n_boot, seed=C.subseed(cfg.seed, "e1ci", v, c, s, ctrl), groups=g)
                    ci["p0"] = S.bootstrap_pvalue_from_replicates(ci["_boot"], 0.0)
                    ci["n_excluded_invalid"] = int((~ok).sum())
                    ci["pr_ctrl_median"] = float(np.median(df[f"pr_{ctrl}_{s}"].to_numpy()[ok])) if ok.any() else float("nan")
                    ci["pr_median"] = float(np.median(df[f"pr_{s}"].to_numpy()[ok])) if ok.any() else float("nan")
                    sb[f"log_pr_ratio_{ctrl}"] = C.strip_boot(ci)
                pr = np.where(valid, df[f"pr_{s}"].to_numpy(), np.nan)
                sb["spearman_pr"] = {"expH": C.spearman(pr, eh), "log_freq": C.spearman(pr, df["log_freq"]),
                                     "word_initial": C.spearman(pr, df["word_initial"].astype(float))}
                _, ok = _log_ratio(df, s, "perm")
                ok &= _log_ratio(df, s, "pf")[1]
                sb["binned_by_expH"] = _binned(df, s, ok)
                blk["spaces"][s] = sb
            res["per"][f"{v}/{c}"] = blk
            sf = cfg.out / "e1" / f"sens_{v}_{c}.parquet"
            sd = pd.read_parquet(sf)
            if cfg.e1_sens_exact:
                V = int(sd["K"].max())
            sens = {}
            ref = None
            if V is not None:
                ref = sd[sd["K"] == V].set_index("row")
            for K, dk in sd.groupby("K"):
                e = {"n": int(len(dk)), "dropped": {**C.quartiles(dk["dropped"]), "mean": float(dk["dropped"].mean())},
                     "pr": C.quartiles(dk["pr_h"][dk["pr_h"] > 0])}
                gk = df["sent_id"].to_numpy()[dk["row"].to_numpy()]
                for ctrl in ("perm", "pf"):
                    pr, prc = dk["pr_h"].to_numpy(), dk[f"pr_{ctrl}_h"].to_numpy()
                    ok = (pr > 0) & (prc > 0)
                    lr = np.where(ok, np.log(np.where(ok, pr, 1) / np.where(ok, prc, 1)), np.nan)
                    e[f"log_pr_ratio_{ctrl}"] = C.strip_boot(
                        C.median_ci(lr, cfg.n_boot, seed=C.subseed(cfg.seed, "e1sens", v, c, K, ctrl), groups=gk))
                if ref is not None:
                    rr = ref.loc[dk["row"].to_numpy()]
                    a, b = dk["pr_h"].to_numpy(), rr["pr_h"].to_numpy()
                    ok = (a > 0) & (b > 0)
                    lpr = np.where(ok, np.log(np.where(ok, a, 1) / np.where(ok, b, 1)), np.nan)
                    ta, tb = dk["tr_h"].to_numpy(), rr["tr_h"].to_numpy()
                    e["vs_exact"] = {
                        "log_pr_over_exact": C.quartiles(lpr),
                        "abs_log_pr_over_exact_median": float(np.nanmedian(np.abs(lpr))) if ok.any() else float("nan"),
                        "tr_over_exact": C.quartiles(np.where(tb > 0, ta / np.where(tb > 0, tb, 1), np.nan)),
                        "r95": C.quartiles(dk["r95_h"]), "r95_minus_exact": C.quartiles(
                            dk["r95_h"].to_numpy().astype(float) - rr["r95_h"].to_numpy().astype(float)),
                        "spearman_pr_with_exact": C.spearman(a, b)}
                sens[_sens_key(K, V)] = e
            res["sens"][f"{v}/{c}"] = sens
    # hypothesis H2 (primary condition, trained, F_h), per control
    hyp = {}
    prim = cfg.primary
    has_init = "init" in cfg.variants
    for ctrl in ("perm", "pf"):
        key = f"log_pr_ratio_{ctrl}"
        tr = res["per"][f"trained/{prim}"]["spaces"]["h"][key]
        it = res["per"][f"init/{prim}"]["spaces"]["h"][key] if has_init else None
        ci_ok = tr["hi"] is not None and tr["hi"] < 0
        h9 = C.h9_check(tr["estimate"], it["estimate"]) if has_init else None
        sweep = {K: res["sens"][f"trained/{prim}"][K][key]["estimate"] for K in res["sens"][f"trained/{prim}"]}
        sweep_ok = all(x is not None and x < 0 for x in sweep.values())
        hyp[ctrl] = {"statistic": f"median log(PR / PR_ctrl), F_h, {prim}, trained",
                     "condition": prim, "trained": tr, "init": it,
                     "F_g_trained": res["per"][f"trained/{prim}"]["spaces"]["g"][key],
                     "F_g_init": res["per"][f"init/{prim}"]["spaces"]["g"][key] if has_init else None,
                     "ci_excludes_0_negative": bool(ci_ok), "h9": h9, "K_sweep_trained": sweep,
                     "K_sweep_same_sign": bool(sweep_ok), "verdict": C.verdict(ci_ok, h9, sweep_ok)}
        for c in cfg.conditions:
            if c != prim:
                hyp[ctrl][f"{c}_trained"] = res["per"][f"trained/{c}"]["spaces"]["h"][key]
                hyp[ctrl][f"{c}_init"] = res["per"][f"init/{c}"]["spaces"]["h"][key] if has_init else None
    res["H2"] = hyp
    return res


def run(cfg: C.Config) -> None:
    with C.StageTimer(cfg, "e1"):
        C.set_seeds(cfg.seed)
        pos, _ = load_positions(cfg.pdir / "uniform.npz")
        counts = np.load(cfg.pdir / "counts.npy")
        bins = C.frequency_bins(counts)
        tok = C.load_tokenizer(cfg)
        special = tok.all_special_ids
        todo = [(v, c) for v in cfg.variants for c in cfg.conditions
                if not ((cfg.out / "e1" / f"{v}_{c}.parquet").exists()
                        and (cfg.out / "e1" / f"sens_{v}_{c}.parquet").exists())]
        for v in cfg.variants:
            if not any(x[0] == v for x in todo):
                continue
            rm = C.load_variant(cfg, v)
            for c in cfg.conditions:
                if (v, c) not in todo:
                    continue
                t0 = time.time()
                _per_position(cfg, rm, v, c, pos, counts, bins, special)
                _sensitivity(cfg, rm, v, c, bins, special, len(pos))
                C.log(f"e1 {v}/{c}: {time.time() - t0:.1f}s")
            del rm
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        sp = cfg.out / "e1" / "summary.json"
        if sp.exists() and not todo:
            C.log("e1 summary exists, skipping")
            return
        t0 = time.time()
        res = summarise(cfg)
        res["freq_bins"] = {"n_bins_nonzero": int(len(np.unique(bins[bins > 0]))),
                            "bin_sizes": np.bincount(bins).tolist()}
        C.write_json(sp, res)
        C.log(f"e1 summary in {time.time() - t0:.1f}s: H2 perm {res['H2']['perm']['verdict']}, "
              f"perm_freq {res['H2']['pf']['verdict']}")

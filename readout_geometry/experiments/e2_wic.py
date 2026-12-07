"""Stage ``wic``: polysemy on WiC pairs (spec E2 polysemy; H4 and H4b with their H9 checks).

For each usable pair (train + validation), variant and condition, with h1, h2 the cached states at
the first subword of the two target occurrences and delta = h1 - h2:

* U(h1), U(h2): per-position visible subspaces of F_h (K = 256) at 0.9 / 0.95 / 0.99; P the
  projector on U(h1) + U(h2) (dimension r12; :func:`common.sumspace_sqnorm`, equivalent to
  ``subspace.sum_subspace``);
* ``vis_frac`` = ||P delta||^2 / ||delta||^2 and ``vis_enrich`` = vis_frac / (r12 / d);
* ``fisher_norm`` = delta^T F̄ delta / ||delta||^2, F̄ = (F(h1) + F(h2)) / 2;
* ``sym_kl`` = KL(p1 || p2) + KL(p2 || p1) of the full predictive distributions;
* ``cosine``(h1, h2) and ``l2`` = ||delta||;
* controls for vis_frac: ``vis_rand`` (random r12-dimensional subspace; for fixed delta,
  ||P delta||^2 / ||delta||^2 under a Haar-random P of rank r is exactly Beta(r/2, (d - r)/2), which
  is drawn directly), ``vis_mis`` (P of another pair, assigned by a random cyclic permutation),
  ``vis_perm`` (P from the permuted-codebook Fishers at h1 and h2).

Every feature is scored as a classifier of different-sense pairs (label 0, the positive class)
with an a priori orientation: larger = more different, except cosine (smaller = more different).
AUC CIs are clustered by target lemma. H4b compares logistic regressions (standardised features;
fisher_norm and sym_kl log-transformed) of cosine alone against cosine + one feature: fit on WiC
train, AUC on validation with a paired clustered bootstrap of the difference; and grouped 5-fold
cross-validation over train + validation (groups = lemma).

Outputs: ``<out>/wic/<variant>_<cond>.parquet`` (one row per pair) and ``<out>/wic/summary.json``.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .. import fisher as fz
from .. import stats as S
from ..cache import PositionStore
from . import common as C
from .e2_context import cyclic_derangement

FEATURES = {  # name: orientation (+1: larger means more different)
    "vis_frac_95": +1, "vis_enrich_95": +1, "fisher_norm": +1, "sym_kl": +1, "cosine": -1, "l2": +1,
    "vis_rand_95": +1, "vis_mis_95": +1, "vis_perm_95": +1, "vis_frac_90": +1, "vis_frac_99": +1,
    "vis_enrich_90": +1, "vis_enrich_99": +1,
}
H4B_ADD = ("vis_frac_95", "fisher_norm", "sym_kl")


def _mask_rows(V: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Zero rows k >= r[i] of V (n, R, d); also trims R to max(r)."""
    R = max(int(r.max()), 1)
    V = V[:, :R].clone()
    keep = torch.arange(R).unsqueeze(0) < r.unsqueeze(1)
    return V * keep.unsqueeze(-1).to(V.dtype)


@torch.no_grad()
def compute_pairs(cfg, rm, H: torch.Tensor, pair_rows: np.ndarray, delta_all: np.ndarray,
                  mis_src: np.ndarray, special, gen: torch.Generator, rng: np.random.Generator) -> dict:
    """Features for pairs ``pair_rows`` (indices into the pair list). ``H`` (2P, d) cached states,
    ``delta_all`` (P, d) all deltas, ``mis_src[j]`` = the pair whose delta is projected on pair j's P."""
    d = H.shape[1]
    idx = np.stack([2 * pair_rows, 2 * pair_rows + 1], 1).reshape(-1)
    h = H[idx].to(rm.device)
    logp = torch.log_softmax(rm.logits(h), -1)
    lp1, lp2 = logp[0::2], logp[1::2]
    p1, p2 = lp1.exp(), lp2.exp()
    sym_kl = ((p1 * (lp1 - lp2)).sum(-1) + (p2 * (lp2 - lp1)).sum(-1)).cpu().double().numpy()
    tk = fz.topk_from_logprobs(logp, cfg.K)
    M = fz.fisher_factors_from_topk(rm, h, tk.p_top, tk.idx, space="h")
    hd = h.cpu().double()
    delta = (hd[0::2] - hd[1::2])
    dn2 = delta.square().sum(-1)
    dl = delta.to(rm.device, torch.float32)
    Md1 = (M[0::2] @ dl.unsqueeze(-1)).squeeze(-1).square().sum(-1)
    Md2 = (M[1::2] @ dl.unsqueeze(-1)).squeeze(-1).square().sum(-1)
    fisher_norm = (0.5 * (Md1 + Md2)).cpu().double() / dn2
    sp = fz.spectrum(M, r_max=cfg.K)
    trF = fz.trace(sp.lam)
    del M
    ip = fz.permute_codebook(tk.idx, rm.vocab_size, generator=gen, exclude_special=special)
    Mp = fz.fisher_factors_from_topk(rm, h, tk.p_top, ip, space="h")
    spp = fz.spectrum(Mp, r_max=cfg.K)
    del Mp
    D_own = delta
    D_mis = torch.from_numpy(delta_all[mis_src[pair_rows]])
    Dm = torch.stack([D_own, D_mis], 1)                                  # (n, 2, d)
    dn2_mis = D_mis.square().sum(-1)
    out = {"pair_row": pair_rows, "sym_kl": sym_kl, "fisher_norm": fisher_norm.numpy(),
           "cosine": (torch.nn.functional.cosine_similarity(hd[0::2], hd[1::2], dim=-1)).numpy(),
           "l2": dn2.sqrt().numpy(), "H1": tk.entropy[0::2].cpu().numpy(), "H2": tk.entropy[1::2].cpu().numpy(),
           "trF1": trF[0::2].numpy(), "trF2": trF[1::2].numpy(),
           "dropped1": tk.dropped[0::2].cpu().numpy(), "dropped2": tk.dropped[1::2].cpu().numpy()}
    for t in cfg.thresholds:
        s = f"{int(round(t * 100))}"
        r = fz.visible_rank(sp.lam, t)
        V = _mask_rows(sp.V, r)
        sq, r12 = C.sumspace_sqnorm(V[0::2], V[1::2], Dm)
        out[f"r1_{s}"], out[f"r2_{s}"] = r[0::2].numpy(), r[1::2].numpy()
        out[f"r12_{s}"] = r12.numpy()
        vf = (sq[:, 0] / dn2).numpy()
        out[f"vis_frac_{s}"] = vf
        out[f"vis_enrich_{s}"] = vf / (r12.numpy() / d)
        # this pair's P applied to the delta of the pair that is assigned to it
        out[f"_mis_val_{s}"] = (sq[:, 1] / dn2_mis).numpy()
        out[f"vis_rand_{s}"] = rng.beta(np.maximum(r12.numpy(), 1) / 2, (d - r12.numpy()) / 2)
    rp = fz.visible_rank(spp.lam, cfg.threshold)
    Vp = _mask_rows(spp.V, rp)
    sqp, r12p = C.sumspace_sqnorm(Vp[0::2], Vp[1::2], D_own.unsqueeze(1))
    out["vis_perm_95"] = (sqp[:, 0] / dn2).numpy()
    out["r12_perm_95"] = r12p.numpy()
    return out


def _process(cfg, rm, variant, cond, pairs_df, special, sigma):
    import pandas as pd
    final = cfg.out / "wic" / f"{variant}_{cond}.parquet"
    if final.exists():
        C.log(f"wic {variant}/{cond}: done, skipping")
        return
    t0 = time.time()
    H = torch.from_numpy(PositionStore.open(C.store_path(cfg, variant, "wic", cond)).get("h"))
    P = len(pairs_df)
    assert H.shape[0] == 2 * P
    Hd = H.double()
    delta_all = (Hd[0::2] - Hd[1::2]).numpy()
    mis_src = np.empty(P, dtype=np.int64)
    mis_src[sigma] = np.arange(P)            # pair j's P receives the delta of the pair i with sigma(i) = j
    rng = C.np_rng(cfg.seed, "wic_rand", variant, cond)
    recs = []
    ch = max(8, cfg.fisher_chunk // 2)
    prog = C.Progress(P, f"wic {variant}/{cond} pairs")
    for a in range(0, P, ch):
        rows = np.arange(a, min(P, a + ch))
        gen = C.torch_gen(cfg.seed, "wic", variant, cond, a)
        recs.append(compute_pairs(cfg, rm, H, rows, delta_all, mis_src, special, gen, rng))
        prog.update(len(rows))
    cat = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    df = pairs_df.copy()
    for k, v in cat.items():
        if k == "pair_row" or k.startswith("_mis_val_"):
            continue
        df[k] = v
    for t in cfg.thresholds:
        s = f"{int(round(t * 100))}"
        vm = np.empty(P)
        vm[mis_src] = cat[f"_mis_val_{s}"]   # value computed at pair j belongs to pair mis_src[j]
        df[f"vis_mis_{s}"] = vm
    df["mis_pair_row"] = sigma
    C.write_parquet(final, df)
    C.log(f"wic {variant}/{cond}: {P} pairs in {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------------------------
# classification


def _design(df, feats):
    cols = []
    for f in feats:
        x = df[f].to_numpy(dtype=np.float64)
        if f in ("fisher_norm", "sym_kl"):
            x = np.log(np.maximum(x, 1e-30))
        cols.append(x)
    return np.stack(cols, 1)


def _fit_predict(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def h4b(df, cfg, key) -> dict:
    """Cosine alone vs cosine + feature: held-out validation AUC (paired clustered bootstrap) and
    grouped 5-fold CV over train + validation (groups = lemma). Positive class: different sense."""
    from sklearn.model_selection import GroupKFold
    y = (df["label"].to_numpy() == 0).astype(int)
    tr = (df["split"] == "train").to_numpy()
    va = ~tr
    words = df["word"].to_numpy()
    out = {"n_train": int(tr.sum()), "n_validation": int(va.sum())}
    if tr.sum() < 10 or va.sum() < 10 or len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
        out["skipped"] = "too few pairs"
        return out
    base_feats = ["cosine"]
    preds = {"cosine": _fit_predict(_design(df[tr], base_feats), y[tr], _design(df[va], base_feats))}
    for f in H4B_ADD:
        preds[f] = _fit_predict(_design(df[tr], base_feats + [f]), y[tr], _design(df[va], base_feats + [f]))
    aucs = {k: C.WeightedAUC(v, y[va] == 1) for k, v in preds.items()}
    out["validation_auc"] = {k: a(None) for k, a in aucs.items()}
    for f in H4B_ADD:
        a_f, a_c = aucs[f], aucs["cosine"]
        boot = C.boot_replicates(lambda w: a_f(w) - a_c(w), int(va.sum()), cfg.n_boot,
                                 seed=C.subseed(cfg.seed, "h4b", *key, f), groups=words[va])
        ci = C.ci_from_replicates(boot, a_f(None) - a_c(None))
        ci["p0"] = S.bootstrap_pvalue_from_replicates(boot, 0.0)
        out[f"validation_auc_diff_{f}"] = ci
    # grouped CV over train + validation
    n_groups = len(np.unique(words))
    k = min(5, n_groups)
    gkf = GroupKFold(n_splits=k, shuffle=True, random_state=C.subseed(cfg.seed, "h4b_cv") % (2 ** 31))
    folds = {m: [] for m in ["cosine", *H4B_ADD]}
    oof = {m: np.zeros(len(df)) for m in folds}
    for trn, tst in gkf.split(np.zeros(len(df)), y, groups=words):
        if len(np.unique(y[trn])) < 2 or len(np.unique(y[tst])) < 2:
            continue
        for m in folds:
            feats = base_feats + ([] if m == "cosine" else [m])
            p = _fit_predict(_design(df.iloc[trn], feats), y[trn], _design(df.iloc[tst], feats))
            oof[m][tst] = p
            folds[m].append(C.WeightedAUC(p, y[tst] == 1)(None))
    out["cv"] = {"n_folds": k, "fold_auc": folds,
                 "mean_auc": {m: float(np.mean(v)) if v else float("nan") for m, v in folds.items()},
                 "mean_auc_diff": {m: float(np.mean(np.subtract(folds[m], folds["cosine"]))) if folds[m] else float("nan")
                                   for m in H4B_ADD},
                 "fold_diffs_positive": {m: int(np.sum(np.subtract(folds[m], folds["cosine"]) > 0)) for m in H4B_ADD}}
    return out


SUBSETS = {
    "all": lambda df: np.ones(len(df), dtype=bool),
    "same_surface": lambda df: df["same_surface"].to_numpy(),
    "single_subword": lambda df: ((df["nsub1"] == 1) & (df["nsub2"] == 1)).to_numpy(),
    "single_subword_same_surface": lambda df: ((df["nsub1"] == 1) & (df["nsub2"] == 1) & df["same_surface"]).to_numpy(),
}
PRIMARY = {"masked": "single_subword", "visible": "all"}


def summarise(cfg) -> dict:
    import pandas as pd
    res = {"n_boot": cfg.n_boot, "positive_class": "different sense (label 0)",
           "orientation": {k: ("larger = more different" if v > 0 else "smaller = more different") for k, v in FEATURES.items()},
           "primary_subset": PRIMARY, "per": {}}
    for v in C.VARIANTS:
        for c in C.CONDITIONS:
            df = pd.read_parquet(cfg.out / "wic" / f"{v}_{c}.parquet")
            blk = {"n_pairs": int(len(df)),
                   "r12_95": C.quartiles(df["r12_95"]), "r1_95": C.quartiles(df["r1_95"]),
                   "dropped": C.quartiles(np.r_[df["dropped1"], df["dropped2"]]),
                   "n_invalid_fisher": int(((df["trF1"] <= 0) | (df["trF2"] <= 0)).sum()),
                   "n_zero_delta": int((df["l2"] <= 0).sum()), "subsets": {}}
            # Pairs whose two sentences are identical have delta = 0: every direction-of-delta
            # feature is 0/0 there. They are counted above and excluded from all statistics.
            df = df[df["l2"] > 0].reset_index(drop=True)
            for sname, fn in SUBSETS.items():
                m = fn(df)
                sub = df[m]
                y = sub["label"].to_numpy() == 0
                sb = {"n": int(m.sum()), "n_different": int(y.sum()), "n_words": int(sub["word"].nunique()),
                      "auc": {}}
                for f, sign in FEATURES.items():
                    sb["auc"][f] = C.strip_boot(C.auc_ci(sign * sub[f].to_numpy(), y, cfg.n_boot,
                                                         seed=C.subseed(cfg.seed, "wicauc", v, c, sname, f),
                                                         groups=sub["word"].to_numpy()))
                sb["vis_frac_95_by_label"] = {"same": C.quartiles(sub["vis_frac_95"][~y]),
                                              "different": C.quartiles(sub["vis_frac_95"][y])}
                blk["subsets"][sname] = sb
            blk["h4b"] = h4b(df[SUBSETS[PRIMARY[c]](df)].reset_index(drop=True), cfg, (v, c))
            res["per"][f"{v}/{c}"] = blk

    def auc_of(v, c, f):
        return res["per"][f"{v}/{c}"]["subsets"][PRIMARY[c]]["auc"][f]

    # H4
    hyp = {}
    for c in C.CONDITIONS:
        tr, it = auc_of("trained", c, "vis_frac_95"), auc_of("init", c, "vis_frac_95")
        ci_ok = tr["lo"] is not None and tr["lo"] > 0.5
        h9 = C.h9_check(tr["estimate"] - 0.5, it["estimate"] - 0.5)
        sweep = {s: auc_of("trained", c, f"vis_frac_{s}")["estimate"] for s in ("90", "95", "99")}
        sweep_ok = all(x is not None and x > 0.5 for x in sweep.values())
        verdict = "fails" if not ci_ok else ("fails H9 check" if h9["fails"] else
                                             ("fails sensitivity sweep" if not sweep_ok else "holds"))
        hyp[c] = {"statistic": f"AUC of vis_frac (0.95) for different-sense pairs, subset {PRIMARY[c]}",
                  "trained": tr, "init": it,
                  "controls_trained": {k: auc_of("trained", c, k) for k in ("vis_rand_95", "vis_mis_95", "vis_perm_95",
                                                                            "vis_enrich_95", "cosine", "l2",
                                                                            "fisher_norm", "sym_kl")},
                  "controls_init": {k: auc_of("init", c, k) for k in ("vis_rand_95", "vis_mis_95", "vis_perm_95", "cosine")},
                  "ci_above_half": bool(ci_ok), "h9": h9, "threshold_sweep_trained": sweep,
                  "threshold_sweep_same_side": bool(sweep_ok), "verdict": verdict}
    res["H4"] = hyp
    # H4b
    hb = {}
    for c in C.CONDITIONS:
        t_ = res["per"][f"trained/{c}"]["h4b"]
        i_ = res["per"][f"init/{c}"]["h4b"]
        if "skipped" in t_ or "skipped" in i_:
            hb[c] = {"verdict": "not evaluated (too few pairs)"}
            continue
        entry = {}
        for f in H4B_ADD:
            tr, it = t_[f"validation_auc_diff_{f}"], i_[f"validation_auc_diff_{f}"]
            ci_ok = tr["lo"] is not None and tr["lo"] > 0
            h9 = C.h9_check(tr["estimate"], it["estimate"])
            verdict = "fails" if not ci_ok else ("fails H9 check" if h9["fails"] else "holds")
            entry[f] = {"trained": tr, "init": it, "cv_mean_diff_trained": t_["cv"]["mean_auc_diff"][f],
                        "cv_mean_diff_init": i_["cv"]["mean_auc_diff"][f],
                        "cv_folds_positive_trained": t_["cv"]["fold_diffs_positive"][f],
                        "validation_auc_trained": t_["validation_auc"][f],
                        "validation_auc_cosine_trained": t_["validation_auc"]["cosine"],
                        "ci_above_0": bool(ci_ok), "h9": h9, "verdict": verdict}
        hb[c] = entry
    res["H4b"] = hb
    return res


def run(cfg: C.Config) -> None:
    import pandas as pd
    with C.StageTimer(cfg, "wic"):
        C.set_seeds(cfg.seed)
        pairs_df = pd.read_parquet(cfg.out / "positions" / "wic_pairs.parquet")
        tok = C.load_tokenizer(cfg)
        special = tok.all_special_ids
        sigma = cyclic_derangement(len(pairs_df), C.np_rng(cfg.seed, "wic_mismatch"))
        todo = [(v, c) for v in C.VARIANTS for c in C.CONDITIONS
                if not (cfg.out / "wic" / f"{v}_{c}.parquet").exists()]
        for v in C.VARIANTS:
            if not any(x[0] == v for x in todo):
                continue
            rm = C.load_variant(cfg, v)
            for c in C.CONDITIONS:
                if (v, c) in todo:
                    _process(cfg, rm, v, c, pairs_df, special, sigma)
            del rm
        sp = cfg.out / "wic" / "summary.json"
        if sp.exists() and not todo:
            C.log("wic summary exists, skipping")
            return
        t0 = time.time()
        res = summarise(cfg)
        C.write_json(sp, res)
        C.log(f"wic summary in {time.time() - t0:.1f}s: H4 masked {res['H4']['masked']['verdict']}, "
              f"visible {res['H4']['visible']['verdict']}")

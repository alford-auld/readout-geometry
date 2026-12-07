"""Stage ``e2``: where contextual variation goes, per token type (spec E2; H3 and its H9 check).

For every variant, condition (``masked``, ``visible``, and ``shuffled`` = the shuffled-context
control, visible input) and token type S of the ``types`` set:

* mean Fisher F̄_S over the type's positions (F_h, K = 256; ``subspace``'s float64 accumulator),
  its eigendecomposition, visible subspace Ū_S at 0.9 / 0.95 / 0.99 (dimension r_S);
* Cov_S (within-type covariance of h) and Cov_all (covariance of h over the ``uniform`` set of the
  same variant and condition; for ``shuffled`` the visible ``uniform`` set);
* rho(Ū_S; Cov_S), rho(Ū_S; Cov_all), enrichments eta, phi_S = rho(.; Cov_S) / rho(.; Cov_all),
  kappa_S = 1/2 tr(F̄_S Cov_S), mean tr F and mean H(p) of the type;
* controls at the same r_S: ``random`` (Haar subspace, mean of phi over ``cfg.e2_n_random`` draws;
  the ratio of mean rhos is kept as well), ``mismatched`` (top-r_S eigenvectors of the mean Fisher
  of another type, assigned by a random cyclic permutation of the types, identical in every
  variant/condition), ``perm`` (Ū from the permuted-codebook mean Fisher), ``pca`` (top-r_S
  principal directions of Cov_all: rho for Cov_S and Cov_all, a ceiling for scale);
* anisotropy rerun: all states and matrices are expressed in the orthonormal basis B of the
  complement of the top ``cfg.aniso_k`` principal directions of Cov_all (d' = d - 3); Ū_S is the
  visible subspace of B F̄_S B^T, random subspaces are drawn in d' dimensions. Removing the global
  mean is implicit: every statistic here is a centred covariance, which the mean does not change.

``cfg.fisher_mode == "exact"``: F̄_S and the permuted-codebook F̄_S use the full-vocabulary Fisher
(as in E1; the permuted control permutes the probabilities of all non-special ids). The Fishers of
all positions of a block of ``cfg.e2_part_types`` types are computed in batches of
``cfg.exact_batch`` rows and summed per type and half. Conditions are ``cfg.e2_conds`` (for causal
models only ``next``; the shuffled-context control only where ``cfg.e2_shuffled``).

Implementation: for each eigenbasis Q (rows by decreasing eigenvalue) the cumulative captured
fractions ("profiles") cumsum_k q_k^T C q_k / tr C are stored, so rho for any r (any threshold,
or the r_S of another type) is a lookup. Per type: ``<out>/e2/<variant>_<cond>.parquet``
(scalars, one row per type) and ``..._profiles.npz``; summaries in ``<out>/e2/summary.json``.
"""
from __future__ import annotations

import shutil
import time

import numpy as np
import torch

from .. import data as D
from .. import fisher as fz
from .. import stats as S
from .. import subspace as ss
from ..cache import PositionStore
from . import common as C
from .extract import load_positions

E2_CONDS = ("masked", "visible", "shuffled")


def _tkey(t: float) -> str:
    return f"{int(round(t * 100))}"


def cyclic_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sattolo's algorithm: a uniformly random cyclic permutation (no fixed points), (n,) int64."""
    a = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = rng.integers(0, i)
        a[i], a[j] = a[j], a[i]
    return a


def profile_data(Q: torch.Tensor, Xc: torch.Tensor) -> np.ndarray:
    """cumsum_k ||Xc q_k||^2 / ||Xc||^2 for rows q_k of Q (r, d); Xc (n, d) centred data. float64."""
    p = (Xc @ Q.T).square().sum(0)
    return (torch.cumsum(p, 0) / Xc.square().sum()).numpy()


def profile_cov(Q: torch.Tensor, Cm: torch.Tensor) -> np.ndarray:
    """cumsum_k q_k^T C q_k / tr C for rows q_k of Q (r, d); Cm (d, d) PSD. float64."""
    p = ((Q @ Cm) * Q).sum(1)
    return (torch.cumsum(p, 0) / torch.trace(Cm)).numpy()


def random_phi(Xc: torch.Tensor, Cm: torch.Tensor, rs: list[int], n_draws: int,
               gen: torch.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random-subspace control at dimensions ``rs``: (mean over draws of phi, ratio of mean rhos).

    Each draw is one Haar r_max-dimensional subspace; its first r rows are a Haar r-subspace."""
    d = Xc.shape[1]
    rmax = max(rs)
    phis, rS, rA = [], [], []
    for _ in range(n_draws):
        R = ss.random_subspace(rmax, d, generator=gen, dtype=torch.float64)
        cs, ca = profile_data(R, Xc), profile_cov(R, Cm)
        idx = np.asarray(rs) - 1
        phis.append(cs[idx] / ca[idx])
        rS.append(cs[idx])
        rA.append(ca[idx])
    return np.mean(phis, 0), np.mean(rS, 0) / np.mean(rA, 0)


def _ranks(lam: torch.Tensor, thresholds) -> list[int]:
    return [int(fz.visible_rank(lam.unsqueeze(0), t)[0]) for t in thresholds]


@torch.no_grad()
def _type_fisher(cfg, rm, Hd: torch.Tensor, special, gen, n_a: int):
    """Mean Fisher (F_h) and permuted-codebook mean Fisher over the states Hd (n, d) on device,
    plus the mean Fishers of the two halves (rows < n_a and rows >= n_a) for the split-half check."""
    acc = [ss.FisherAccumulator(rm.d), ss.FisherAccumulator(rm.d)]
    accp = ss.FisherAccumulator(rm.d)
    ent, drop, trs = [], [], []
    for c0 in range(0, len(Hd), cfg.fisher_chunk):
        h = Hd[c0:c0 + cfg.fisher_chunk]
        tk = fz.topk_probs(rm.logits(h), cfg.K)
        M = fz.fisher_factors_from_topk(rm, h, tk.p_top, tk.idx, space="h")
        cut = min(max(n_a - c0, 0), len(h))
        if cut > 0:
            acc[0].add(M[:cut])
        if cut < len(h):
            acc[1].add(M[cut:])
        trs.append(fz.trace_from_factor(M).cpu())
        del M
        ip = fz.permute_codebook(tk.idx, rm.vocab_size, generator=gen, exclude_special=special)
        Mp = fz.fisher_factors_from_topk(rm, h, tk.p_top, ip, space="h")
        accp.add(Mp)
        del Mp
        ent.append(tk.entropy.cpu())
        drop.append(tk.dropped.cpu())
    Fbar = (acc[0].G + acc[1].G) / max(acc[0].count + acc[1].count, 1)
    return (Fbar, accp.mean(), acc[0].mean(), acc[1].mean(), torch.cat(ent).double().numpy(),
            torch.cat(drop).double().numpy(), torch.cat(trs).double().numpy())


@torch.no_grad()
def _block_fisher_exact(cfg, rm, ef, H: torch.Tensor, gis: list, n_as: list, g_perm, gen):
    """Exact mean-Fisher sums for a block of types. ``gis[j]``: row indices into ``H`` of type j (in
    the type's random order; rows ``< n_as[j]`` form half A). Returns per type j a tuple
    (Fbar, Fp, FA, FB, entropy, dropped, trF) as :func:`_type_fisher`."""
    d = rm.d
    nb = len(gis)
    rows = np.concatenate(gis)
    tid = np.concatenate([np.full(len(g), j, dtype=np.int64) for j, g in enumerate(gis)])
    half = np.concatenate([(np.arange(len(g)) >= na).astype(np.int64) for g, na in zip(gis, n_as)])
    slot = 2 * tid + half
    Ssum = torch.zeros(2 * nb, d, d, dtype=torch.float64)
    Spsum = torch.zeros(nb, d, d, dtype=torch.float64)
    ent = np.empty(len(rows))
    trs = np.empty(len(rows))
    for c0 in range(0, len(rows), cfg.exact_batch):
        c1 = min(len(rows), c0 + cfg.exact_batch)
        h = H[rows[c0:c1]].to(rm.device, torch.float32)
        logp = torch.log_softmax(rm.logits(h), -1)
        ent[c0:c1] = fz.entropy_from_logprobs(logp).cpu().double().numpy()
        p = logp.exp()
        del logp
        Fg, Fgp = ef.fg([p, fz.permute_within_groups(p, g_perm, gen)])
        del p
        u = rm.head.head_u(h)
        Fh = fz.pullback_matrix(Fg, u, rm.head)
        del Fg
        trs[c0:c1] = torch.diagonal(Fh, dim1=-2, dim2=-1).sum(-1).cpu().double().numpy()
        sl = torch.as_tensor(slot[c0:c1], device=Fh.device)
        Ssum += torch.zeros(2 * nb, d, d, device=Fh.device).index_add_(0, sl, Fh).cpu().double()
        del Fh
        Fhp = fz.pullback_matrix(Fgp, u, rm.head)
        del Fgp
        tl = torch.as_tensor(tid[c0:c1], device=Fhp.device)
        Spsum += torch.zeros(nb, d, d, device=Fhp.device).index_add_(0, tl, Fhp).cpu().double()
        del Fhp
    out = []
    start = 0
    for j, (g, na) in enumerate(zip(gis, n_as)):
        n = len(g)
        nbm = n - na
        FA, FB = Ssum[2 * j] / max(na, 1), Ssum[2 * j + 1] / max(nbm, 1)
        Fbar = (Ssum[2 * j] + Ssum[2 * j + 1]) / max(n, 1)
        sl = slice(start, start + n)
        out.append((Fbar, Spsum[j] / max(n, 1), FA, FB, ent[sl], np.zeros(n), trs[sl]))
        start += n
    return out


def split_half_phi(FA, FB, XA, XB, C_all, threshold) -> tuple[float, float]:
    """Cross-fitted phi: Ū from one half's mean Fisher against the OTHER half's Cov (out-of-sample),
    and against its own half (in-sample, same n), each averaged over the two directions."""
    out, ins = [], []
    for F1, X1, X2 in ((FA, XA, XB), (FB, XB, XA)):
        v = ss.visible_from_matrix(F1, threshold)
        if v["r"] == 0:
            return float("nan"), float("nan")
        den = ss.captured_fraction(v["V"].double(), C_all)
        out.append(ss.captured_fraction_data(v["V"].double(), X2) / den)
        ins.append(ss.captured_fraction_data(v["V"].double(), X1) / den)
    return float(np.mean(out)), float(np.mean(ins))


def _process(cfg, rm, variant: str, cond: str, types_meta, tpos, special, sigma):
    import pandas as pd
    final = cfg.out / cfg.e2_dir / f"{variant}_{cond}.parquet"
    fprof = cfg.out / cfg.e2_dir / f"{variant}_{cond}_profiles.npz"
    if final.exists() and fprof.exists():
        C.log(f"e2 {variant}/{cond}: done, skipping")
        return
    ucond = "visible" if cond == "shuffled" else cond
    set_name = "shuffled" if cond == "shuffled" else "types"
    exact = cfg.fisher_mode == "exact"
    if exact:
        ef = fz.ExactFisher(rm.W, k_head=cfg.exact_k_head)
        g_perm = np.zeros(rm.vocab_size, dtype=np.int64)
        g_perm[np.asarray(list(special), dtype=np.int64)] = -1
    t0 = time.time()
    if cfg.e2_cov_all == "uniform":
        X_all = PositionStore.open(C.store_path(cfg, variant, "uniform", ucond)).get("h")
        cov_src = f"{ucond} uniform"
    elif cfg.e2_cov_all == "pooled":          # all rows of the set processed here (type-weighted)
        X_all = PositionStore.open(C.store_path(cfg, variant, set_name, ucond)).get("h")
        cov_src = f"pooled {set_name}_{ucond} rows"
    else:
        raise ValueError(f"e2_cov_all {cfg.e2_cov_all!r}")
    C_all = ss.covariance(X_all)                                   # (d, d) float64 CPU
    del X_all
    ev_all, Q_all = torch.linalg.eigh(C_all)
    ev_all, Q_all = ev_all.flip(0).clamp_min(0), Q_all.flip(1).T.contiguous()   # rows, descending
    B = Q_all[cfg.aniso_k:]                                        # complement basis (d', d)
    C_all_b = B @ C_all @ B.T
    H = torch.from_numpy(PositionStore.open(C.store_path(cfg, variant, set_name, ucond)).get("h"))
    d = H.shape[1]
    db = d - cfg.aniso_k
    type_ids = types_meta["type_id"].to_numpy()
    T = len(type_ids)
    order = np.argsort(tpos.orig_id, kind="stable")
    st_ = np.searchsorted(tpos.orig_id[order], type_ids, "left")
    en_ = np.searchsorted(tpos.orig_id[order], type_ids, "right")
    groups = [order[a:b] for a, b in zip(st_, en_)]
    inv_sigma = np.empty(T, dtype=np.int64)
    inv_sigma[sigma] = np.arange(T)
    C.log(f"e2 {variant}/{cond}: {T} types, {len(H)} states, Cov_all from {cov_src} "
          f"(top-3 PCs carry {float(ev_all[:3].sum() / ev_all.sum()):.3f} of the variance), {time.time() - t0:.1f}s")

    def centred(i):
        X = H[groups[i]].double()
        return X - X.mean(0, keepdim=True)

    pdir = cfg.out / cfg.e2_dir / "parts" / f"{variant}_{cond}"
    pdir.mkdir(parents=True, exist_ok=True)
    blocks = list(range(0, T, cfg.e2_part_types))
    done = sum(min(cfg.e2_part_types, T - a) for a in blocks if (pdir / f"{a:05d}.npz").exists())
    prog = C.Progress(T, f"e2 {variant}/{cond} types", done=done)
    ths = list(cfg.thresholds)
    for a in blocks:
        f = pdir / f"{a:05d}.npz"
        if f.exists():
            continue
        b = min(T, a + cfg.e2_part_types)
        rec = {k: [] for k in ("idx", "n", "mean_trF", "mean_H", "mean_dropped", "trF_mean_check",
                               "trCov_S", "kappa", "r", "rb", "r_perm", "rand_phi", "rand_phi_rom",
                               "rand_phi_b", "lam", "lam_b", "cS", "cA", "cS_p", "cA_p", "cS_pca",
                               "cSb", "cAb", "mis_to", "mis_cS", "mis_cSb",
                               "phi_half_out", "phi_half_in")}
        if exact:
            gens = [C.torch_gen(cfg.seed, "e2", variant, cond, int(type_ids[i])) for i in range(a, b)]
            gis = [groups[i][torch.randperm(len(groups[i]), generator=gens[i - a]).numpy()] for i in range(a, b)]
            pre = _block_fisher_exact(cfg, rm, ef, H, gis, [len(g) // 2 for g in gis], g_perm,
                                      C.torch_gen(cfg.seed, "e2perm", variant, cond, a))
        for i in range(a, b):
            if exact:
                gen, g_i = gens[i - a], gis[i - a]
                n_a = len(g_i) // 2
                Fbar, Fp, FA, FB, ent, drop, trs = pre[i - a]
            else:
                gen = C.torch_gen(cfg.seed, "e2", variant, cond, int(type_ids[i]))
                g_i = groups[i][torch.randperm(len(groups[i]), generator=gen).numpy()]   # random halves
                n_a = len(g_i) // 2
                Hd = H[g_i].to(rm.device)
                Fbar, Fp, FA, FB, ent, drop, trs = _type_fisher(cfg, rm, Hd, special, gen, n_a)
                del Hd
            Xc = centred(i)
            XA, XB = H[g_i[:n_a]].double(), H[g_i[n_a:]].double()
            ph_out, ph_in = split_half_phi(FA, FB, XA, XB, C_all, cfg.threshold)
            n = Xc.shape[0]
            cov_S = Xc.T @ Xc / n
            vis = ss.visible_from_matrix(Fbar)
            visp = ss.visible_from_matrix(Fp)
            Fb = B @ Fbar @ B.T
            visb = ss.visible_from_matrix(Fb)
            Q, Qp, Qb = vis["V_all"], visp["V_all"], visb["V_all"]
            Xb = Xc @ B.T
            r = _ranks(vis["lam"], ths)
            rb = _ranks(visb["lam"], ths)
            rec["idx"].append(i)
            rec["n"].append(n)
            rec["phi_half_out"].append(ph_out)
            rec["phi_half_in"].append(ph_in)
            rec["mean_trF"].append(vis["trace"])
            rec["trF_mean_check"].append(float(trs.mean()))
            rec["mean_H"].append(float(ent.mean()))
            rec["mean_dropped"].append(float(drop.mean()))
            rec["trCov_S"].append(float(torch.trace(cov_S)))
            rec["kappa"].append(ss.fisher_weighted_variation(Fbar, cov_S))
            rec["r"].append(r)
            rec["rb"].append(rb)
            rec["r_perm"].append(_ranks(visp["lam"], [cfg.threshold])[0])
            rec["lam"].append(vis["lam"].numpy())
            rec["lam_b"].append(visb["lam"].numpy())
            rec["cS"].append(profile_data(Q, Xc))
            rec["cA"].append(profile_cov(Q, C_all))
            rec["cS_p"].append(profile_data(Qp, Xc))
            rec["cA_p"].append(profile_cov(Qp, C_all))
            rec["cS_pca"].append(profile_data(Q_all, Xc))
            rec["cSb"].append(profile_data(Qb, Xb))
            rec["cAb"].append(profile_cov(Qb, C_all_b))
            if min(r) > 0:
                rp, rr = random_phi(Xc, C_all, r, cfg.e2_n_random, gen)
                rpb, _ = random_phi(Xb, C_all_b, rb, cfg.e2_n_random, gen)
            else:
                rp = rr = rpb = np.full(len(ths), np.nan)
            rec["rand_phi"].append(rp)
            rec["rand_phi_rom"].append(rr)
            rec["rand_phi_b"].append(rpb)
            # mismatched: this type's eigenvectors against the type that is assigned to it
            j = int(inv_sigma[i])
            Xj = centred(j)
            rec["mis_to"].append(j)
            rec["mis_cS"].append(profile_data(Q, Xj))
            rec["mis_cSb"].append(profile_data(Qb, Xj @ B.T))
            prog.update()
        C.save_npz(f, **{k: np.asarray(v, dtype=np.int64 if k in ("idx", "n", "r", "rb", "r_perm", "mis_to")
                                       else (np.float64 if k not in ("lam", "lam_b", "cS", "cA", "cS_p", "cA_p",
                                                                    "cS_pca", "cSb", "cAb", "mis_cS", "mis_cSb")
                                             else np.float32)) for k, v in rec.items()})
        if exact:
            del pre
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()            # keep the MPS allocator cache from growing across blocks
    # ---- assemble
    parts = [np.load(pdir / f"{a:05d}.npz") for a in blocks]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    assert np.array_equal(cat["idx"], np.arange(T))
    mis_cS = np.empty_like(cat["mis_cS"])
    mis_cSb = np.empty_like(cat["mis_cSb"])
    mis_cS[cat["mis_to"]] = cat["mis_cS"]
    mis_cSb[cat["mis_to"]] = cat["mis_cSb"]
    cA_pca = (torch.cumsum(ev_all, 0) / ev_all.sum()).numpy()
    df = types_meta.copy()
    for k in ("n", "mean_trF", "trF_mean_check", "mean_H", "mean_dropped", "trCov_S", "kappa", "r_perm",
              "phi_half_out", "phi_half_in"):
        df[k] = cat[k]
    df["mis_type"] = sigma
    rows = np.arange(T)
    for ti, t in enumerate(ths):
        s = _tkey(t)
        r = cat["r"][:, ti]
        rb = cat["rb"][:, ti]
        ok, okb = r > 0, rb > 0
        ri, rbi = np.maximum(r, 1) - 1, np.maximum(rb, 1) - 1

        def at(prof, idx, mask, rows_=rows):
            out = prof[rows_, idx].astype(np.float64)
            out[~mask] = np.nan
            return out
        rho_S, rho_A = at(cat["cS"], ri, ok), at(cat["cA"], ri, ok)
        df[f"r_{s}"] = r
        df[f"rho_S_{s}"], df[f"rho_all_{s}"] = rho_S, rho_A
        df[f"eta_S_{s}"], df[f"eta_all_{s}"] = rho_S / (r / d), rho_A / (r / d)
        df[f"phi_{s}"] = rho_S / rho_A
        df[f"phi_rand_{s}"] = cat["rand_phi"][:, ti]
        df[f"phi_rand_rom_{s}"] = cat["rand_phi_rom"][:, ti]
        df[f"phi_mis_{s}"] = at(mis_cS, ri, ok) / at(cat["cA"], ri, ok, sigma)
        df[f"phi_perm_{s}"] = at(cat["cS_p"], ri, ok) / at(cat["cA_p"], ri, ok)
        df[f"rho_pca_S_{s}"] = at(cat["cS_pca"], ri, ok)
        df[f"rho_pca_all_{s}"] = np.where(ok, cA_pca[ri], np.nan)
        df[f"rb_{s}"] = rb
        df[f"phi_b_{s}"] = at(cat["cSb"], rbi, okb) / at(cat["cAb"], rbi, okb)
        df[f"phi_b_rand_{s}"] = cat["rand_phi_b"][:, ti]
        df[f"phi_b_mis_{s}"] = at(mis_cSb, rbi, okb) / at(cat["cAb"], rbi, okb, sigma)
    C.write_parquet(final, df)
    C.save_npz(fprof, **{k: cat[k] for k in ("lam", "lam_b", "cS", "cA", "cS_p", "cA_p", "cS_pca", "cSb", "cAb")},
               mis_cS=mis_cS, mis_cSb=mis_cSb, cA_pca=cA_pca, ev_all=ev_all.numpy(), sigma=sigma)
    shutil.rmtree(pdir)
    C.log(f"e2 {variant}/{cond}: {time.time() - t0:.1f}s")


# --------------------------------------------------------------------------------------------
# summaries


def _mci(x, cfg, *key):
    out = C.median_ci(x, cfg.n_boot, seed=C.subseed(cfg.seed, "e2ci", *key))
    if out.get("n", 0):
        out["p1"] = S.bootstrap_pvalue_from_replicates(out["_boot"], 1.0)
        out["p0"] = S.bootstrap_pvalue_from_replicates(out["_boot"], 0.0)
    return C.strip_boot(out)


def _partial(df, senses, cfg, key):
    m = (df["cls"] == "word").to_numpy() & (senses >= 1) & np.isfinite(df["phi_95"].to_numpy())
    x, y = df["phi_95"].to_numpy()[m], senses[m].astype(float)
    z = np.log(df["count"].to_numpy()[m].astype(float))
    if m.sum() < 10:
        return {"n": int(m.sum()), "estimate": float("nan"), "lo": float("nan"), "hi": float("nan")}
    est = C.partial_spearman(x, y, z)
    boot = S.bootstrap_distribution(lambda i: C.partial_spearman(x[i], y[i], z[i]), len(x),
                                    cfg.n_boot, seed=C.subseed(cfg.seed, "e2ps", *key))
    out = C.ci_from_replicates(boot, est)
    out.update(n=int(m.sum()), raw_spearman=C.spearman(x, y),
               note="alphabetic whole-word types with >= 1 WordNet sense; control: log corpus count")
    return out


def summarise(cfg, senses_by_type) -> dict:
    import pandas as pd
    res = {"thresholds": list(cfg.thresholds), "n_boot": cfg.n_boot, "fisher_mode": cfg.fisher_mode, "per": {}}
    dfs = {}
    for v in cfg.variants:
        for c in cfg.e2_conds:
            df = pd.read_parquet(cfg.out / cfg.e2_dir / f"{v}_{c}.parquet")
            dfs[(v, c)] = df
            key = (v, c)
            blk = {"n_types": int(len(df)), "n_invalid_fisher": int((df["r_95"] == 0).sum()),
                   "n_positions": int(df["n"].sum()),
                   "mean_dropped": C.quartiles(df["mean_dropped"]),
                   "mean_H": C.quartiles(df["mean_H"]), "mean_trF": C.quartiles(df["mean_trF"]),
                   "kappa": C.quartiles(df["kappa"]), "trCov_S": C.quartiles(df["trCov_S"]),
                   "thresholds": {}}
            for t in cfg.thresholds:
                s = _tkey(t)
                tb = {"r": C.quartiles(df[f"r_{s}"][df[f"r_{s}"] > 0]),
                      "phi": _mci(df[f"phi_{s}"], cfg, *key, s, "phi"),
                      "phi_random": _mci(df[f"phi_rand_{s}"], cfg, *key, s, "rand"),
                      "phi_random_ratio_of_means": C.quartiles(df[f"phi_rand_rom_{s}"]),
                      "phi_mismatched": _mci(df[f"phi_mis_{s}"], cfg, *key, s, "mis"),
                      "phi_perm": _mci(df[f"phi_perm_{s}"], cfg, *key, s, "perm"),
                      "phi_minus_mismatched": _mci(df[f"phi_{s}"] - df[f"phi_mis_{s}"], cfg, *key, s, "dmis"),
                      "phi_minus_random": _mci(df[f"phi_{s}"] - df[f"phi_rand_{s}"], cfg, *key, s, "drand"),
                      "phi_minus_perm": _mci(df[f"phi_{s}"] - df[f"phi_perm_{s}"], cfg, *key, s, "dperm"),
                      "rho_S": C.quartiles(df[f"rho_S_{s}"]), "rho_all": C.quartiles(df[f"rho_all_{s}"]),
                      "eta_S": C.quartiles(df[f"eta_S_{s}"]), "eta_all": C.quartiles(df[f"eta_all_{s}"]),
                      "rho_pca_S": C.quartiles(df[f"rho_pca_S_{s}"]),
                      "rho_pca_all": C.quartiles(df[f"rho_pca_all_{s}"]),
                      "aniso": {"r": C.quartiles(df[f"rb_{s}"][df[f"rb_{s}"] > 0]),
                                "phi": _mci(df[f"phi_b_{s}"], cfg, *key, s, "b"),
                                "phi_random": _mci(df[f"phi_b_rand_{s}"], cfg, *key, s, "brand"),
                                "phi_mismatched": _mci(df[f"phi_b_mis_{s}"], cfg, *key, s, "bmis"),
                                "phi_minus_mismatched": _mci(df[f"phi_b_{s}"] - df[f"phi_b_mis_{s}"], cfg, *key, s, "bdmis"),
                                "phi_minus_random": _mci(df[f"phi_b_{s}"] - df[f"phi_b_rand_{s}"], cfg, *key, s, "bdrand")}}
                blk["thresholds"][s] = tb
            blk["split_half_95"] = {
                "phi_out_of_sample": _mci(df["phi_half_out"], cfg, *key, "half_out"),
                "phi_in_sample": _mci(df["phi_half_in"], cfg, *key, "half_in"),
                "in_minus_out": _mci(df["phi_half_in"] - df["phi_half_out"], cfg, *key, "half_d"),
                "note": "U from the mean Fisher of a random half of the type's positions; Cov_S from the "
                        "other half (out) or the same half (in); threshold 0.95"}
            blk["by_class"] = {cl: _mci(g["phi_95"], cfg, *key, "cls", cl) for cl, g in df.groupby("cls")}
            blk["partial_spearman_phi_senses"] = _partial(df, senses_by_type, cfg, key)
            res["per"][f"{v}/{c}"] = blk
        if cfg.e2_shuffled:
            # shuffled-context control, paired per type against the visible condition
            dv, dsh = dfs[(v, "visible")], dfs[(v, "shuffled")]
            res["per"][f"{v}/visible"]["visible_minus_shuffled_phi"] = _mci(
                dv["phi_95"].to_numpy() - dsh["phi_95"].to_numpy(), cfg, v, "vis-shuf")
    prim = cfg.primary
    has_init = "init" in cfg.variants
    tr = res["per"][f"trained/{prim}"]["thresholds"]["95"]["phi"]
    it = res["per"][f"init/{prim}"]["thresholds"]["95"]["phi"] if has_init else None
    ci_ok = tr["hi"] is not None and tr["hi"] < 1
    h9 = C.h9_check(tr["estimate"] - 1, it["estimate"] - 1) if has_init else None
    sweep = {s: res["per"][f"trained/{prim}"]["thresholds"][s]["phi"]["estimate"]
             for s in res["per"][f"trained/{prim}"]["thresholds"]}
    sweep_ok = all(x is not None and x < 1 for x in sweep.values())
    res["H3"] = {"statistic": f"median phi_S over types, threshold 0.95, F_h, {prim}, trained", "condition": prim,
                 "trained": tr, "init": it, "ci_below_1": bool(ci_ok), "h9": h9, "threshold_sweep_trained": sweep,
                 "threshold_sweep_same_sign": bool(sweep_ok), "verdict": C.verdict(ci_ok, h9, sweep_ok)}
    for c in cfg.conditions:
        if c != prim:
            res["H3"][f"{c}_trained"] = res["per"][f"trained/{c}"]["thresholds"]["95"]["phi"]
            res["H3"][f"{c}_init"] = res["per"][f"init/{c}"]["thresholds"]["95"]["phi"] if has_init else None
    res["sanity_random_phi"] = {f"{v}/{c}": {"median_phi_random": res["per"][f"{v}/{c}"]["thresholds"]["95"]["phi_random"],
                                             "ratio_of_means": res["per"][f"{v}/{c}"]["thresholds"]["95"]["phi_random_ratio_of_means"]}
                                for v in cfg.variants for c in cfg.e2_conds}
    return res


def run(cfg: C.Config) -> None:
    import pandas as pd
    with C.StageTimer(cfg, cfg.e2_dir):
        C.set_seeds(cfg.seed)
        pdir = cfg.pdir
        types_meta = pd.read_parquet(pdir / "types_meta.parquet")
        tpos, _ = load_positions(pdir / "types.npz")
        tok = C.load_tokenizer(cfg)
        special = tok.all_special_ids
        sigma = cyclic_derangement(len(types_meta), C.np_rng(cfg.seed, "e2_mismatch"))
        todo = [(v, c) for v in cfg.variants for c in cfg.e2_conds
                if not (cfg.out / cfg.e2_dir / f"{v}_{c}.parquet").exists()]
        for v in cfg.variants:
            if not any(x[0] == v for x in todo):
                continue
            rm = C.load_variant(cfg, v)
            for c in cfg.e2_conds:
                if (v, c) in todo:
                    _process(cfg, rm, v, c, types_meta, tpos, special, sigma)
            del rm
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        sp = cfg.out / cfg.e2_dir / "summary.json"
        if sp.exists() and not todo:
            C.log("e2 summary exists, skipping")
            return
        sc_path = pdir / "sense_counts.npy"
        if not sc_path.exists():
            np.save(sc_path, D.vocab_sense_counts(tok))
        senses = np.load(sc_path)[types_meta["type_id"].to_numpy()]
        t0 = time.time()
        res = summarise(cfg, senses)
        C.write_json(sp, res)
        rs = res["sanity_random_phi"][f"trained/{cfg.primary}"]["median_phi_random"]
        C.log(f"e2 summary in {time.time() - t0:.1f}s: H3 {res['H3']['verdict']}; "
              f"random-subspace phi (trained/{cfg.primary}) median {rs['estimate']:.3f} [{rs['lo']:.3f}, {rs['hi']:.3f}]")

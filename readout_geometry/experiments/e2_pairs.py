"""Stage ``e2_pairs``: local paired H3 (follow-up part B).

The type-level E2 statistic phi_S compares the mean-Fisher visible subspace of a type with the
type's covariance. Here the question is asked locally, on pairs of positions of the same type.

Positions. For every type S of the ``types`` set, ``m`` (default 64) of its rows are drawn with
``numpy.random.default_rng(subseed(seed, "e2_pairs", type_id))`` (model-independent, so all models
that share the position sets use identical positions) and split into half A (first m/2) and half
B (last m/2). Within each half, consecutive rows form m/4 disjoint pairs (i, j).

Per position: the Fisher F(h) in hidden space (exact full-vocabulary F_h, or the top-K factor for
``fisher_mode="topk"``), its eigendecomposition, and the visible subspace U_t(h) (top r_t
eigenvectors, r_t = visible rank at threshold t in 0.9 / 0.95 / 0.99, as in E1/E2).

Per pair (i, j) of type S with Δh = h_i - h_j:

* ``own``:  v = ||P Δh||² / ||Δh||², P the orthogonal projector on span(U_t(h_i)) + span(U_t(h_j)),
  k = dim of that span, enrichment e = v / (k/d) (k/d is the expectation of v for a Haar-random
  k-dimensional subspace);
* ``oh`` (other half, out-of-sample within the type): the same Δh, the projector of the pair with the
  same index in the OTHER half of S (built from U(h_k) + U(h_l) of two different positions of S); its
  own k;
* ``mis`` (mismatched type): the same Δh, the projector of the pair with the same index and half of
  another type σ(S); its own k;
* threshold-free: tf = (Δh^T F̄ Δh / ||Δh||²) / (tr F̄ / d), F̄ = (F(h_i) + F(h_j)) / 2 from the own
  pair, the other-half pair, or the mismatched-type pair;
* symmetric KL (p_i || p_j) + (p_j || p_i), H(p_i), H(p_j).

Reference pairs ("different-type pairs", the analogue of Cov_all): the first position of pair q of
S with the second position of pair q of a third type τ(S); same statistics with their own projector.

σ and τ: the types are put in a random order (model-independent seed) and cut into blocks of
``block_types``; within a block of n types, σ maps the b-th type to type b+1 and τ to type b+2
(mod n), so both are derangements and σ(S) ≠ τ(S) (n >= 3). Blocks keep memory bounded: the
eigenvectors of one block are held in RAM, never written.

Outputs (``<out>/e2_pairs/``): ``<variant>_<cond>_pairs.parquet`` (one row per same-type pair),
``..._ref.parquet`` (one row per reference pair), ``..._pos.parquet`` (per position: H, tr F, r_t),
``summary.json``. Only statistics are stored.
"""
from __future__ import annotations

import dataclasses
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .. import fisher as fz
from .. import subspace as ss
from ..cache import PositionStore
from . import common as C
from .extract import load_positions

THS = (0.9, 0.95, 0.99)


def _tk(t: float) -> str:
    return f"{int(round(t * 100))}"


# --------------------------------------------------------------------------------------------
# pure pieces (unit-tested)


def eigh_desc(F: torch.Tensor, n_workers: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigendecomposition of symmetric (N, d, d) matrices in float64 on CPU (threaded).
    Returns (lam (N, d) descending, clamped >= 0, float64; V (N, d, d) eigenvectors as ROWS, float32)."""
    F = F.detach().cpu().to(torch.float64)
    F = 0.5 * (F + F.mT)
    chunks = F.chunk(max(1, min(len(F), 2 * n_workers)))

    def f(c):
        ev, Q = torch.linalg.eigh(c)
        return ev.flip(-1).clamp_min(0), Q.flip(-1).mT.float().contiguous()
    res = list(fz._pool(n_workers).map(f, chunks)) if len(chunks) > 1 else [f(c) for c in chunks]
    return torch.cat([r[0] for r in res]), torch.cat([r[1] for r in res])


def padded_subspaces(V: torch.Tensor, r: torch.Tensor, R: int | None = None) -> torch.Tensor:
    """Rows ``V[n, :r[n]]`` of (N, D, d) eigenvector stacks, zero-padded to R rows: (N, R, d)."""
    R = int(r.max()) if R is None else R
    R = max(R, 1)
    out = V[:, :R].clone()
    mask = torch.arange(R).unsqueeze(0) < r.unsqueeze(1)
    return out * mask.unsqueeze(-1).to(out.dtype)


def sum_span_fraction(V1: torch.Tensor, V2: torch.Tensor, D: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """For each n: v = ||P_n D_n||² / ||D_n||² with P_n the projector on span(V1_n) + span(V2_n)
    (rows; zero rows are padding), and k = dim of the sum. (N, R1, d), (N, R2, d), (N, d)."""
    sq, k = C.sumspace_sqnorm(V1, V2, D.unsqueeze(1))
    nn = D.double().square().sum(-1)
    return (sq[:, 0] / nn).numpy(), k.numpy()


def quad_ratio(lam: torch.Tensor, V: torch.Tensor, D: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Δ^T F Δ / ||Δ||² and tr F for F = V^T diag(lam) V given per row: lam (N, R), V (N, R, d)
    rows (the nonzero spectrum must be covered), D (N, d)."""
    proj = torch.einsum("nrd,nd->nr", V.double(), D.double())
    q = (lam.double() * proj.square()).sum(-1) / D.double().square().sum(-1)
    return q.numpy(), lam.double().sum(-1).numpy()


def pair_layout(n_types: int, m: int) -> dict:
    """Index layout of one block of ``n_types`` types with ``m`` positions each (local row
    t*m + c). Returns arrays over the block's same-type pairs (n_types * m/2 of them): ``i``, ``j``
    (rows of the pair), ``oh`` (pair index of the other-half partner), ``mis`` (pair index of the
    mismatched-type partner: same half and index, type b+1), ``type`` (local type), ``half``, ``q``;
    and over reference pairs: ``ri``, ``rj`` (first position of pair q of type b, second position of
    pair q of type b+2)."""
    if m % 4:
        raise ValueError("m must be a multiple of 4")
    if n_types < 3:
        raise ValueError("need at least 3 types per block")
    hp = m // 4                                    # pairs per half
    P = m // 2                                     # pairs per type
    b = np.repeat(np.arange(n_types), P)
    w = np.tile(np.arange(P), n_types)            # pair index within the type
    half, q = w // hp, w % hp
    i = b * m + half * (m // 2) + 2 * q
    j = i + 1
    pid = b * P + w
    oh = b * P + (1 - half) * hp + q
    mis = ((b + 1) % n_types) * P + w
    tau = (b + 2) % n_types
    ri = i
    rj = tau * m + half * (m // 2) + 2 * q + 1
    assert np.array_equal(pid, np.arange(n_types * P))
    return {"i": i, "j": j, "oh": oh, "mis": mis, "type": b, "half": half, "q": q, "ri": ri, "rj": rj}


def choose_rows(groups: list[np.ndarray], type_ids: np.ndarray, m: int, seed: int) -> np.ndarray:
    """(T, m) row indices: for type k, m of its rows drawn without replacement with a generator
    seeded by (seed, "e2_pairs", type_id) (model-independent)."""
    out = np.empty((len(groups), m), dtype=np.int64)
    for k, (g, t) in enumerate(zip(groups, type_ids)):
        rng = C.np_rng(seed, "e2_pairs", int(t))
        out[k] = rng.choice(np.sort(g), m, replace=False)
    return out


def blocks_of(T: int, block_types: int, seed: int) -> list[np.ndarray]:
    """Random order of the T types cut into blocks of ``block_types`` (the remainder joins the last
    block; every block has >= 3 types)."""
    order = C.np_rng(seed, "e2_pairs_blocks").permutation(T)
    nb = max(1, T // block_types)
    cuts = [order[k * block_types:(k + 1) * block_types] for k in range(nb - 1)]
    cuts.append(order[(nb - 1) * block_types:])
    return cuts


# --------------------------------------------------------------------------------------------
# per-position Fisher eigendecompositions


@torch.no_grad()
def position_spectra(cfg, rm, H: torch.Tensor, ef=None) -> dict:
    """Per row of H (n, d): lam (n, R) float64, V (n, R, d) float32 rows, entropy (n,), r (n, 3)."""
    lams, Vs, ents = [], [], []
    exact = cfg.fisher_mode == "exact"
    bs = cfg.exact_batch if exact else cfg.fisher_chunk
    for a in range(0, len(H), bs):
        h = H[a:a + bs].to(rm.device, torch.float32)
        if exact:
            logp = torch.log_softmax(rm.logits(h), -1)
            ents.append(fz.entropy_from_logprobs(logp).cpu().double())
            p = logp.exp()
            del logp
            Fg = ef.fg(p)
            del p
            Fh = fz.pullback_matrix(Fg, rm.head.head_u(h), rm.head)
            del Fg
            lam, V = eigh_desc(Fh)
            del Fh
        else:
            f = fz.fisher_factors(rm, h, K=cfg.K, space="h")
            ents.append(f["entropy"].cpu().double())
            sp = fz.spectrum(f["M"])
            lam, V = sp.lam.double(), sp.V
            del f
        lams.append(lam)
        Vs.append(V)
    lam = torch.cat(lams)
    r = torch.stack([fz.visible_rank(lam, t) for t in THS], 1)
    return {"lam": lam, "V": torch.cat(Vs), "entropy": torch.cat(ents).numpy(), "r": r}


@torch.no_grad()
def sym_kl(rm, Ha: torch.Tensor, Hb: torch.Tensor, batch: int = 256) -> np.ndarray:
    """KL(p_a || p_b) + KL(p_b || p_a) per row (nats), full vocabulary."""
    out = []
    for a in range(0, len(Ha), batch):
        la = torch.log_softmax(rm.logits(Ha[a:a + batch].to(rm.device, torch.float32)), -1)
        lb = torch.log_softmax(rm.logits(Hb[a:a + batch].to(rm.device, torch.float32)), -1)
        out.append(((la.exp() - lb.exp()) * (la - lb)).sum(-1).clamp_min(0).cpu().double().numpy())
        del la, lb
    return np.concatenate(out)


def _vis_stats(spec, P1a, P1b, D, chunk: int = 128) -> dict:
    """v, k per threshold for projectors span(U(P1a)) + span(U(P1b)) applied to D (rows)."""
    out = {}
    for ti, t in enumerate(THS):
        vv, kk = [], []
        for a in range(0, len(D), chunk):
            ia, ib = P1a[a:a + chunk], P1b[a:a + chunk]
            ra, rb = spec["r"][ia, ti], spec["r"][ib, ti]
            # the larger subspace goes first: the eigenproblem is solved in the smaller one
            swap = (rb > ra)
            i1 = np.where(swap.numpy(), ib, ia)
            i2 = np.where(swap.numpy(), ia, ib)
            r1, r2 = spec["r"][i1, ti], spec["r"][i2, ti]
            V1 = padded_subspaces(spec["V"][i1], r1)
            V2 = padded_subspaces(spec["V"][i2], r2)
            v, k = sum_span_fraction(V1, V2, D[a:a + chunk])
            vv.append(v)
            kk.append(k)
        out[_tk(t)] = (np.concatenate(vv), np.concatenate(kk))
    return out


def _tf(spec, P1a, P1b, D, chunk: int = 128) -> np.ndarray:
    qa, ta, qb, tb = [], [], [], []
    for a in range(0, len(D), chunk):
        x, y = quad_ratio(spec["lam"][P1a[a:a + chunk]], spec["V"][P1a[a:a + chunk]], D[a:a + chunk])
        qa.append(x)
        ta.append(y)
        x, y = quad_ratio(spec["lam"][P1b[a:a + chunk]], spec["V"][P1b[a:a + chunk]], D[a:a + chunk])
        qb.append(x)
        tb.append(y)
    qa, ta, qb, tb = (np.concatenate(z) for z in (qa, ta, qb, tb))
    d = D.shape[1]
    den = (ta + tb) / 2 / d
    return np.where(den > 0, (qa + qb) / 2 / np.where(den > 0, den, 1), np.nan)


def random_check(spec, P1a, P1b, D, d: int, n_pairs: int = 64, n_draws: int = 10, seed: int = 0) -> dict:
    """Numerical check of E[v] = k/d for Haar-random k-subspaces (k from the own pairs, 0.95)."""
    gen = torch.Generator().manual_seed(seed)
    _, k = _vis_stats(spec, P1a[:n_pairs], P1b[:n_pairs], D[:n_pairs])["95"]
    ratios = []
    for n in range(min(n_pairs, len(k))):
        if k[n] == 0:
            continue
        for _ in range(n_draws):
            R = ss.random_subspace(int(k[n]), d, generator=gen, dtype=torch.float64)
            x = D[n].double()
            ratios.append(float((R @ x).square().sum() / x.square().sum()) / (k[n] / d))
    return {"mean_v_over_k_d": float(np.mean(ratios)), "sd": float(np.std(ratios)),
            "n": len(ratios), "n_pairs": int(min(n_pairs, len(k))), "n_draws": n_draws}


# --------------------------------------------------------------------------------------------
# one model / variant / condition


def process(cfg, rm, variant: str, cond: str, types_meta, tpos, m: int, block_types: int, odir: Path) -> None:
    import pandas as pd
    fp, fr, fpos = (odir / f"{variant}_{cond}_{x}.parquet" for x in ("pairs", "ref", "pos"))
    if fp.exists() and fr.exists() and fpos.exists():
        C.log(f"e2_pairs {variant}/{cond}: done, skipping")
        return
    t0 = time.time()
    H = torch.from_numpy(PositionStore.open(C.store_path(cfg, variant, "types", cond)).get("h"))
    d = H.shape[1]
    type_ids = types_meta["type_id"].to_numpy()
    T = len(type_ids)
    order = np.argsort(tpos.orig_id, kind="stable")
    st_ = np.searchsorted(tpos.orig_id[order], type_ids, "left")
    en_ = np.searchsorted(tpos.orig_id[order], type_ids, "right")
    groups = [order[a:b] for a, b in zip(st_, en_)]
    rows = choose_rows(groups, type_ids, m, cfg.seed)            # (T, m)
    blocks = blocks_of(T, block_types, cfg.seed)
    ef = fz.ExactFisher(rm.W, k_head=cfg.exact_k_head) if cfg.fisher_mode == "exact" else None
    pdir = odir / "parts" / f"{variant}_{cond}"
    pdir.mkdir(parents=True, exist_ok=True)
    done = sum(len(b) for k, b in enumerate(blocks) if (pdir / f"{k:04d}.npz").exists())
    prog = C.Progress(T, f"e2_pairs {variant}/{cond} types", done=done)
    rcheck = None
    for bk, blk in enumerate(blocks):
        f = pdir / f"{bk:04d}.npz"
        if f.exists():
            continue
        nt = len(blk)
        brow = rows[blk].reshape(-1)                              # (nt*m,) rows of H
        spec = position_spectra(cfg, rm, H[brow], ef)
        L = pair_layout(nt, m)
        Hb = H[brow].float()
        i, j = L["i"], L["j"]
        D = Hb[i] - Hb[j]
        own = _vis_stats(spec, i, j, D)
        oh = _vis_stats(spec, i[L["oh"]], j[L["oh"]], D)
        mis = _vis_stats(spec, i[L["mis"]], j[L["mis"]], D)
        tf_own, tf_oh = _tf(spec, i, j, D), _tf(spec, i[L["oh"]], j[L["oh"]], D)
        tf_mis = _tf(spec, i[L["mis"]], j[L["mis"]], D)
        Dr = Hb[L["ri"]] - Hb[L["rj"]]
        ref = _vis_stats(spec, L["ri"], L["rj"], Dr)
        tf_ref = _tf(spec, L["ri"], L["rj"], Dr)
        skl = sym_kl(rm, Hb[i], Hb[j])
        skl_r = sym_kl(rm, Hb[L["ri"]], Hb[L["rj"]])
        if rcheck is None and bk == 0:
            rcheck = random_check(spec, i, j, D, d, seed=C.subseed(cfg.seed, "e2_pairs_rand"))
        ent = spec["entropy"]
        rec = {"type_idx": blk[L["type"]], "half": L["half"], "q": L["q"],
               "H_i": ent[i], "H_j": ent[j], "skl": skl, "dh2": D.double().square().sum(-1).numpy(),
               "tf_own": tf_own, "tf_oh": tf_oh, "tf_mis": tf_mis,
               "r_type_idx": blk[L["type"]], "r_partner_idx": blk[(L["type"] + 2) % nt],
               "r_H_i": ent[L["ri"]], "r_H_j": ent[L["rj"]], "r_skl": skl_r, "r_tf": tf_ref,
               "r_dh2": Dr.double().square().sum(-1).numpy(),
               "p_type_idx": np.repeat(blk, m), "p_row": brow, "p_H": ent,
               "p_trF": spec["lam"].sum(-1).numpy(), "p_r": spec["r"].numpy()}
        for t in THS:
            s = _tk(t)
            for name, dd in (("own", own), ("oh", oh), ("mis", mis)):
                rec[f"v_{name}_{s}"], rec[f"k_{name}_{s}"] = dd[s]
            rec[f"r_v_{s}"], rec[f"r_k_{s}"] = ref[s]
        if bk == 0:
            rec["rcheck"] = np.array([rcheck["mean_v_over_k_d"], rcheck["sd"], rcheck["n"]])
        C.save_npz(f, **rec)
        del spec, Hb, D, Dr
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        prog.update(nt)
    # ---- assemble
    parts = [np.load(pdir / f"{k:04d}.npz") for k in range(len(blocks))]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files if k != "rcheck"}
    rc = parts[0]["rcheck"]
    pairs = pd.DataFrame({k: v for k, v in cat.items() if not k.startswith(("r_", "p_"))})
    ref = pd.DataFrame({k[2:]: v for k, v in cat.items() if k.startswith("r_")})
    pos = pd.DataFrame({"type_idx": cat["p_type_idx"], "row": cat["p_row"], "H": cat["p_H"], "trF": cat["p_trF"],
                        **{f"r_{_tk(t)}": cat["p_r"][:, k] for k, t in enumerate(THS)}})
    for df in (pairs, ref, pos):
        df["type_id"] = type_ids[df["type_idx"].to_numpy()]
    meta = {"d": int(d), "m": int(m), "block_types": int(block_types), "n_types": int(T),
            "fisher": cfg.fisher_label, "random_subspace_check": {"mean_v_over_k_d": float(rc[0]), "sd": float(rc[1]),
                                                                  "n": int(rc[2])},
            "seconds": time.time() - t0}
    C.write_parquet(fp, pairs)
    C.write_parquet(fr, ref)
    C.write_parquet(fpos, pos)
    C.write_json(odir / f"{variant}_{cond}_meta.json", meta)
    shutil.rmtree(pdir)
    C.log(f"e2_pairs {variant}/{cond}: {len(pairs)} pairs, {len(ref)} reference pairs, {time.time() - t0:.1f}s; "
          f"random-subspace check E[v]/(k/d) = {rc[0]:.3f}")


# --------------------------------------------------------------------------------------------
# summaries


def _per_type_median(df, col, key="type_idx"):
    g = df[[key, col]].replace([np.inf, -np.inf], np.nan).dropna().groupby(key)[col].median()
    return g


def ratio_of_medians_ci(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> dict:
    """median(a) / median(b) for per-type values a, b (same types, same order), bootstrap over types."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) == 0:
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    wa, wb = C.WeightedMedian(a), C.WeightedMedian(b)
    boot = np.array([wa(w) / wb(w) for w in C.boot_weights(len(a), n_boot, seed)])
    out = C.ci_from_replicates(boot, float(np.median(a) / np.median(b)))
    out["n"] = int(len(a))
    return out


def summarise_one(pairs, ref, pos, d: int, n_boot: int, seed: int, key) -> dict:
    res = {"n_types": int(pairs["type_idx"].nunique()), "n_pairs": int(len(pairs)), "n_ref_pairs": int(len(ref)),
           "n_positions": int(len(pos)), "d": d,
           "H_pos_median": float(np.median(pos["H"])), "trF_pos_median": float(np.median(pos["trF"])),
           "skl_median": float(np.median(pairs["skl"])), "skl_ref_median": float(np.median(ref["skl"])),
           "thresholds": {}}

    def mci(series, *k):
        return C.strip_boot(C.median_ci(series.to_numpy(), n_boot, seed=C.subseed(seed, "e2p", *key, *k)))
    for t in THS:
        s = _tk(t)
        P = pairs.copy()
        tb = {}
        for name in ("own", "oh", "mis"):
            P[f"kd_{name}"] = P[f"k_{name}_{s}"] / d
            P[f"e_{name}"] = P[f"v_{name}_{s}"] / P[f"kd_{name}"].where(P[f"kd_{name}"] > 0)
        P["d_own_oh"] = P["e_own"] - P["e_oh"]
        P["d_own_mis"] = P["e_own"] - P["e_mis"]
        R = ref.copy()
        R["kd"] = R[f"k_{s}"] / d
        R["e"] = R[f"v_{s}"] / R["kd"].where(R["kd"] > 0)
        for col, lab in (("v_own_" + s, "v_own"), ("v_oh_" + s, "v_oh"), ("v_mis_" + s, "v_mis"),
                         ("kd_own", "kd_own"), ("kd_oh", "kd_oh"), ("kd_mis", "kd_mis"),
                         ("e_own", "e_own"), ("e_oh", "e_oh"), ("e_mis", "e_mis"),
                         ("d_own_oh", "e_own_minus_oh"), ("d_own_mis", "e_own_minus_mis")):
            tb[lab] = mci(_per_type_median(P, col), s, lab)
        R_ = R.rename(columns={"type_idx": "type_idx"})
        for col, lab in ((f"v_{s}", "ref_v"), ("kd", "ref_kd"), ("e", "ref_e")):
            tb[lab] = mci(_per_type_median(R_, col), s, lab)
        a = _per_type_median(P, "e_own")
        b = _per_type_median(R_, "e").reindex(a.index)
        tb["local_phi"] = ratio_of_medians_ci(a.to_numpy(), b.to_numpy(), n_boot, C.subseed(seed, "lphi", *key, s))
        tb["saturation"] = {"frac_pairs_k_eq_d_own": float((P[f"k_own_{s}"] >= d).mean()),
                            "frac_pairs_k_ge_0.9d_own": float((P[f"k_own_{s}"] >= 0.9 * d).mean()),
                            "frac_ref_k_eq_d": float((R[f"k_{s}"] >= d).mean()),
                            "r_pos_median": float(np.median(pos[f"r_{s}"]))}
        res["thresholds"][s] = tb
    tf = {}
    for name in ("own", "oh", "mis"):
        tf[f"tf_{name}"] = mci(_per_type_median(pairs, f"tf_{name}"), "tf", name)
    P = pairs.assign(d_oh=pairs["tf_own"] - pairs["tf_oh"], d_mis=pairs["tf_own"] - pairs["tf_mis"])
    tf["tf_own_minus_oh"] = mci(_per_type_median(P, "d_oh"), "tf", "doh")
    tf["tf_own_minus_mis"] = mci(_per_type_median(P, "d_mis"), "tf", "dmis")
    tf["ref_tf"] = mci(_per_type_median(ref, "tf"), "tf", "ref")
    a = _per_type_median(pairs, "tf_own")
    b = _per_type_median(ref, "tf").reindex(a.index)
    tf["local_phi_tf"] = ratio_of_medians_ci(a.to_numpy(), b.to_numpy(), n_boot, C.subseed(seed, "lphitf", *key))
    res["threshold_free"] = tf
    return res


def summarise(odir: Path, runs: list[tuple[str, str]], n_boot: int, seed: int) -> dict:
    import pandas as pd
    out = {"per": {}}
    for v, c in runs:
        meta = C.read_json(odir / f"{v}_{c}_meta.json")
        pairs = pd.read_parquet(odir / f"{v}_{c}_pairs.parquet")
        ref = pd.read_parquet(odir / f"{v}_{c}_ref.parquet")
        pos = pd.read_parquet(odir / f"{v}_{c}_pos.parquet")
        blk = summarise_one(pairs, ref, pos, meta["d"], n_boot, seed, (v, c))
        blk["meta"] = meta
        out["per"][f"{v}/{c}"] = blk
    return out


# --------------------------------------------------------------------------------------------
# drivers


def run_model(cfg: C.Config, runs: list[tuple[str, str]], m: int = 64, block_types: int = 24,
              odir: Path | None = None) -> None:
    import pandas as pd
    odir = Path(odir) if odir is not None else cfg.out / "e2_pairs"
    odir.mkdir(parents=True, exist_ok=True)
    with C.StageTimer(cfg, "e2_pairs"):
        types_meta = pd.read_parquet(cfg.pdir / "types_meta.parquet")
        tpos, _ = load_positions(cfg.pdir / "types.npz")
        m = min(m, int(types_meta["n_sampled"].min()) // 4 * 4)
        for v in dict.fromkeys(x[0] for x in runs):
            todo = [c for vv, c in runs if vv == v and not (odir / f"{v}_{c}_pairs.parquet").exists()]
            if not todo:
                continue
            rm = C.load_variant(cfg, v)
            for c in todo:
                t0 = time.time()
                process(cfg, rm, v, c, types_meta, tpos, m, block_types, odir)
                tt = C.read_json(odir / "timings.json") if (odir / "timings.json").exists() else {}
                tt[f"{v}/{c}"] = {"seconds": round(time.time() - t0, 1), "n_positions": int(len(types_meta) * m)}
                C.write_json(odir / "timings.json", tt)
            del rm
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        C.write_json(odir / "summary.json", summarise(odir, runs, cfg.n_boot, cfg.seed))


def ettin_runs(model: str) -> list[tuple[str, str]]:
    spec = C.ETTIN_MODELS[model]
    runs = [("trained", c) for c in spec["conditions"]]
    if spec["init"]:
        runs.append(("init", spec["conditions"][0]))
    return runs


def run_all(models, size="17m", smoke=False, out=None, device=None, with_bert=True) -> None:
    for mname in models:
        cfg = C.get_ettin_config(mname, size, smoke, out)
        cfg.device = device
        C.log(f"##### {cfg.model_name}: e2_pairs")
        run_model(cfg, ettin_runs(mname))
    if with_bert and not smoke:
        from ..run_followup import m1_recheck_config
        cfg = dataclasses.replace(m1_recheck_config(), device=device)
        C.log(f"##### {cfg.model_name}: e2_pairs (top-K, K = {cfg.K})")
        run_model(cfg, [("trained", "masked"), ("trained", "visible")], block_types=6)

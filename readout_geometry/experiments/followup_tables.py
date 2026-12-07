"""Follow-up parts C (entropy-binned tables) and D (H2 by trace), from stored outputs only.

C. Fixed absolute entropy bins (nats) ``followup.H_EDGES`` shared by all models:

* E1, per position of the ``uniform`` set: n, median PR(F_h), median r95(F_h), median PR / exp H,
  median log(PR / PR_perm), median log(PR / PR_perm_freq) (positions with an invalid Fisher or
  control excluded, as in E1);
* E2, per type: phi_S (0.95) with types binned by the type's mean H(p) (``followup.H_EDGES_TYPES``):
  n types, median phi_S, median phi_mismatched, median phi - mismatched;
* e2_pairs, per pair: pairs binned by (H(p_i) + H(p_j)) / 2: median enrichment e (0.95; own,
  other-half, mismatched type), threshold-free enrichment (own, other-half, mismatched), and the
  reference (different-type) pairs binned the same way; "local phi" per bin = median e(same type) /
  median e(reference).

D. H2 by trace: per position log(tr F / tr F_control) for F_h and F_g against the uniform permuted
codebook (``perm``) and the frequency-matched one (``perm_freq``), median over positions with a
95% bootstrap CI clustered by sentence (E1 stores tr of both controls for every position). No such
statistic existed for BERT M1 (neither in the code nor in ``runs/rg/m1``); it is computed here from
the M1 E1 parquet files (top-K, K = 256) with the same definition.

Output: ``<root>/followup/tables.json``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import common as C
from .followup import H_EDGES, H_EDGES_TYPES, bin_index, bin_labels

BERT_M1 = Path("runs/rg/m1")
BERT_PAIRS = Path("runs/rg/m1_recheck/e2_pairs")


def _med(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def e1_binned(df, edges=H_EDGES, space: str = "h") -> list[dict]:
    pr = df[f"pr_{space}"].to_numpy()
    valid = (df[f"tr_{space}"] > 0).to_numpy() & (pr > 0)
    H = df["entropy"].to_numpy()
    b = bin_index(H, edges)
    lr = {}
    for ctrl in ("perm", "pf"):
        prc = df[f"pr_{ctrl}_{space}"].to_numpy()
        ok = valid & (prc > 0) & np.isfinite(prc)
        lr[ctrl] = np.where(ok, np.log(np.where(ok, pr, 1) / np.where(ok, prc, 1)), np.nan)
    r95 = df[f"r95_{space}"].to_numpy().astype(float)
    rows = []
    for k, lab in enumerate(bin_labels(edges)):
        m = (b == k) & valid
        rows.append({"bin": lab, "n": int(m.sum()), "H_median": _med(H[m]), "pr": _med(pr[m]), "r95": _med(r95[m]),
                     "pr_over_expH": _med(pr[m] / np.exp(H[m])), "log_pr_perm": _med(lr["perm"][m]),
                     "log_pr_pf": _med(lr["pf"][m])})
    return rows


def e2_binned(df, edges=H_EDGES_TYPES, s: str = "95") -> list[dict]:
    b = bin_index(df["mean_H"].to_numpy(), edges)
    phi, mis = df[f"phi_{s}"].to_numpy(), df[f"phi_mis_{s}"].to_numpy()
    rows = []
    for k, lab in enumerate(bin_labels(edges)):
        m = b == k
        rows.append({"bin": lab, "n_types": int(m.sum()), "phi": _med(phi[m]), "phi_mis": _med(mis[m]),
                     "phi_minus_mis": _med(phi[m] - mis[m]), "r": _med(df[f"r_{s}"].to_numpy()[m].astype(float))})
    return rows


def pairs_binned(pairs, ref, d: int, edges=H_EDGES, s: str = "95") -> list[dict]:
    hb = bin_index(((pairs["H_i"] + pairs["H_j"]) / 2).to_numpy(), edges)
    rb = bin_index(((ref["H_i"] + ref["H_j"]) / 2).to_numpy(), edges)
    e = {n: pairs[f"v_{n}_{s}"].to_numpy() / (pairs[f"k_{n}_{s}"].to_numpy() / d) for n in ("own", "oh", "mis")}
    er = ref[f"v_{s}"].to_numpy() / (ref[f"k_{s}"].to_numpy() / d)
    rows = []
    for k, lab in enumerate(bin_labels(edges)):
        m, mr = hb == k, rb == k
        row = {"bin": lab, "n_pairs": int(m.sum()), "n_ref": int(mr.sum()),
               "kd_own": _med(pairs[f"k_own_{s}"].to_numpy()[m] / d)}
        for n in ("own", "oh", "mis"):
            row[f"e_{n}"] = _med(e[n][m])
            row[f"tf_{n}"] = _med(pairs[f"tf_{n}"].to_numpy()[m])
        row["ref_e"], row["ref_tf"] = _med(er[mr]), _med(ref["tf"].to_numpy()[mr])
        row["local_phi"] = row["e_own"] / row["ref_e"] if row["ref_e"] and np.isfinite(row["ref_e"]) else float("nan")
        row["local_phi_tf"] = row["tf_own"] / row["ref_tf"] if row["ref_tf"] and np.isfinite(row["ref_tf"]) else float("nan")
        rows.append(row)
    return rows


def trace_h2(df, n_boot: int, seed: int, key) -> dict:
    g = df["sent_id"].to_numpy()
    out = {}
    for s in ("h", "g"):
        tr = df[f"tr_{s}"].to_numpy()
        for ctrl in ("perm", "pf"):
            tc = df[f"tr_{ctrl}_{s}"].to_numpy()
            ok = (tr > 0) & (tc > 0) & np.isfinite(tr) & np.isfinite(tc)
            lr = np.where(ok, np.log(np.where(ok, tr, 1) / np.where(ok, tc, 1)), np.nan)
            ci = C.median_ci(lr, n_boot, seed=C.subseed(seed, "trh2", *key, s, ctrl), groups=g)
            ci = C.strip_boot(ci)
            ci["n_excluded_invalid"] = int((~ok).sum())
            ci["frac_positive"] = float(np.mean(lr[ok] > 0)) if ok.any() else float("nan")
            ci["tr_median"] = _med(tr[ok])
            ci["tr_ctrl_median"] = _med(tc[ok])
            out[f"{s}/{ctrl}"] = ci
    return out


def _sources(models, root: Path) -> dict:
    """name -> {"e1": dir, "e2": dir, "pairs": dir, "runs_e1": [(v, c)], "d": d}"""
    src = {}
    for m in models:
        cfgj = C.read_json(root / m / "config.json")
        variants = cfgj["variants"]
        conds = cfgj["conditions"]
        src[m] = {"dir": root / m, "runs": [(v, c) for v in variants for c in conds], "pairs": root / m / "e2_pairs"}
    if (BERT_M1 / "e1" / "summary.json").exists():
        src["bert-base-uncased"] = {"dir": BERT_M1, "runs": [(v, c) for v in ("trained", "init") for c in ("masked", "visible")],
                                    "pairs": BERT_PAIRS}
    return src


def run(models, root: Path, n_boot: int = 2000, seed: int = 0) -> dict:
    import pandas as pd
    res = {"H_edges": list(H_EDGES), "H_edges_types": list(H_EDGES_TYPES), "e1_binned": {}, "e2_binned": {},
           "pairs_binned": {}, "trace_h2": {}}
    for name, s in _sources(models, Path(root)).items():
        for v, c in s["runs"]:
            key = f"{name}/{v}/{c}"
            f1 = s["dir"] / "e1" / f"{v}_{c}.parquet"
            if f1.exists():
                df = pd.read_parquet(f1)
                res["e1_binned"][key] = e1_binned(df)
                res["trace_h2"][key] = trace_h2(df, n_boot, seed, (name, v, c))
                C.log(f"tables {key}: e1 bins and trace H2 done")
            f2 = s["dir"] / "e2" / f"{v}_{c}.parquet"
            if f2.exists():
                res["e2_binned"][key] = e2_binned(pd.read_parquet(f2))
            fp = s["pairs"] / f"{v}_{c}_pairs.parquet"
            if fp.exists():
                meta = C.read_json(s["pairs"] / f"{v}_{c}_meta.json")
                res["pairs_binned"][key] = pairs_binned(pd.read_parquet(fp), pd.read_parquet(s["pairs"] / f"{v}_{c}_ref.parquet"),
                                                        meta["d"])
    from .e2_pairs import ettin_runs
    from .followup import radial_probe
    res["radial_probe"] = {}
    for m in models:
        cfg = C.get_ettin_config(m, out=Path(root))
        for v, c in ettin_runs(m):
            res["radial_probe"][f"{m}/{v}/{c}"] = radial_probe(cfg, v, c)
    C.write_json(Path(root) / "followup" / "tables.json", res)
    C.log(f"tables -> {Path(root) / 'followup' / 'tables.json'}")
    return res

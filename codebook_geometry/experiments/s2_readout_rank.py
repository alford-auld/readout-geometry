"""S2 (milestone M2): what the output reads from the encoder (spec sections 2.2, 2.3, 5 S2, 6 H2, 7).

H2: "The output uses a low-rank part of each encoder state; the unused part is structured";
falsified if the accumulated Fisher has effective rank comparable to d, or its spectrum matches a
random-init control.

Phases (separate so the long extraction can run in the background and be analysed later)::

    # main extraction (resumable; one progress line per sentence)
    .venv/bin/python -m codebook_geometry.experiments.s2_readout_rank --phase extract \
        --n-sentences 300 --task paraphrase_reword --K 128 [--time-budget 3600] [--device mps]
    # per-layer pull-back subset (layers = input of encoder block l; same greedy outputs)
    ... --phase extract --n-sentences 40 --layers 0,6,11 --n-sentences-layers 40
    # random-init control (teacher-forced on the TRAINED model's greedy output, so same steps)
    ... --phase extract --random-init --n-sentences 24
    # K sweep (K = 64, 256; K = 128 from the main cache; same outputs)
    ... --phase extract --k-sweep --n-sentences-ksweep 10
    # analysis (reads caches only; writes runs/cg/s2/*.json and report/cg/S2-results-tables.md)
    ... --phase analyse

All Fisher caches go through :mod:`codebook_geometry.extract` (shared with S3):
``<cache>/<model>/<task>/<H|Lxx>/s<idx>.npz`` with ``idx`` the index in
``tasks.load_sentences(n, seed=0)`` (prefix-stable, so a later larger ``--n-sentences`` resumes).

Definitions used in the analysis (see the report for the rationale)
------------------------------------------------------------------
* Rank ceiling: rank F_j <= min(T (K - 1), d) (each step's top-K head covariance has rank <= K-1).
  With K = 128, d = 768 the ceiling is d once T >= 7; positions of sentences with a lower ceiling
  are counted and reported.
* "Visible at all": r99.9 (eigenvalues carrying 99.9% of tr F) and the numerical rank
  nrank = #{lam_i > 1e-6 lam_1}, reported as fractions of d and of the ceiling.
* Isotropic null: same number of factor rows with the same norms, directions uniform on the
  sphere (simulated; analytic PR).
* "Structured" (D): (i) the share of a centred encoder state's variance that lies in the local
  visible subspace vs the random-subspace expectation r/d (mean and PCA from the OTHER half of
  the sentences, split by sentence); (ii) overlap of the local visible subspace with the top-k
  PCA subspace of encoder states and with the massive-activation (outlier) coordinates, vs random;
  (iii) principal-angle similarity of visible subspaces across positions in a sentence and across
  sentences for the same token id, vs the Haar baseline.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path

import numpy as np

from .. import extract as ex

REPO_ROOT = Path(__file__).resolve().parents[2]
GROWTH_STEPS = (1, 2, 4, 8, 16, 32)
PTYPES = {0: "sentence", 1: "prefix", 2: "eos"}
NRANK_TOL = 1e-6
SPEC_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 400)

def _show_path(p) -> str:
    """Path as printed in reports: relative to the repository root, never absolute."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(Path(__file__).resolve().parents[2]))
    except ValueError:
        return p.name



def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=default, allow_nan=True))
    tmp.replace(path)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def skey(i: int) -> str:
    return f"s{i:04d}"


# ============================================================================================
# extraction
# ============================================================================================


class Budget:
    def __init__(self, seconds):
        self.t0, self.s = time.time(), seconds

    def over(self) -> bool:
        return self.s is not None and time.time() - self.t0 > self.s


def _candidates(cm, sentences, task: str, max_src_tokens: int | None):
    from ..tasks import format_prompt

    out = []
    for i, s in enumerate(sentences):
        n = len(cm.tokenizer(format_prompt(task, s))["input_ids"])
        if max_src_tokens is None or n <= max_src_tokens:
            out.append((i, s, n))
    return out


def _progress(tag: str, i: int, sf, dt: float, cached: bool, done: int, total: int) -> None:
    if cached:
        print(f"  [{tag}] {done}/{total} {skey(i)} cached", flush=True)
        return
    print(f"  [{tag}] {done}/{total} {skey(i)} L={sf.L} T={sf.T} {dt:.1f}s "
          f"(fisher {sf.meta.get('seconds', float('nan')):.1f}s, {sf.meta.get('device')}) "
          f"eps={np.mean(sf.eps):.4f} r95med={np.median(sf.ranks[95][sf.sentence_positions]):.0f} "
          f"overlap={sf.overlap:.2f}{' COPY' if sf.exact_copy else ''}", flush=True)


def _one(cm, i, s, a, cache, layer=None, K=None, out_ids=None, growth=False, tag=None):
    K = a.K if K is None else K
    path = ex.cache_path(cache, tag or ex.model_tag(cm), a.task, layer, skey(i))
    before = path.stat().st_mtime if path.exists() else None
    t0 = time.time()
    sf = ex.fisher_for_text(cm, s, task=a.task, key=skey(i), cache_dir=cache, K=K, layer=layer,
                            max_new_tokens=a.max_new_tokens, out_ids=out_ids,
                            growth_steps=GROWTH_STEPS if growth else None, tag=tag)
    cached = before is not None and path.stat().st_mtime == before
    return sf, time.time() - t0, cached


def outliers_file(cm, a, out: Path) -> dict:
    """Massive-activation coordinates (S5's definition, recomputed here; cached in outliers.json)."""
    from ..tasks import format_prompt, load_sentences
    from .s5_pairings import outlier_coords

    path = out / "outliers.json"
    if path.exists():
        return json.loads(path.read_text())
    dev = cm.device
    cm.to("cpu")                      # s5's outlier_coords casts to float64 (not on MPS)
    try:
        oc = outlier_coords(cm, load_sentences(64, seed=1), lambda s: format_prompt(a.task, s), 0.02)
    finally:
        cm.to(dev)
    oc["task"] = a.task
    _json(oc, path)
    log(f"outlier coords {oc['coords']} (share {oc['total_share']:.3f})")
    return oc


def run_extract(a, cm=None, cmr=None) -> None:
    """Extraction phase. ``cm`` / ``cmr``: preloaded trained / random-init models (tests)."""
    import torch

    from ..models import load_t5
    from ..tasks import load_sentences

    out, cache = _abs(a.out), _abs(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    budget = Budget(a.time_budget)
    sentences = load_sentences(a.n_sentences, seed=a.seed)
    if cm is None:
        log(f"loading {a.model} on {a.device or 'default device'}")
        cm = load_t5(a.model, device=a.device, local_files_only=True)
    log(f"device {cm.device}; d={cm.d}")
    cand = _candidates(cm, sentences, a.task, a.max_src_tokens)
    log(f"{len(cand)} of {len(sentences)} prompts within --max-src-tokens={a.max_src_tokens}")
    outliers_file(cm, a, out)
    _json({"args": vars(a), "n_candidates": len(sentences), "n_within_length": len(cand),
           "skipped": [i for i in range(len(sentences)) if i not in {c[0] for c in cand}]},
          out / f"extract_meta_{a.task}.json")
    mode_main = not (a.random_init or a.k_sweep)

    def main_one(i, s, done, total):
        sf, dt, cached = _one(cm, i, s, a, cache, growth=done <= a.n_sentences_growth)
        _progress("H", i, sf, dt, cached, done, total)
        return sf

    if mode_main:
        for n, (i, s, _) in enumerate(cand, 1):
            if budget.over():
                log("time budget reached"); return
            main_one(i, s, n, len(cand))
        layers = [int(x) for x in a.layers.split(",") if x.strip()] if a.layers else []
        sub = cand[: a.n_sentences_layers]
        for lay in layers:
            for n, (i, s, _) in enumerate(sub, 1):
                if budget.over():
                    log("time budget reached"); return
                base = main_one(i, s, n, len(sub))
                sf, dt, cached = _one(cm, i, s, a, cache, layer=lay, out_ids=base.out_ids)
                _progress(f"L{lay:02d}", i, sf, dt, cached, n, len(sub))
    if a.k_sweep:
        sub = cand[: a.n_sentences_ksweep]
        kcache = cache / "ksweep"
        for K in (int(x) for x in a.ksweep_values.split(",")):
            for n, (i, s, _) in enumerate(sub, 1):
                if budget.over():
                    log("time budget reached"); return
                base = main_one(i, s, n, len(sub))
                if K == a.K:
                    continue
                sf, dt, cached = _one(cm, i, s, a, kcache / f"K{K}", K=K, out_ids=base.out_ids)
                _progress(f"K{K}", i, sf, dt, cached, n, len(sub))
    if a.random_init:
        if cmr is None:
            cmr = load_t5(a.model, random_init=True, seed=a.seed, device=a.device, local_files_only=True)
        tag = ex.model_tag(cmr)
        for n, (i, s, _) in enumerate(cand, 1):
            if budget.over():
                log("time budget reached"); return
            base = main_one(i, s, n, len(cand))
            sf, dt, cached = _one(cmr, i, s, a, cache, out_ids=base.out_ids, tag=tag)
            _progress("random", i, sf, dt, cached, n, len(cand))
        del cmr
    del cm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    log("extract done")


# ============================================================================================
# analysis helpers
# ============================================================================================


def cluster_ci(values, groups, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Mean of ``values`` with a percentile CI from a cluster bootstrap over ``groups`` (whole groups
    resampled with replacement; same scheme as ``stats.bootstrap_ci(..., groups=)`` with the pooled
    mean, vectorised via per-group sums). Returns [estimate, lo, hi] (NaN CI for < 2 groups)."""
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    if len(v) == 0:
        return [float("nan")] * 3
    est = float(v.mean())
    _, inv = np.unique(g, return_inverse=True)
    G = inv.max() + 1
    if G < 2:
        return [est, float("nan"), float("nan")]
    sums = np.bincount(inv, weights=v, minlength=G)
    cnts = np.bincount(inv, minlength=G).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, (n_boot, G))
    boot = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return [est, float(lo), float(hi)]


def ratio_ci(num, den, groups, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """sum(num) / sum(den) with a cluster-bootstrap CI (for enrichment = mean obs / mean expected)."""
    num, den, g = (np.asarray(x) for x in (num, den, groups))
    ok = np.isfinite(num) & np.isfinite(den)
    num, den, g = num[ok].astype(float), den[ok].astype(float), g[ok]
    if len(num) == 0 or den.sum() == 0:
        return [float("nan")] * 3
    est = float(num.sum() / den.sum())
    _, inv = np.unique(g, return_inverse=True)
    G = inv.max() + 1
    if G < 2:
        return [est, float("nan"), float("nan")]
    sn, sd = np.bincount(inv, weights=num, minlength=G), np.bincount(inv, weights=den, minlength=G)
    idx = np.random.default_rng(seed).integers(0, G, (n_boot, G))
    boot = sn[idx].sum(1) / sd[idx].sum(1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return [est, float(lo), float(hi)]


def nrank(lam_full, tol: float = NRANK_TOL) -> np.ndarray:
    lam = np.asarray(lam_full, dtype=np.float64)
    return (lam > tol * lam[..., :1]).sum(-1) * (lam[..., 0] > 0)


def norm_spectrum(lam, d: int) -> np.ndarray:
    """(..., d) lam / tr, zero-padded to d."""
    lam = np.clip(np.asarray(lam, dtype=np.float64), 0, None)
    out = np.zeros(lam.shape[:-1] + (d,))
    out[..., : lam.shape[-1]] = lam
    tot = out.sum(-1, keepdims=True)
    return np.where(tot > 0, out / np.where(tot > 0, tot, 1), 0)


def isotropic_null(s2: np.ndarray, d: int, rng) -> np.ndarray:
    """Eigenvalues (descending, length d) of sum_i s2_i u_i u_i^T, u_i uniform on S^{d-1}."""
    s2 = np.asarray(s2, dtype=np.float64)
    s2 = s2[s2 > 0]
    n = len(s2)
    U = rng.standard_normal((n, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    U *= np.sqrt(s2)[:, None]
    if n < d:
        ev = np.linalg.eigvalsh(U @ U.T)[::-1]
        out = np.zeros(d)
        out[:n] = np.clip(ev, 0, None)
        return out
    return np.clip(np.linalg.eigvalsh(U.T @ U)[::-1], 0, None)


def isotropic_pr_analytic(s2, d: int) -> float:
    """E-ratio approximation of the PR of the isotropic null: (sum s)^2 / (sum s^2 + ((sum s)^2 - sum s^2)/d)."""
    s = np.asarray(s2, dtype=np.float64)
    a, b = s.sum(), (s ** 2).sum()
    den = b + (a * a - b) / d
    return float(a * a / den) if den > 0 else float("nan")


_WORD_RE = re.compile(r"\w+(?:'\w+)?|[^\w\s]")


def word_alignment(sentence: str, prompt: str, offsets, pos_type, out_text: str, tagger=None):
    """Per encoder position: (word index or -1, piece index within the word, n pieces, universal POS
    tag, copied flag (1/0, NaN for punctuation / unaligned)). Words: regex ``\\w+('\\w+)?|[^\\w\\s]``
    over the sentence; POS by ``nltk.pos_tag(..., tagset='universal')``; a word is *copied* if all
    its lower-cased alphanumeric parts occur among the output's words (``tasks.words``)."""
    from ..tasks import words as twords

    ms = list(_WORD_RE.finditer(sentence))
    wtxt = [m.group(0) for m in ms]
    if tagger is None:
        import nltk
        tags = [t for _, t in nltk.pos_tag(wtxt, tagset="universal")] if wtxt else []
    else:
        tags = tagger(wtxt)
    outw = set(twords(out_text))
    st = prompt.rfind(sentence)
    L = len(pos_type)
    widx = np.full(L, -1)
    for j in range(L):
        if pos_type[j] != 0:
            continue
        a0, b0 = offsets[j][0] - st, offsets[j][1] - st
        for k, m in enumerate(ms):
            if m.start() < b0 and m.end() > a0:
                widx[j] = k
                break
    piece = np.zeros(L, dtype=int)
    npieces = np.zeros(L, dtype=int)
    for k in set(widx[widx >= 0].tolist()):
        js = np.flatnonzero(widx == k)
        piece[js] = np.arange(len(js))
        npieces[js] = len(js)
    tag = np.array(["NONE" if w < 0 else tags[w] for w in widx], dtype=object)
    copied = np.full(L, np.nan)
    for j in range(L):
        if widx[j] >= 0:
            parts = twords(wtxt[widx[j]])
            if parts:
                copied[j] = float(all(p in outw for p in parts))
    return widx, piece, npieces, tag, copied


def token_frequency(tokenizer, out: Path, n: int = 20000, seed: int = 12345) -> np.ndarray:
    """Token counts over ``tasks.load_sentences(n, seed)`` (as in S1), cached in token_counts.npy."""
    path = out / f"token_counts_n{n}_seed{seed}.npy"
    if path.exists():
        return np.load(path)
    from ..tasks import load_sentences
    from .s1_duality import token_counts

    c = token_counts(tokenizer, load_sentences(n, seed=seed), len(tokenizer))
    np.save(path, c)
    return c


def _read(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _keys(cache: Path, tag: str, task: str, layer, n: int | None = None) -> list[int]:
    d = cache / tag / task / ex.layer_tag(layer)
    if not d.exists():
        return []
    ids = sorted(int(p.stem[1:]) for p in d.glob("s*.npz") if re.fullmatch(r"s\d{4,}", p.stem))
    return [i for i in ids if n is None or i < n]


def _rank_fields(lam_full, d, T, K) -> dict:
    lam = np.asarray(lam_full, dtype=np.float64)
    tr = lam.sum(-1)
    return {"pr": np.where(tr > 0, tr ** 2 / np.maximum((lam ** 2).sum(-1), 1e-300), 0),
            "r90": ex.rank_at(lam, 90), "r95": ex.rank_at(lam, 95), "r99": ex.rank_at(lam, 99),
            "r999": ex.rank_at(lam, 99.9), "nrank": nrank(lam), "lam1_share": np.where(tr > 0, lam[:, 0] / np.maximum(tr, 1e-300), 0),
            "ceiling": np.full(len(lam), min(T * (K - 1), d))}


# ============================================================================================
# analysis passes
# ============================================================================================


def pass1(cache: Path, tag: str, task: str, keys, counts=None, layer=None, words: bool = True,
          null_cap: int = 0, rng=None):
    """Per-position scalar records of every cached sentence (no eigenvectors needed).
    Returns (records dict of arrays, per-sentence info list, H list (sentence positions), spectra acc)."""
    rec: dict[str, list] = {}
    info, Hs = [], []
    spec = {"sum": None, "n": 0, "null_sum": None, "null_n": 0}
    null_rows = []
    n_null = 0
    for i in keys:
        z = _read(ex.cache_path(cache, tag, task, layer, skey(i)))
        lam = z["lam_full"].astype(np.float64)
        L, d = z["H"].shape
        T, K = len(z["out_ids"]), int(z["K"])
        pt = z["pos_type"]
        f = _rank_fields(lam, d, T, K)
        f["trace"] = z["trace"].astype(np.float64)
        sp = np.flatnonzero(pt == 0)
        rel = np.full(L, np.nan)
        if len(sp) > 1:
            rel[sp] = (sp - sp[0]) / (len(sp) - 1)
        elif len(sp) == 1:
            rel[sp] = 0.0
        f.update(sent=np.full(L, i), j=np.arange(L), ptype=pt.astype(int), tok=z["input_ids"].astype(int),
                 rel_pos=rel, T=np.full(L, T), L=np.full(L, L), exact_copy=np.full(L, float(z["exact_copy"])),
                 overlap=np.full(L, float(z["overlap"])))
        if counts is not None:
            f["log_freq"] = np.log10(counts[z["input_ids"]] + 1.0)
        if words:
            widx, piece, npc, ptag, cop = word_alignment(str(z["sentence"]), str(z["prompt"]), z["offsets"], pt,
                                                         str(z["out_text"]))
            f.update(word=widx, piece=piece, npieces=npc, pos=ptag, copied=cop)
        for k, v in f.items():
            rec.setdefault(k, []).append(np.asarray(v))
        ns = norm_spectrum(lam[sp], d)
        spec["sum"] = ns.sum(0) if spec["sum"] is None else spec["sum"] + ns.sum(0)
        spec["n"] += len(sp)
        Hs.append((i, z["H"][sp].astype(np.float64)))
        eps = z["eps"]
        info.append({"idx": i, "sentence": str(z["sentence"]), "output": str(z["out_text"]), "L": int(L), "T": int(T),
                     "K": K, "n_sentence_tokens": int(len(sp)), "prefix_len": int(z["prefix_len"]),
                     "overlap": float(z["overlap"]), "exact_copy": bool(z["exact_copy"]),
                     "eps_mean": float(eps.mean()), "eps_max": float(eps.max()),
                     "entropy_mean": float(z["entropy"].mean()),
                     "eff_tokens_mean": float(np.exp(z["entropy"]).mean()),
                     "eff_tokens_median": float(np.median(np.exp(z["entropy"]))),
                     "r95_sentence_mean": float(f["r95"][sp].mean()) if len(sp) else float("nan"),
                     "greedy_consistent": float(z["meta_greedy_consistent"]),
                     "seconds": float(z["meta_seconds"]), "device": str(z["meta_device"]),
                     "decode": str(z["meta_decode"]), "finished": bool(z["finished"]),
                     "eps": eps.tolist()})
        if "growth_t" in z:
            info[-1]["growth"] = {k[7:]: z[k][..., sp].tolist() if z[k].ndim == 2 else z[k].tolist()
                                  for k in z if k.startswith("growth_")}
        if null_cap and n_null < null_cap and "row_norm2" in z:
            per = max(1, int(np.ceil(null_cap / max(len(keys), 1))))
            for j in (rng.choice(sp, min(per, len(sp)), replace=False) if len(sp) else []):
                if n_null >= null_cap:
                    break
                s2 = z["row_norm2"][:, :, j].ravel()
                lam_n = isotropic_null(s2, d, rng)
                nf = _rank_fields(lam_n[None], d, T, K)
                null_rows.append({"sent": i, "j": int(j), **{k: float(v[0]) for k, v in nf.items()},
                                  "pr_analytic": isotropic_pr_analytic(s2, d),
                                  "pr_obs": float(f["pr"][j]), "r95_obs": int(f["r95"][j]),
                                  "r99_obs": int(f["r99"][j]), "r999_obs": int(f["r999"][j])})
                nsn = norm_spectrum(lam_n, d)
                spec["null_sum"] = nsn if spec["null_sum"] is None else spec["null_sum"] + nsn
                spec["null_n"] += 1
                n_null += 1
    R = {k: np.concatenate(v) for k, v in rec.items()} if rec else {}
    return R, info, Hs, spec, null_rows


STATS = ("pr", "r90", "r95", "r99", "r999", "nrank", "lam1_share", "log_trace")


def summarise_positions(R: dict, sel, d: int, n_boot: int, seed: int = 0) -> dict:
    if not R or not np.any(sel):
        return {"n_positions": 0}
    g = R["sent"][sel]
    out = {"n_positions": int(sel.sum()), "n_sentences": int(len(np.unique(g)))}
    for k in STATS:
        v = np.log10(np.maximum(R["trace"][sel], 1e-300)) if k == "log_trace" else R[k][sel].astype(float)
        out[k] = cluster_ci(v, g, n_boot, seed)
        out[k + "_median"] = float(np.median(v))
    for k in ("pr", "r95", "r99", "r999", "nrank"):
        out[k + "_over_d"] = cluster_ci(R[k][sel] / d, g, n_boot, seed)
    out["nrank_over_ceiling"] = cluster_ci(R["nrank"][sel] / R["ceiling"][sel], g, n_boot, seed)
    out["r999_over_ceiling"] = cluster_ci(R["r999"][sel] / R["ceiling"][sel], g, n_boot, seed)
    out["frac_ceiling_below_d"] = float(np.mean(R["ceiling"][sel] < d))
    return out


def by_ptype(R, d, n_boot, seed=0, extra_sel=None):
    res = {}
    if not R:
        return res
    for p, name in PTYPES.items():
        sel = R["ptype"] == p
        if extra_sel is not None:
            sel &= extra_sel
        res[name] = summarise_positions(R, sel, d, n_boot, seed)
    return res


def eps_summary(info) -> dict:
    if not info:
        return {}
    e = np.concatenate([np.asarray(x["eps"]) for x in info])
    g = np.concatenate([np.full(len(x["eps"]), x["idx"]) for x in info])
    return {"eps_mean": cluster_ci(e, g), "eps_median": float(np.median(e)),
            "eps_q90": float(np.quantile(e, .9)), "eps_max": float(e.max()),
            "frac_steps_eps_gt_0.05": float(np.mean(e > 0.05)),
            "covered_mass_mean": float(1 - e.mean()), "n_steps": int(len(e)),
            "T_mean": float(np.mean([x["T"] for x in info])), "T_min": int(min(x["T"] for x in info)),
            "T_max": int(max(x["T"] for x in info)),
            "greedy_consistent_mean": float(np.mean([x["greedy_consistent"] for x in info])),
            "frac_finished": float(np.mean([x["finished"] for x in info])),
            "seconds_mean": float(np.mean([x["seconds"] for x in info]))}


def growth_table(info, K: int, d: int) -> list[dict]:
    rows = []
    gi = [x for x in info if "growth" in x]
    for t in GROWTH_STEPS:
        vals = {k: [] for k in ("pr", "r95", "r99", "r999")}
        n = 0
        for x in gi:
            gt = list(x["growth"]["t"])
            if t in gt:
                k_ = gt.index(t)
                for k in vals:
                    vals[k].append(np.mean(x["growth"][k if k == "pr" else k][k_]))
                n += 1
        if n:
            rows.append({"t": t, "n_sentences": n, "ceiling": min(t * (K - 1), d),
                         **{k: float(np.mean(v)) for k, v in vals.items()}})
    return rows


def regression(R: dict, sel, ys=("log_trace", "r95", "pr"), n_boot: int = 500, seed: int = 0,
               fixed_effects: bool = False) -> dict:
    """OLS of y on covariates at sentence positions with an aligned word; CIs by cluster bootstrap
    over sentences. Covariates: POS dummies (baseline NOUN), log10 token frequency, relative
    position, copied (punctuation -> 0 with its own POS dummy), exact-copy sentence, multi-piece
    word, non-first piece, log T. ``fixed_effects``: demean y and X within sentence (sentence-level
    covariates drop out)."""
    sel = sel & (R["word"] >= 0)
    if sel.sum() < 20:
        return {}
    pos = R["pos"][sel].astype(str)
    cats = [c for c in sorted(set(pos)) if c != "NOUN" and np.sum(pos == c) >= 10]
    X = [np.ones(sel.sum())]
    names = ["const"]
    for c in cats:
        X.append((pos == c).astype(float)); names.append(f"POS={c}")
    cop = np.nan_to_num(R["copied"][sel], nan=0.0)
    covs = {"log_freq": R["log_freq"][sel], "rel_pos": R["rel_pos"][sel], "copied": cop,
            "multi_piece": (R["npieces"][sel] > 1).astype(float), "non_first_piece": (R["piece"][sel] > 0).astype(float)}
    if not fixed_effects:
        covs.update(exact_copy=R["exact_copy"][sel], log_T=np.log(R["T"][sel]))
    dropped = []
    for k, v in covs.items():
        v = v.astype(float)
        if np.ptp(v) == 0:                   # constant in this sample (e.g. no exact copies): drop
            dropped.append(k)
            continue
        X.append(v); names.append(k)
    X = np.stack(X, 1)
    g = R["sent"][sel]
    out = {"n": int(sel.sum()), "n_sentences": int(len(np.unique(g))), "names": names,
           "fixed_effects": fixed_effects, "dropped_constant": dropped}
    for y in ys:
        Y = np.log10(np.maximum(R["trace"][sel], 1e-300)) if y == "log_trace" else R[y][sel].astype(float)
        Xm, Ym = X, Y
        if fixed_effects:
            _, inv = np.unique(g, return_inverse=True)
            cnt = np.bincount(inv)
            mx = np.stack([np.bincount(inv, weights=X[:, c]) / cnt for c in range(X.shape[1])], 1)
            Xm = X - mx[inv]
            Ym = Y - (np.bincount(inv, weights=Y) / cnt)[inv]
            keep = np.abs(Xm).sum(0) > 1e-12
            keep[0] = False
            Xm = Xm[:, keep]
            nm = [n for n, k in zip(names, keep) if k]
        else:
            keep = np.ones(X.shape[1], bool)
            nm = names
        good = np.linalg.matrix_rank(Xm) == Xm.shape[1]
        if not good:
            out[y] = {"error": "rank-deficient design"}
            continue
        beta = np.linalg.lstsq(Xm, Ym, rcond=None)[0]
        _, inv = np.unique(g, return_inverse=True)
        G = inv.max() + 1
        members = [np.flatnonzero(inv == k) for k in range(G)]
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            idx = np.concatenate([members[k] for k in rng.integers(0, G, G)])
            try:
                boots.append(np.linalg.lstsq(Xm[idx], Ym[idx], rcond=None)[0])
            except np.linalg.LinAlgError:
                continue
        boots = np.array(boots)
        lo, hi = np.quantile(boots, [.025, .975], axis=0)
        r2 = 1 - np.sum((Ym - Xm @ beta) ** 2) / np.sum((Ym - Ym.mean()) ** 2)
        out[y] = {"coef": {n: [float(b), float(l), float(h)] for n, b, l, h in zip(nm, beta, lo, hi)},
                  "r2": float(r2)}
    return out


def group_table(R: dict, sel, by: str, ys=("r95", "pr", "log_trace"), n_boot=1000, seed=0, min_n=10):
    rows = []
    vals = R[by][sel]
    for c in sorted(set(vals.tolist()), key=str):
        s2 = sel.copy()
        s2[sel] = vals == c
        if s2.sum() < min_n:
            continue
        row = {by: c, "n": int(s2.sum()), "n_sentences": int(len(np.unique(R["sent"][s2])))}
        for y in ys:
            v = np.log10(np.maximum(R["trace"][s2], 1e-300)) if y == "log_trace" else R[y][s2].astype(float)
            row[y] = cluster_ci(v, R["sent"][s2], n_boot, seed)
        rows.append(row)
    return rows


def covariate_tables(R, n_boot, seed=0) -> dict:
    if not R or "word" not in R:
        return {}
    base = (R["ptype"] == 0) & (R["word"] >= 0)
    first = base & (R["piece"] == 0)
    out = {"pos_first_piece": group_table(R, first, "pos", n_boot=n_boot, seed=seed)}
    # word mean (mean over the pieces of each word)
    wkey = R["sent"] * 10000 + R["word"]
    wsel = np.flatnonzero(base)
    uk, inv = np.unique(wkey[wsel], return_inverse=True)
    W = {"sent": np.array([wkey[wsel][inv == k][0] // 10000 for k in range(len(uk))]),
         "pos": np.array([R["pos"][wsel][inv == k][0] for k in range(len(uk))], dtype=object)}
    cnt = np.bincount(inv)
    for y in ("r95", "pr", "trace"):
        W[y] = np.bincount(inv, weights=R[y][wsel].astype(float)) / cnt
    out["pos_word_mean"] = group_table(W, np.ones(len(uk), bool), "pos", n_boot=n_boot, seed=seed)
    for name, col, edges in (("freq_quintile", "log_freq", None), ("relpos_quintile", "rel_pos", None)):
        if col not in R:
            continue
        v = R[col]
        qs = np.quantile(v[first], [.2, .4, .6, .8])
        tmp = dict(R)
        tmp[name] = np.digitize(v, qs)
        out[name] = group_table(tmp, first, name, n_boot=n_boot, seed=seed)
        out[name + "_edges"] = qs.tolist()
    tmp = dict(R)
    tmp["copied_cat"] = np.where(np.isnan(R["copied"]), -1, R["copied"]).astype(int)
    out["copied"] = group_table(tmp, first, "copied_cat", n_boot=n_boot, seed=seed)
    out["exact_copy"] = group_table(R, R["ptype"] == 0, "exact_copy", n_boot=n_boot, seed=seed)
    tmp["copied_x_exact"] = np.char.add(np.char.add(R["exact_copy"].astype(int).astype(str), "/"),
                                        tmp["copied_cat"].astype(str))
    out["copied_x_exact"] = group_table(tmp, first, "copied_x_exact", n_boot=n_boot, seed=seed)
    sel = R["ptype"] == 0
    out["regression"] = regression(R, sel, n_boot=min(n_boot, 500), seed=seed)
    out["regression_fe"] = regression(R, sel, n_boot=min(n_boot, 500), seed=seed, fixed_effects=True)
    return out


def pca_basis(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k]


def pass2(cache: Path, tag: str, task: str, keys, Hs, outl, d: int, seed: int = 0, ks=(10, 50),
          thrs=(90, 95, 99), max_pairs_within: int = 60, max_per_type: int = 4, types=None,
          n_boot: int = 1000) -> dict:
    """Structure of the visible / invisible split (D (i)-(iii)); needs eigenvectors."""
    from ..subspace import orthonormal_rows, split_half

    rng = np.random.default_rng(seed)
    ks = tuple(k for k in ks if k < d)
    types_ok = set() if types is None else set(types)
    sid = np.array([i for i, _ in Hs])
    A, B = split_half(len(sid), seed=seed)
    half = {int(s): (0 if n in set(A.tolist()) else 1) for n, s in enumerate(sid)}
    stats_ = {}
    for h, idx in ((0, A), (1, B)):
        X = np.concatenate([Hs[n][1] for n in idx]) if len(idx) else np.zeros((0, d))
        if len(X) < 2:
            continue
        mu, P = pca_basis(X, max(ks))
        Xn = X.copy(); Xn[:, outl] = 0
        mun, Pn = pca_basis(Xn, max(ks))
        stats_[h] = (mu, P, mun, Pn)
    keep_cols = np.setdiff1d(np.arange(d), outl)
    recs = {k: [] for k in ("var", "pca", "out", "within", "within_adj")}
    type_bases: dict[int, list] = {}
    top_vecs = []
    for i in keys:
        sf = ex.load_cached(cache, tag, task, None, skey(i))
        if sf is None or int(i) not in half:
            continue
        other = 1 - half[int(i)]
        if other not in stats_:
            continue
        mu, P, mun, Pn = stats_[other]
        sp = sf.sentence_positions
        H = sf.H.astype(np.float64)
        for j in sp:
            if sf.V[j].shape[0]:
                v1 = sf.V[j][0]
                top_vecs.append((i, v1.astype(np.float32), abs(float(v1 @ H[j])) / np.linalg.norm(H[j]),
                                 abs(float(v1 @ mu)) / np.linalg.norm(mu)))
            x = H[j] - mu
            xn = H[j].copy(); xn[outl] = 0; xn = xn - mun
            for thr in thrs:
                V = sf.basis(j, thr)
                r = V.shape[0]
                if r == 0:
                    continue
                fv = float(np.sum((V @ x) ** 2) / (x @ x))
                if len(keep_cols):
                    Vn = orthonormal_rows(np.where(np.isin(np.arange(d), outl)[None], 0.0, V), tol=1e-6)
                    fvn = float(np.sum((Vn @ xn) ** 2) / (xn @ xn)) if len(Vn) else 0.0
                else:
                    Vn, fvn = np.zeros((0, d)), float("nan")
                recs["var"].append((i, thr, r, fv, r / d, len(Vn), fvn, len(Vn) / max(len(keep_cols), 1)))
                if thr == 95:
                    for k in ks:
                        recs["pca"].append((i, k, r, float(np.sum((V @ P[:k].T) ** 2)), r * k / d, 0))
                        if len(Vn) and len(keep_cols):
                            recs["pca"].append((i, k, len(Vn), float(np.sum((Vn @ Pn[:k].T) ** 2)),
                                                len(Vn) * k / len(keep_cols), 1))
                    recs["out"].append((i, r, float(np.sum(V[:, outl] ** 2)), r * len(outl) / d))
        # within-sentence pairs (95%)
        Bs = {int(j): sf.basis(int(j), 95) for j in sp}
        pairs = [(a, b) for n, a in enumerate(sp) for b in sp[n + 1:]]
        if len(pairs) > max_pairs_within:
            pairs = [pairs[k] for k in rng.choice(len(pairs), max_pairs_within, replace=False)]
        for a, b in pairs:
            Va, Vb = Bs[int(a)], Bs[int(b)]
            if len(Va) == 0 or len(Vb) == 0:
                continue
            sc = float(np.sum((Va @ Vb.T) ** 2))
            recs["within"].append((i, len(Va), len(Vb), sc, len(Va) * len(Vb) / d, int(abs(int(b) - int(a)) == 1)))
        for j in sp:
            a_, b_ = int(j), int(j) + 1
            if b_ in Bs and len(Bs[a_]) and len(Bs[b_]):
                sc = float(np.sum((Bs[a_] @ Bs[b_].T) ** 2))
                recs["within_adj"].append((i, len(Bs[a_]), len(Bs[b_]), sc, len(Bs[a_]) * len(Bs[b_]) / d, 1))
        for j in sp:
            t = int(sf.input_ids[j])
            if t not in types_ok:
                continue
            lst = type_bases.setdefault(t, [])
            if len(lst) < max_per_type and all(s != i for s, _ in lst):
                lst.append((i, Bs[int(j)].astype(np.float32)))
        del sf, Bs
        gc.collect()
    # across sentences: same token id vs different token id
    types = [t for t, v in type_bases.items() if len(v) >= 2]
    same, diff = [], []
    pool = [(t, s, V) for t in type_bases for s, V in type_bases[t]]
    for t in types:
        v = type_bases[t]
        for a in range(len(v)):
            for b in range(a + 1, len(v)):
                (s1, V1), (s2, V2) = v[a], v[b]
                same.append((s1, len(V1), len(V2), float(np.sum((V1.astype(np.float64) @ V2.T.astype(np.float64)) ** 2)),
                             len(V1) * len(V2) / d, t))
                # matched different-type, different-sentence control for the first member
                for _ in range(20):
                    t2, s3, V3 = pool[rng.integers(len(pool))]
                    if t2 != t and s3 != s1:
                        diff.append((s1, len(V1), len(V3), float(np.sum((V1.astype(np.float64) @ V3.T.astype(np.float64)) ** 2)),
                                     len(V1) * len(V3) / d, t))
                        break
    out = {"split": {"n_half_A": int(len(A)), "n_half_B": int(len(B))}, "outlier_coords": list(map(int, outl))}

    var = np.array(recs["var"], dtype=float) if recs["var"] else np.zeros((0, 8))
    out["variance_in_visible"] = []
    for thr in thrs:
        m = var[:, 1] == thr if len(var) else np.zeros(0, bool)
        if not m.any():
            continue
        g = var[m, 0]
        out["variance_in_visible"].append({
            "thr": thr, "n": int(m.sum()), "r_mean": float(var[m, 2].mean()),
            "frac_visible": cluster_ci(var[m, 3], g, n_boot), "expected": cluster_ci(var[m, 4], g, n_boot),
            "enrichment_visible": ratio_ci(var[m, 3], var[m, 4], g, n_boot),
            "frac_invisible": cluster_ci(1 - var[m, 3], g, n_boot),
            "enrichment_invisible": ratio_ci(1 - var[m, 3], 1 - var[m, 4], g, n_boot),
            "noout_frac_visible": cluster_ci(var[m, 6], g, n_boot),
            "noout_expected": cluster_ci(var[m, 7], g, n_boot),
            "noout_enrichment_visible": ratio_ci(var[m, 6], var[m, 7], g, n_boot)})
    pca = np.array(recs["pca"], dtype=float) if recs["pca"] else np.zeros((0, 6))
    out["pca_overlap"] = []
    for k in ks:
        for no in (0, 1):
            m = (pca[:, 1] == k) & (pca[:, 5] == no) if len(pca) else np.zeros(0, bool)
            if not m.any():
                continue
            g = pca[:, 0][m]
            out["pca_overlap"].append({"k": k, "noout": bool(no), "n": int(m.sum()),
                                       "frac_pca_in_visible": cluster_ci(pca[m, 3] / k, g, n_boot),
                                       "expected": cluster_ci(pca[m, 4] / k, g, n_boot),
                                       "enrichment": ratio_ci(pca[m, 3], pca[m, 4], g, n_boot)})
    o = np.array(recs["out"], dtype=float) if recs["out"] else np.zeros((0, 4))
    if len(o):
        out["outlier_overlap"] = {"n": int(len(o)), "n_coords": len(outl),
                                  "frac_outlier_energy_in_visible": cluster_ci(o[:, 2] / len(outl), o[:, 0], n_boot),
                                  "expected": cluster_ci(o[:, 3] / len(outl), o[:, 0], n_boot),
                                  "enrichment": ratio_ci(o[:, 2], o[:, 3], o[:, 0], n_boot)}

    def sim(rows, name):
        if not rows:
            return {"name": name, "n": 0}
        a = np.array([r[:5] for r in rows], dtype=float)
        g = a[:, 0]
        mc = a[:, 3] / np.minimum(a[:, 1], a[:, 2])
        base = np.maximum(a[:, 1], a[:, 2]) / d
        return {"name": name, "n": int(len(a)), "n_clusters": int(len(np.unique(g))),
                "mean_cos2": cluster_ci(mc, g, n_boot), "haar_mean_cos2": cluster_ci(base, g, n_boot),
                "enrichment_sum_cos2": ratio_ci(a[:, 3], a[:, 4], g, n_boot),
                "r1_mean": float(a[:, 1].mean()), "r2_mean": float(a[:, 2].mean())}

    out["similarity"] = [sim(recs["within"], "within sentence (random pairs of sentence positions)"),
                         sim(recs["within_adj"], "within sentence, adjacent positions"),
                         sim(same, "across sentences, same token id"),
                         sim(diff, "across sentences, different token id (matched control)")]
    out["n_types_compared"] = len(types)
    if top_vecs:
        out["top_eigvec"] = top_eigvec_stats(top_vecs, d, n_boot=min(n_boot, 200), seed=seed)
    return out


def top_eigvec_stats(top_vecs, d: int, n_boot: int = 200, seed: int = 0, n_pairs: int = 20000) -> dict:
    """Is the top Fisher eigenvector v1 (per position) a shared direction? Returns the top share of the
    second moment E[v1 v1^T] (sign-invariant; uniform random directions give ~1/d, plus O(1/sqrt(n))
    noise), |cos(v1, h_j)|, |cos(v1, mean h of the other half)|, and |cos(v1_a, v1_b)| over random
    cross-sentence pairs; random-direction baseline for |cos| is E|u . w| ~ sqrt(2 / (pi d))."""
    g = np.array([t[0] for t in top_vecs])
    V = np.stack([t[1] for t in top_vecs]).astype(np.float64)
    ch = np.array([t[2] for t in top_vecs])
    cm = np.array([t[3] for t in top_vecs])
    rng = np.random.default_rng(seed)

    def share(idx):
        M = V[idx].T @ V[idx] / len(idx)
        return np.linalg.eigvalsh(M)[::-1][:3]

    est = share(np.arange(len(V)))
    _, inv = np.unique(g, return_inverse=True)
    G = inv.max() + 1
    members = [np.flatnonzero(inv == k) for k in range(G)]
    boots = np.array([share(np.concatenate([members[k] for k in rng.integers(0, G, G)])) for _ in range(n_boot)])
    lo, hi = np.quantile(boots[:, 0], [.025, .975])
    # null: same number of uniformly random unit vectors
    R = rng.standard_normal(V.shape)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    null_top = float(np.linalg.eigvalsh(R.T @ R / len(R))[-1])
    a, b = rng.integers(0, len(V), n_pairs), rng.integers(0, len(V), n_pairs)
    m = g[a] != g[b]
    cc = np.abs(np.sum(V[a[m]] * V[b[m]], 1))
    return {"n": int(len(V)), "second_moment_top3": est.tolist(), "second_moment_top1_ci": [float(est[0]), float(lo), float(hi)],
            "second_moment_top1_null": null_top, "abs_cos_v1_h": cluster_ci(ch, g),
            "abs_cos_v1_mean_h_other_half": cluster_ci(cm, g), "abs_cos_v1_pairs_across_sentences": float(cc.mean()),
            "abs_cos_random_baseline": float(np.sqrt(2 / (np.pi * d)))}


def random_init_diagnostics(info_t: list, info_r: list) -> dict:
    """Why is the random-init Fisher low-rank? Per sentence: effective number of output tokens
    exp(H(p_t)) (mean over steps), r95 / T (visible rank per output step), and corr(T, r95) across
    sentences, for the random-init model and the trained model on the same sentences / outputs."""
    by = {x["idx"]: x for x in info_t}
    out = {}
    for name, inf in (("random_init", info_r), ("trained", [by[x["idx"]] for x in info_r if x["idx"] in by])):
        if not inf:
            continue
        g = np.array([x["idx"] for x in inf])
        T = np.array([x["T"] for x in inf], float)
        r95 = np.array([x["r95_sentence_mean"] for x in inf])
        out[name] = {"n_sentences": len(inf),
                     "eff_tokens_mean": cluster_ci([x["eff_tokens_mean"] for x in inf], g),
                     "eff_tokens_median_of_medians": float(np.median([x["eff_tokens_median"] for x in inf])),
                     "entropy_mean_nats": cluster_ci([x["entropy_mean"] for x in inf], g),
                     "r95_over_T": cluster_ci(r95 / T, g),
                     "corr_T_r95": float(np.corrcoef(T, r95)[0, 1]) if len(inf) > 2 else float("nan")}
    return out


def ksweep_extrapolation(per_sentence: dict, K_main: int) -> dict:
    """Per-sentence linear fit of each statistic against the mean dropped mass eps over the K values
    (statistic = a + b eps), intercept a = extrapolation to eps -> 0 (K -> V). Heuristic: assumes the
    statistic keeps changing linearly in eps below the smallest observed eps. ``per_sentence[K]`` =
    {stat: (n_sent,) array incl. "eps"} (same sentence order). Returns per stat: mean at K_main, mean
    intercept, mean ratio intercept / value at K_main, and mean ratio per doubling of K."""
    Ks = sorted(per_sentence)
    out = {"K_values": Ks, "method": "per-sentence OLS of stat on mean eps over K; intercept at eps=0"}
    eps = np.stack([per_sentence[K]["eps"] for K in Ks], 1)
    for st in [k for k in per_sentence[Ks[0]] if k != "eps"]:
        Y = np.stack([per_sentence[K][st] for K in Ks], 1)
        ints, slopes = [], []
        for x, y in zip(eps, Y):
            b, a0 = np.polyfit(x, y, 1)
            ints.append(a0); slopes.append(b)
        ints = np.array(ints)
        base = per_sentence[K_main][st] if K_main in per_sentence else Y[:, len(Ks) // 2]
        dbl = {f"{Ks[k]}->{Ks[k + 1]}": float(np.mean(Y[:, k + 1] / Y[:, k])) for k in range(len(Ks) - 1)}
        out[st] = {"mean_at_K_main": float(np.mean(base)), "intercept_eps0": float(ints.mean()),
                   "ratio_intercept_over_K_main": float(np.mean(ints / base)), "slope_per_unit_eps": float(np.mean(slopes)),
                   "ratio_per_doubling": dbl}
    return out


def ksweep_summary(cache: Path, model_tag_: str, task: str, K_main: int, values, d: int, n_boot: int) -> list[dict]:
    rows = []
    kcache = cache / "ksweep"
    keys_all = None
    per = {}
    for K in values:
        c = cache if K == K_main else kcache / f"K{K}"
        keys = _keys(c, model_tag_, task, None)
        per[K] = (c, keys)
        keys_all = set(keys) if keys_all is None else keys_all & set(keys)
    if not keys_all or len(per) < 2:
        return rows
    keys_all = sorted(keys_all)
    persent = {}
    for K, (c, _) in per.items():
        R, info, _, _, _ = pass1(c, model_tag_, task, keys_all, words=False)
        sel = R["ptype"] == 0
        persent[K] = {"eps": np.array([x["eps_mean"] for x in info])}
        for st in ("pr", "r95", "r99", "r999", "nrank"):
            persent[K][st] = np.array([R[st][sel & (R["sent"] == i)].astype(float).mean() for i in keys_all])
        s = summarise_positions(R, sel, d, n_boot)
        e = eps_summary(info)
        rows.append({"K": K, "n_sentences": len(keys_all), "eps_mean": e["eps_mean"][0],
                     "eps_max": e["eps_max"], **{k: s[k] for k in ("pr", "r90", "r95", "r99", "r999", "nrank", "log_trace")}})
    if len(persent) >= 2:
        rows.append({"extrapolation": ksweep_extrapolation(persent, K_main)})
    return rows


def run_analyse(a, tokenizer=None) -> None:
    out, cache = _abs(a.out), _abs(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    tag = ex.model_tag(a.model)
    tag_r = ex.model_tag(a.model, random_init=True)
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    counts = token_frequency(tokenizer, out, n=a.count_sentences)
    keys = _keys(cache, tag, a.task, None, a.n_sentences)
    if not keys:
        raise SystemExit(f"no cached sentences under {cache / tag / a.task}")
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    R, info, Hs, spec, null_rows = pass1(cache, tag, a.task, keys, counts, null_cap=a.null_max_positions, rng=rng)
    d = Hs[0][1].shape[1]
    K = info[0]["K"]
    log(f"pass 1: {len(keys)} sentences, {len(R['sent'])} positions ({time.time() - t0:.0f}s)")
    res = {"config": vars(a), "model": a.model, "task": a.task, "d": d, "K": K, "n_sentences": len(keys),
           "n_exact_copy": int(sum(x["exact_copy"] for x in info)),
           "rank_ceiling_note": "rank F_j <= min(T*(K-1), d)",
           "nrank_tol": NRANK_TOL}
    res["eps"] = eps_summary(info)
    res["ranks"] = by_ptype(R, d, a.n_boot, a.seed)
    res["ranks_by_copy"] = {nm: by_ptype(R, d, a.n_boot, a.seed, extra_sel=R["exact_copy"] == v)
                            for nm, v in (("exact_copy", 1.0), ("not_copy", 0.0))}
    res["growth"] = growth_table(info, K, d)
    sel = R["ptype"] == 0
    # cross-sentence association with T (confounded with sentence length; labelled as such)
    if len(np.unique(R["T"][sel])) > 2:
        for y in ("r95", "r99", "pr"):
            res.setdefault("vs_T_cross_sentence", {})[y] = float(np.corrcoef(np.log(R["T"][sel]), R[y][sel])[0, 1])
    # spectrum shapes: trained, isotropic null, random init
    shapes = {"trained": (spec["sum"] / spec["n"]).tolist()}
    if spec["null_n"]:
        shapes["isotropic_null"] = (spec["null_sum"] / spec["null_n"]).tolist()
    nr = null_rows
    if nr:
        g = np.array([r["sent"] for r in nr])
        res["isotropic_null"] = {"n_positions": len(nr), **{
            k: cluster_ci(np.array([r[k] for r in nr], float), g, a.n_boot)
            for k in ("pr", "pr_analytic", "pr_obs", "r95", "r95_obs", "r99", "r99_obs", "r999", "r999_obs",
                      "lam1_share")}}
        res["isotropic_null"]["pr_obs_over_null"] = ratio_ci(np.array([r["pr_obs"] for r in nr]),
                                                             np.array([r["pr"] for r in nr]), g, a.n_boot)
    rkeys = _keys(cache, tag_r, a.task, None, a.n_sentences)
    if rkeys:
        Rr, info_r, _, spec_r, null_r = pass1(cache, tag_r, a.task, rkeys, counts, words=False,
                                              null_cap=a.null_max_positions, rng=rng)
        shapes["random_init"] = (spec_r["sum"] / spec_r["n"]).tolist()
        common = sorted(set(rkeys) & set(keys))
        Rt_c = {k: v[np.isin(R["sent"], common)] for k, v in R.items()}
        res["random_init_diagnostics"] = random_init_diagnostics(info, info_r)
        res["random_init"] = {"n_sentences": len(rkeys), "eps": eps_summary(info_r),
                              "ranks": by_ptype(Rr, d, a.n_boot, a.seed),
                              "trained_same_sentences": by_ptype(Rt_c, d, a.n_boot, a.seed)}
        # paired differences (same sentence, same position, same output tokens)
        st = (Rt_c["ptype"] == 0)
        sr = (Rr["ptype"] == 0)
        if st.sum() == sr.sum() and np.array_equal(Rt_c["sent"][st], Rr["sent"][sr]):
            for k in ("pr", "r95", "r99", "r999", "lam1_share"):
                res["random_init"].setdefault("paired_diff_trained_minus_random", {})[k] = cluster_ci(
                    Rt_c[k][st].astype(float) - Rr[k][sr].astype(float), Rr["sent"][sr], a.n_boot)
        if null_r:
            g = np.array([r["sent"] for r in null_r])
            res["random_init"]["isotropic_null"] = {k: cluster_ci(np.array([r[k] for r in null_r], float), g, a.n_boot)
                                                    for k in ("pr", "pr_obs", "r95", "r95_obs")}
    cum = {}
    for nm, s in shapes.items():
        c = np.cumsum(s)
        cum[nm] = {str(r): float(c[r - 1]) for r in SPEC_GRID if r <= d}
    res["spectrum_shape"] = {"cumulative_share_at_rank": cum,
                             "note": "mean over sentence positions of sum_{i<=r} lam_i / tr F"}
    if "random_init" in shapes:
        tr_, rn = np.cumsum(shapes["trained"]), np.cumsum(shapes["random_init"])
        res["spectrum_shape"]["max_abs_diff_cumulative_trained_vs_random"] = float(np.max(np.abs(tr_ - rn)))
    if "isotropic_null" in shapes:
        res["spectrum_shape"]["max_abs_diff_cumulative_trained_vs_null"] = float(
            np.max(np.abs(np.cumsum(shapes["trained"]) - np.cumsum(shapes["isotropic_null"]))))
    np.savez_compressed(out / f"spectrum_shapes_{a.task}.npz", **{k: np.array(v) for k, v in shapes.items()})
    res["covariates"] = covariate_tables(R, a.n_boot, a.seed)
    # outlier coordinates: the S5 definition (from extract) and a final-layer-only recomputation
    oc_path = out / "outliers.json"
    outl = json.loads(oc_path.read_text())["coords"] if oc_path.exists() else []
    Hall = np.concatenate([h for _, h in Hs])
    share = (Hall ** 2 / (Hall ** 2).sum(1, keepdims=True)).mean(0)
    res["outliers"] = {"coords_s5_definition": outl,
                       "coords_final_layer_share_gt_0.02": np.flatnonzero(share > 0.02)[np.argsort(-share[share > 0.02])].tolist(),
                       "final_layer_share_of_s5_coords": float(share[outl].sum()) if outl else None}
    if not outl:
        outl = res["outliers"]["coords_final_layer_share_gt_0.02"]
    t1 = time.time()
    # token ids occurring at sentence positions of >= 2 sentences (seeded subsample of a.max_types)
    sp = R["ptype"] == 0
    tok_sent = {}
    for t, s_ in zip(R["tok"][sp].tolist(), R["sent"][sp].tolist()):
        tok_sent.setdefault(t, set()).add(s_)
    elig = sorted(t for t, ss_ in tok_sent.items() if len(ss_) >= 2)
    if len(elig) > a.max_types:
        elig = sorted(np.random.default_rng(a.seed).choice(elig, a.max_types, replace=False).tolist())
    res["structure"] = pass2(cache, tag, a.task, keys, Hs, np.asarray(outl, dtype=int), d, seed=a.seed,
                             n_boot=a.n_boot, types=set(elig))
    log(f"pass 2 (structure): {time.time() - t1:.0f}s")
    # per layer
    res["layers"] = {}
    for p in sorted((cache / tag / a.task).glob("L*")):
        lay = int(p.name[1:])
        lk = _keys(cache, tag, a.task, lay, a.n_sentences)
        if not lk:
            continue
        Rl, info_l, _, _, _ = pass1(cache, tag, a.task, lk, counts, layer=lay, words=False)
        Rh = {k: v[np.isin(R["sent"], lk)] for k, v in R.items()}
        res["layers"][str(lay)] = {"n_sentences": len(lk), "ranks": by_ptype(Rl, d, a.n_boot, a.seed),
                                   "H_same_sentences": by_ptype(Rh, d, a.n_boot, a.seed),
                                   "seconds_mean": float(np.mean([x["seconds"] for x in info_l]))}
    kvals = sorted({K} | {int(p.name[1:]) for p in (cache / "ksweep").glob("K*") if p.name[1:].isdigit()})
    ks_rows = ksweep_summary(cache, tag, a.task, K, kvals, d, a.n_boot)
    res["ksweep"] = [r for r in ks_rows if "K" in r]
    res["ksweep_extrapolation"] = next((r["extrapolation"] for r in ks_rows if "extrapolation" in r), None)
    res["sentences"] = [{k: v for k, v in x.items() if k not in ("eps", "growth")} for x in info]
    _json(res, out / f"s2_{a.task}.json")
    write_report(res, _abs(a.report), out)
    log(f"analysis written: {out / f's2_{a.task}.json'}, {_abs(a.report)}")


# ============================================================================================
# report
# ============================================================================================


def _f(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, (list, tuple)):
        if len(x) == 3 and all(isinstance(v, (int, float)) for v in x):
            if not np.isfinite(x[1]):
                return f"{x[0]:.{nd}f}"
            return f"{x[0]:.{nd}f} [{x[1]:.{nd}f}, {x[2]:.{nd}f}]"
        return str(x)
    if isinstance(x, float):
        return "nan" if not np.isfinite(x) else f"{x:.{nd}f}"
    return str(x)


def _rank_table(block: dict, d: int) -> list[str]:
    L = ["| positions | n pos (sent.) | PR | PR/d | r90 | r95 | r99 | r99.9 | r99.9/d | nrank | nrank/ceiling | lam1/tr | log10 tr | ceiling<d |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in block.items():
        if not s.get("n_positions"):
            continue
        L.append(f"| {name} | {s['n_positions']} ({s['n_sentences']}) | {_f(s['pr'], 1)} | {_f(s['pr_over_d'], 3)} | "
                 f"{_f(s['r90'], 1)} | {_f(s['r95'], 1)} | {_f(s['r99'], 1)} | {_f(s['r999'], 1)} | {_f(s['r999_over_d'], 3)} | "
                 f"{_f(s['nrank'], 1)} | {_f(s['nrank_over_ceiling'], 3)} | {_f(s['lam1_share'], 3)} | {_f(s['log_trace'], 2)} | "
                 f"{s['frac_ceiling_below_d']:.2f} |")
    return L


def write_report(res: dict, path: Path, out: Path) -> None:
    d = res["d"]
    L = [f"# S2 what the output reads from the encoder: generated tables ({res['model']}, task `{res['task']}`)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `codebook_geometry/experiments/s2_readout_rank.py "
         f"--phase analyse` from `{_show_path(out)}`. Values: mean [95% CI, cluster bootstrap over sentences]. "
         f"n = {res['n_sentences']} sentences ({res['n_exact_copy']} exact copies), K = {res['K']}, d = {d}.", "",
         "Definitions: PR = (tr F)^2 / tr F^2 of the full spectrum; r_x = eigenvalues carrying x% of tr F; "
         f"nrank = #{{lam_i > {NRANK_TOL:g} lam_1}}; ceiling = min(T (K-1), d) (rank bound of the accumulated "
         "top-K Fisher); lam1/tr = top eigenvalue share.", ""]
    e = res["eps"]
    L += ["## A. Ranks per position type (accumulated Fisher about H)", ""] + _rank_table(res["ranks"], d) + [""]
    L += [f"Dropped mass eps: mean {_f(e['eps_mean'], 4)}, median {e['eps_median']:.4f}, q90 {e['eps_q90']:.4f}, "
          f"max {e['eps_max']:.3f}; steps with eps > 0.05: {e['frac_steps_eps_gt_0.05']:.3f} of {e['n_steps']}. "
          f"T mean {e['T_mean']:.1f} (min {e['T_min']}, max {e['T_max']}); greedy re-check under teacher forcing "
          f"{e['greedy_consistent_mean']:.3f}; outputs ending with EOS {e['frac_finished']:.2f}; "
          f"Fisher seconds per sentence {e['seconds_mean']:.1f}.", ""]
    for nm, blk in res["ranks_by_copy"].items():
        L += [f"Stratum `{nm}`:", ""] + _rank_table(blk, d) + [""]
    if res.get("growth"):
        L += ["### Rank growth with the number of output steps t (partial sums F^(<=t), sentence positions)", "",
              "| t | n sentences | ceiling | PR | r95 | r99 | r99.9 |", "|---|---|---|---|---|---|---|"]
        for r in res["growth"]:
            L.append(f"| {r['t']} | {r['n_sentences']} | {r['ceiling']} | {r['pr']:.1f} | {r['r95']:.1f} | {r['r99']:.1f} | {r['r999']:.1f} |")
        L.append("")
    if res.get("vs_T_cross_sentence"):
        L += ["Across sentences (confounded with sentence length): corr(log T, rank) = " +
              ", ".join(f"{k} {v:.2f}" for k, v in res["vs_T_cross_sentence"].items()), ""]
    if res.get("ksweep"):
        L += ["### K sweep (same outputs, sentence positions)", "",
              "| K | n sent | eps mean | PR | r95 | r99 | r99.9 | nrank | log10 tr |", "|---|---|---|---|---|---|---|---|---|"]
        for r in res["ksweep"]:
            L.append(f"| {r['K']} | {r['n_sentences']} | {r['eps_mean']:.4f} | {_f(r['pr'], 1)} | {_f(r['r95'], 1)} | "
                     f"{_f(r['r99'], 1)} | {_f(r['r999'], 1)} | {_f(r['nrank'], 1)} | {_f(r['log_trace'], 2)} |")
        L.append("")
    kx = res.get("ksweep_extrapolation")
    if kx:
        L += [f"K-sweep extrapolation ({kx['method']}; heuristic): sentence-mean statistic at K = {res['K']}, "
              "intercept at eps = 0, mean ratio intercept / K-main value, mean ratio per doubling of K.", "",
              "| stat | at K main | eps -> 0 | ratio | per doubling |", "|---|---|---|---|---|"]
        for st in ("pr", "r95", "r99", "r999", "nrank"):
            if st in kx:
                x = kx[st]
                L.append(f"| {st} | {x['mean_at_K_main']:.1f} | {x['intercept_eps0']:.1f} | {x['ratio_intercept_over_K_main']:.3f} | "
                         + ", ".join(f"{k}: {v:.3f}" for k, v in x['ratio_per_doubling'].items()) + " |")
        L.append("")
    L += ["## B. Controls: isotropic null and random-init model", ""]
    if res.get("isotropic_null"):
        n = res["isotropic_null"]
        L += [f"Isotropic null (same number of factor rows and row norms, uniform directions; {n['n_positions']} "
              "sentence positions, one draw each):", "",
              "| statistic | observed | isotropic null |", "|---|---|---|",
              f"| PR | {_f(n['pr_obs'], 1)} | {_f(n['pr'], 1)} (analytic {_f(n['pr_analytic'], 1)}) |",
              f"| r95 | {_f(n['r95_obs'], 1)} | {_f(n['r95'], 1)} |",
              f"| r99 | {_f(n['r99_obs'], 1)} | {_f(n['r99'], 1)} |",
              f"| r99.9 | {_f(n['r999_obs'], 1)} | {_f(n['r999'], 1)} |",
              f"| PR obs / null (enrichment) | {_f(n['pr_obs_over_null'], 3)} | 1 |", ""]
    ri = res.get("random_init")
    if ri:
        L += [f"Random-init model (teacher-forced on the trained model's output; {ri['n_sentences']} sentences). "
              f"Covered mass 1 - eps: {ri['eps']['covered_mass_mean']:.4f} (trained: {e['covered_mass_mean']:.4f}).", "",
              "Random init:", ""] + _rank_table(ri["ranks"], d) + ["", "Trained, same sentences:", ""] + \
             _rank_table(ri["trained_same_sentences"], d) + [""]
        if ri.get("paired_diff_trained_minus_random"):
            L += ["Paired (same sentence, position, output) trained - random: " + ", ".join(
                f"{k} {_f(v, 3)}" for k, v in ri["paired_diff_trained_minus_random"].items()), ""]
    rd = res.get("random_init_diagnostics")
    if rd:
        L += ["Why the random-init Fisher is low-rank (same sentences and outputs): effective number of output "
              "tokens exp(H(p_t)) (mean over steps), visible rank per output step r95/T, corr(T, r95) across sentences.", "",
              "| model | n | exp(H) mean | median of per-sentence medians | entropy (nats) | r95 / T | corr(T, r95) |",
              "|---|---|---|---|---|---|---|"]
        for nm, x in rd.items():
            L.append(f"| {nm} | {x['n_sentences']} | {_f(x['eff_tokens_mean'], 2)} | {x['eff_tokens_median_of_medians']:.2f} | "
                     f"{_f(x['entropy_mean_nats'], 2)} | {_f(x['r95_over_T'], 2)} | {x['corr_T_r95']:.2f} |")
        L.append("")
    ss = res["spectrum_shape"]
    names = list(ss["cumulative_share_at_rank"])
    L += ["Normalised spectrum shape: mean cumulative share sum_{i<=r} lam_i / tr F at sentence positions.", "",
          "| r | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for r in SPEC_GRID:
        if r <= d:
            L.append(f"| {r} | " + " | ".join(f"{ss['cumulative_share_at_rank'][n][str(r)]:.3f}" for n in names) + " |")
    for k in ("max_abs_diff_cumulative_trained_vs_random", "max_abs_diff_cumulative_trained_vs_null"):
        if k in ss:
            L.append(f"\n{k}: {ss[k]:.3f}")
    L.append("")
    cv = res.get("covariates") or {}
    if cv:
        L += ["## C. Covariates (sentence positions)", ""]
        for key, title in (("pos_first_piece", "POS (first piece of each word)"), ("pos_word_mean", "POS (mean over a word's pieces)"),
                           ("freq_quintile", "log10 token frequency quintile (first pieces)"),
                           ("relpos_quintile", "relative position quintile (first pieces)"),
                           ("copied", "word copied into the output (1), not (0), punctuation/unaligned (-1); first pieces"),
                           ("exact_copy", "exact-copy sentence (1) vs not (0); all sentence positions"),
                           ("copied_x_exact", "exact-copy sentence / copied word")):
            rows = cv.get(key) or []
            if not rows:
                continue
            col = [c for c in rows[0] if c not in ("n", "n_sentences", "r95", "pr", "log_trace", "trace")][0]
            ys = [y for y in ("r95", "pr", "log_trace", "trace") if y in rows[0]]
            L += [f"{title}:", "", f"| {col} | n | sent | " + " | ".join(ys) + " |", "|---|---|---|" + "---|" * len(ys)]
            for r in rows:
                L.append(f"| {r[col]} | {r['n']} | {r['n_sentences']} | " + " | ".join(_f(r[y], 2) for y in ys) + " |")
            if key + "_edges" in cv:
                L.append(f"\nquintile edges: {np.round(cv[key + '_edges'], 3).tolist()}")
            L.append("")
        for rk, title in (("regression", "OLS (pooled)"), ("regression_fe", "OLS with sentence fixed effects")):
            reg = cv.get(rk) or {}
            if not reg:
                continue
            ys = [y for y in ("log_trace", "r95", "pr") if y in reg and "coef" in reg[y]]
            L += [f"{title}: n = {reg['n']} positions in {reg['n_sentences']} sentences; coefficient [95% cluster-bootstrap CI].", "",
                  "| term | " + " | ".join(ys) + " |", "|---|" + "---|" * len(ys)]
            terms = list(reg[ys[0]]["coef"]) if ys else []
            for t in terms:
                L.append(f"| {t} | " + " | ".join(_f(reg[y]["coef"].get(t), 3) for y in ys) + " |")
            L.append("| R^2 | " + " | ".join(f"{reg[y]['r2']:.3f}" for y in ys) + " |")
            L.append("")
    st = res.get("structure") or {}
    if st:
        L += ["## D. Is the unused part structured?", "",
              f"Outlier coordinates (S5 definition): {res['outliers']['coords_s5_definition']}; final-layer share of "
              f"these: {_f(res['outliers']['final_layer_share_of_s5_coords'], 3)}; final-layer coords with share > 0.02: "
              f"{res['outliers']['coords_final_layer_share_gt_0.02']}. Split-half by sentence: "
              f"{st['split']['n_half_A']} / {st['split']['n_half_B']}.", "",
              "(i) Share of the centred state h_j - mean(other half) in the local visible subspace (enrichment = "
              "observed / r/d; invisible enrichment = (1 - obs) / (1 - r/d)); `noout`: the outlier coordinates "
              "removed from both state and subspace.", "",
              "| thr | n | mean r | visible share | r/d | enrichment vis | invisible enrichment | noout visible | noout r/d' | noout enrichment |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in st.get("variance_in_visible", []):
            L.append(f"| {r['thr']} | {r['n']} | {r['r_mean']:.1f} | {_f(r['frac_visible'], 3)} | {_f(r['expected'], 3)} | "
                     f"{_f(r['enrichment_visible'], 2)} | {_f(r['enrichment_invisible'], 3)} | {_f(r['noout_frac_visible'], 3)} | "
                     f"{_f(r['noout_expected'], 3)} | {_f(r['noout_enrichment_visible'], 2)} |")
        L += ["", "(ii) Overlap of the 95% visible subspace with the top-k PCA subspace of encoder states (other half): "
              "tr(P_vis P_pca)/k, random expectation r/d.", "",
              "| k | noout | n | share of PCA subspace in visible | r/d | enrichment |", "|---|---|---|---|---|---|"]
        for r in st.get("pca_overlap", []):
            L.append(f"| {r['k']} | {r['noout']} | {r['n']} | {_f(r['frac_pca_in_visible'], 3)} | {_f(r['expected'], 3)} | {_f(r['enrichment'], 2)} |")
        if st.get("outlier_overlap"):
            o = st["outlier_overlap"]
            L += ["", f"Outlier coordinates ({o['n_coords']}): mean share of e_i (i outlier) in the 95% visible subspace "
                  f"{_f(o['frac_outlier_energy_in_visible'], 3)}, random {_f(o['expected'], 3)}, enrichment {_f(o['enrichment'], 2)}."]
        L += ["", "(iii) Similarity of 95% visible subspaces (principal angles): mean cos^2 = tr(P1 P2)/min(r1, r2), "
              "Haar baseline max(r1, r2)/d; enrichment = tr(P1 P2) / (r1 r2 / d). Clustered by (first) sentence.", "",
              "| pairs | n | clusters | mean cos^2 | Haar | enrichment | mean r1, r2 |", "|---|---|---|---|---|---|---|"]
        for r in st.get("similarity", []):
            if r["n"]:
                L.append(f"| {r['name']} | {r['n']} | {r['n_clusters']} | {_f(r['mean_cos2'], 3)} | {_f(r['haar_mean_cos2'], 3)} | "
                         f"{_f(r['enrichment_sum_cos2'], 2)} | {r['r1_mean']:.0f}, {r['r2_mean']:.0f} |")
        L.append("")
        te = st.get("top_eigvec")
        if te:
            L += [f"Top Fisher eigenvector v1 ({te['n']} sentence positions): top eigenvalue of the second moment "
                  f"E[v1 v1^T] {_f(te['second_moment_top1_ci'], 3)} (next two {te['second_moment_top3'][1]:.3f}, "
                  f"{te['second_moment_top3'][2]:.3f}; same number of random unit vectors {te['second_moment_top1_null']:.3f}); "
                  f"|cos(v1, h_j)| {_f(te['abs_cos_v1_h'], 3)}; |cos(v1, mean h of other half)| "
                  f"{_f(te['abs_cos_v1_mean_h_other_half'], 3)}; |cos(v1_a, v1_b)| across sentences "
                  f"{te['abs_cos_v1_pairs_across_sentences']:.3f}; random-direction |cos| {te['abs_cos_random_baseline']:.3f}.", ""]
    if res.get("layers"):
        L += ["## E. Per encoder layer (leaf = input of encoder block l; sentence positions)", "",
              "| layer | n sent | PR | r95 | r99 | r99.9 | nrank | log10 tr | H (same sent.) PR | H r95 | H r99.9 | s/sentence |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for lay, b in res["layers"].items():
            s, h = b["ranks"].get("sentence", {}), b["H_same_sentences"].get("sentence", {})
            if not s.get("n_positions"):
                continue
            L.append(f"| {lay} | {b['n_sentences']} | {_f(s['pr'], 1)} | {_f(s['r95'], 1)} | {_f(s['r99'], 1)} | {_f(s['r999'], 1)} | "
                     f"{_f(s['nrank'], 1)} | {_f(s['log_trace'], 2)} | {_f(h.get('pr'), 1)} | {_f(h.get('r95'), 1)} | "
                     f"{_f(h.get('r999'), 1)} | {b['seconds_mean']:.1f} |")
        L.append("")
    L += ["## Sentences", "", "| idx | L | T | overlap | copy | eps mean | s | output |", "|---|---|---|---|---|---|---|---|"]
    for x in res["sentences"][:400]:
        o = x["output"].replace("|", "/")
        L.append(f"| {x['idx']} | {x['L']} | {x['T']} | {x['overlap']:.2f} | {int(x['exact_copy'])} | {x['eps_mean']:.4f} | "
                 f"{x['seconds']:.0f} | {o[:80]} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


# ============================================================================================
# CLI
# ============================================================================================


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", choices=("extract", "analyse", "both"), required=True)
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--task", default="paraphrase_reword")
    ap.add_argument("--n-sentences", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--max-src-tokens", type=int, default=96, help="skip prompts longer than this (cost control)")
    ap.add_argument("--time-budget", type=float, default=None, help="seconds for this extract invocation")
    ap.add_argument("--device", default=None)
    ap.add_argument("--layers", default="", help="e.g. 0,6,11: per-layer pull-back on the first --n-sentences-layers")
    ap.add_argument("--n-sentences-layers", type=int, default=40)
    ap.add_argument("--n-sentences-growth", type=int, default=60,
                    help="first n main sentences also store partial-sum spectra at t in 1,2,4,8,16,32")
    ap.add_argument("--random-init", action="store_true", help="extract the random-init control only")
    ap.add_argument("--k-sweep", action="store_true", help="extract the K sweep only")
    ap.add_argument("--ksweep-values", default="64,128,256")
    ap.add_argument("--n-sentences-ksweep", type=int, default=10)
    ap.add_argument("--cache", default="runs/cg/fisher_cache")
    ap.add_argument("--out", default="runs/cg/s2")
    ap.add_argument("--report", default="report/cg/S2-results-tables.md")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--null-max-positions", type=int, default=600)
    ap.add_argument("--max-types", type=int, default=200, help="token types for the across-sentence similarity")
    ap.add_argument("--count-sentences", type=int, default=20000, help="sentences for the token-frequency count")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.phase in ("extract", "both"):
        run_extract(a)
    if a.phase in ("analyse", "both"):
        run_analyse(a)


if __name__ == "__main__":
    main()

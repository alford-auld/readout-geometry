"""S3: where sense and context variation go (spec section 5 S3; hypotheses H3, H4).

Phases
------
``--phase feasibility``  greedy generation only (no Fisher) on the first ``--feas-n`` design
                         sentences under each candidate task; decides which tasks are kept.
``--phase extract``      per-sentence accumulated Fisher summaries via the shared cache
                         (:mod:`codebook_geometry.extract`); resumable; no analysis work.
``--phase analyse``      reads caches only; writes ``<out>/*.json`` and the markdown tables.

Design (see :mod:`codebook_geometry.wic`)
-----------------------------------------
WiC train, lemma *blocks*: one same-sense and one different-sense record of a lemma = four
occurrences, all four sentences distinct. ``--n-pairs n`` = the first ceil(n/2) blocks (nested).
Target word visible (never masked). Cache: ``<out>/fisher`` for K = 128, ``<out>/fisher_K<K>``
otherwise (the cache recomputes on a K mismatch, so K variants must live in separate roots).

Subspaces and the split-half question
-------------------------------------
For a pair of occurrences (A, B) with states h_A, h_B at the target (first piece primary; mean over
pieces secondary) and delta = h_A - h_B, the visible fraction of delta is measured against

* **own** U(h_A) + U(h_B): the local visible subspaces of the two occurrences themselves
  (spec S3 as written). *In-sample*: the subspace and delta come from the same two forward
  passes, so any tendency of U(h) to contain what is idiosyncratic about h inflates it.
* **cross** U(h_C) + U(h_D): C, D = the other two occurrences of the same lemma in the block
  (different sentences). *Cross-fitted*: the subspace is estimated on data disjoint from delta.
  This is the practical split-half here. A literal split of one position's Fisher (disjoint
  output steps or factor rows) is not available from cached eigen-summaries, and would not
  remove the coupling anyway (both halves are about the same h). Own - cross mixes adaptivity
  bias with genuine context dependence of U; **mis** (the subspace of the same slots of the
  next block, i.e. another lemma) gives the floor for generic, lemma-independent alignment.
* **random**: an r-dimensional Haar subspace (expected fraction r/d exactly) -> *enrichment*
  = fraction / (r/d), reported for every subspace (cross/mis use their own r).
* **pca**: top-r principal directions (r = own dimension) of encoder states at word-initial
  sentence positions of the *other half* of the blocks (block parity), same task: a baseline of
  matching dimension estimated on other data (spec section 7).

Rank-free size: q = delta^T (F_A + F_B) delta / ||delta||^2 / (tr(F_A + F_B) / d)
(own; cross uses F_C + F_D; 1 = an average direction), from the cached spectrum up to 99% of the
trace (a lower bound by at most 1% of the trace).

H3 statistics (per task and condition): (a) geometric-mean enrichment of different-sense delta
(cross-fitted and own) vs 1 — the literal falsification criterion; (b) different - same, paired
within block (same-sense pairs differ only in context: the context-variation control);
(c) q by label and its paired difference; (d) own fraction / PCA fraction; position control
(enrichment by |position difference| and an OLS of log enrichment on label + log(1 + |dpos|) +
same surface form + multi-piece); delta norm and cosine by label; strata by exact copying.

Within-type contextual variation: pairs of occurrences of the same word in different sentences
(WiC: the four cross-record pairs per block, cross-fitted on the remaining two occurrences; S2
cache, if present: content words occurring in >= 2 sentences, cross-fitted on up to two further
occurrences), against a matched reference: the same first occurrence paired with a different word
at the nearest position in the second sentence.

H4: at the same source word (target first piece; also every word-initial sentence position),
principal angles between the visible subspaces under two tasks (mean cos^2 = tr(P1 P2)/min(r1, r2);
random expectation max(r1, r2)/d; also at matched dimension min(r1, r2) using leading
eigenvectors), with noise floors: the same task at K = 64 vs 128 and a second paraphrase template
(``paraphrase_alt``). cos(h_task1, h_task2) is reported: the instruction is part of the encoder
input, so states differ across tasks; the comparison is at the same word, not the same state.

Shuffled-context control (spec section 7; the BERT study's variant): each target word replaces a
random word of an unrelated WiC sentence (:func:`codebook_geometry.wic.shuffled_occurrences`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import stats as S
from ..subspace import orthonormal_rows, pair_decomposition, visible_fraction_np
from ..wic import (STOPWORDS, TypeOcc, align_target, block_occurrences, matched_reference_pairs,
                   prompt_offsets, select_blocks, shuffled_occurrences, within_type_pairs, words_from_tokens)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "runs" / "cg" / "s3"
DEFAULT_REPORT = ROOT / "report" / "cg" / "S3-results-tables.md"
DEFAULT_S2 = ROOT / "runs" / "cg" / "fisher_cache"   # the S2 script's shared cache root
DATA_DIR = ROOT / "data" / "rg"
MODEL = "google/flan-t5-base"
THRS = (90, 95, 99)
CHECK_TASKS = ("paraphrase_reword", "translate_de", "paraphrase_alt")
PARAPHRASE_FAMILY = {"paraphrase_reword", "paraphrase_alt", "paraphrase"}
FEAS_TASKS = ("paraphrase_reword", "correct", "translate_de", "span_sentinel")


# ============================================================================================
# design

def _show_path(p) -> str:
    """Path as printed in reports: relative to the repository root, never absolute."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(Path(__file__).resolve().parents[2]))
    except ValueError:
        return p.name



def load_tokenizer(model: str = MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, local_files_only=True)


def design(condition: str, tokenizer, n_pairs: int | None = None, seed: int = 0, data_dir=DATA_DIR,
           blocks_subset=None):
    """Occurrences of the S3 design (block-major) and the alignment report. WiC train records are
    read with ``readout_geometry.data.load_wic`` from ``<data_dir>/wic/train.jsonl`` (absolute path)."""
    from readout_geometry.data import load_wic

    recs = load_wic("train", data_dir=Path(data_dir))
    blocks, rep = select_blocks(recs, tokenizer, "train", seed, CHECK_TASKS)
    occs = block_occurrences(blocks, n_pairs)
    if blocks_subset is not None:
        keep = set(blocks_subset)
        occs = [o for o in occs if o.block in keep]
    if condition == "shuffled":
        occs = shuffled_occurrences(occs, recs, tokenizer, seed, CHECK_TASKS)
    elif condition != "wic":
        raise ValueError(condition)
    return occs, rep


def cache_root(out: Path, K: int) -> Path:
    return Path(out) / ("fisher" if K == 128 else f"fisher_K{K}")


def parse_seconds(s) -> float | None:
    if s is None:
        return None
    s = str(s).strip().lower()
    m = re.fullmatch(r"([\d.]+)\s*([smh]?)", s)
    if not m:
        raise ValueError(f"bad duration {s!r}")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]


# ============================================================================================
# feasibility (generation only)


def run_feasibility(args) -> dict:
    import torch

    from ..models import load_t5
    from ..tasks import format_prompt, lexical_overlap

    cm = load_t5(args.model, device=args.device, local_files_only=True)
    tok = cm.tokenizer
    occs, _ = design("wic", tok, n_pairs=2 * math.ceil(args.feas_n / 4), seed=args.seed, data_dir=args.data_dir)
    occs = occs[: args.feas_n]
    res = {"n": len(occs), "tasks": {}}
    for task in FEAS_TASKS:
        rows = []
        for oc in occs:
            if task == "span_sentinel":
                prompt = oc.sentence[: oc.end] + " <extra_id_0>" + oc.sentence[oc.end:]
            else:
                prompt = format_prompt(task, oc.sentence)
            ids = torch.as_tensor(tok(prompt)["input_ids"], device=cm.device)[None]
            with torch.no_grad():
                out = cm.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                        num_beams=1, max_new_tokens=args.max_new_tokens)
            raw = tok.decode(out[0], skip_special_tokens=False).replace("<pad>", "").replace("</s>", "").strip()
            txt = tok.decode(out[0], skip_special_tokens=True).strip()
            ov = lexical_overlap(oc.sentence, txt)
            rows.append({"key": oc.key, "sentence": oc.sentence, "output": raw, "n_words": len(txt.split()),
                         "empty": len(txt) == 0, "exact_copy": ov["exact"] == 1.0, "out_in_src": ov["out_in_src"],
                         "sentinel_format": raw.startswith("<extra_id_0>")})
        n = len(rows)
        summ = {"empty": sum(r["empty"] for r in rows) / n,
                "short_le2_words": sum(r["n_words"] <= 2 for r in rows) / n,
                "exact_copy": sum(r["exact_copy"] for r in rows) / n,
                "out_in_src_mean": float(np.nanmean([r["out_in_src"] for r in rows])),
                "sentinel_format": sum(r["sentinel_format"] for r in rows) / n,
                "mean_words": float(np.mean([r["n_words"] for r in rows]))}
        degenerate = summ["empty"] + summ["short_le2_words"] > 0.10 or summ["exact_copy"] > 0.5
        if task == "span_sentinel":
            degenerate = degenerate or summ["sentinel_format"] < 0.5
        summ["kept"] = not degenerate
        res["tasks"][task] = {"summary": summ, "rows": rows}
        print(f"{task:18s} " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in summ.items()), flush=True)
    res["rule"] = ("kept iff (empty + outputs of <= 2 words) <= 10%, exact copies <= 50%, and for span "
                   "corruption >= 50% of outputs in sentinel format")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "feasibility.json").write_text(json.dumps(res, indent=1))
    return res


# ============================================================================================
# extraction


def run_extract(args, cm=None) -> None:
    """Extraction loop; ``cm`` overrides loading ``args.model`` (tests)."""
    from ..extract import fisher_for_text, load_cached
    from ..models import load_t5

    t_start = time.time()
    budget = parse_seconds(args.time_budget)
    if cm is None:
        cm = load_t5(args.model, device=args.device, local_files_only=True)
    tok = cm.tokenizer
    occs, rep = design(args.condition, tok, n_pairs=args.n_pairs, seed=args.seed, data_dir=args.data_dir)
    root = cache_root(args.out, args.K)
    root.mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"design_{args.condition}.json").write_text(json.dumps(
        {"alignment": rep, "n_pairs": args.n_pairs, "occurrences": [o.to_dict() for o in occs]}, indent=1))
    print(f"[s3 extract] condition={args.condition} task={args.task} K={args.K} n_pairs={args.n_pairs} "
          f"-> {len(occs)} sentences; device={cm.device}; cache={root}", flush=True)
    new_times = []
    n_new = n_cached = 0
    for i, oc in enumerate(occs):
        if budget is not None and time.time() - t_start > budget:
            print(f"[s3 extract] time budget {budget:.0f}s reached; stopping before {oc.key} "
                  f"({i}/{len(occs)} done). Re-run the same command to resume.", flush=True)
            break
        prompt, ps, pe = prompt_offsets(args.task, oc.sentence, oc.start, oc.end)
        t0 = time.time()
        sf = load_cached(root, cm, args.task, None, oc.key, K=args.K,
                         max_new_tokens=args.max_new_tokens, prompt=prompt)
        cached = sf is not None
        if not cached:
            sf = fisher_for_text(cm, oc.sentence, task=args.task, key=oc.key, cache_dir=root, K=args.K,
                                 max_new_tokens=args.max_new_tokens, prompt=prompt)
            new_times.append(time.time() - t0)
            n_new += 1
        else:
            n_cached += 1
        span = align_target(tok, sf.prompt, ps, pe, sf.input_ids)
        el = time.time() - t_start
        eta = (np.mean(new_times) * (len(occs) - i - 1)) if new_times else float("nan")
        print(f"[{i + 1}/{len(occs)}] {oc.key} {args.task} L={sf.L} T={sf.T} "
              f"{'cached' if cached else f'{new_times[-1]:.1f}s'} copy={int(sf.exact_copy)} "
              f"r95@target={int(sf.ranks[95][span.first]) if span.ok else -1} "
              f"align={'ok' if span.ok else span.reason} elapsed={el / 60:.1f}m eta={eta / 60:.1f}m", flush=True)
    print(f"[s3 extract] done: {n_new} computed, {n_cached} cached; "
          f"mean {np.mean(new_times) if new_times else float('nan'):.1f}s per new sentence; "
          f"wall {(time.time() - t_start) / 60:.1f} min", flush=True)


# ============================================================================================
# loading caches -> compact per-position data


@dataclass
class PosData:
    """What the analysis needs about one encoder position of one cached sentence."""

    h: np.ndarray            # (d,) float64
    V: np.ndarray            # (r99, d) float32, orthonormal rows, nested leading spans
    ranks: dict              # {thr: r}
    lam: np.ndarray          # (r99,) float64 eigenvalues matching V
    trace: float

    def basis(self, thr: int) -> np.ndarray:
        return self.V[: self.ranks[thr]]

    def quad(self, u: np.ndarray) -> float:
        """u^T F u from the stored spectrum (unit u)."""
        c = self.V.astype(np.float64) @ u
        return float(np.sum(self.lam[: len(c)] * c ** 2))


def pos_data(sf, j: int) -> PosData:
    V = sf.V[j].astype(np.float32)
    return PosData(np.asarray(sf.H[j], dtype=np.float64), V, {t: int(sf.ranks[t][j]) for t in THRS},
                   np.asarray(sf.lam[j], dtype=np.float64)[: V.shape[0]], float(sf.trace[j]))


@dataclass
class End:
    """One end of a pair: the pieces of one word occurrence (first piece = primary)."""

    key: str
    pieces: list             # [PosData]
    spos: int                # first piece's offset from the sentence start (tokens)
    meta: dict = field(default_factory=dict)

    def h(self, variant: str = "first") -> np.ndarray:
        return self.pieces[0].h if variant == "first" else np.mean([p.h for p in self.pieces], 0)

    def bases(self, thr: int, variant: str = "first") -> list:
        return [self.pieces[0].basis(thr)] if variant == "first" else [p.basis(thr) for p in self.pieces]

    @property
    def multi(self) -> bool:
        return len(self.pieces) > 1


@dataclass
class SentMeta:
    key: str
    block: int
    exact_copy: bool
    overlap: float
    out_text: str
    T: int
    L: int
    prefix_len: int
    eps_mean: float
    seconds: float
    tokens: list
    pos_type: np.ndarray
    words: list              # words_from_tokens output
    Hwords: np.ndarray       # (n_words, d) states at word-initial pieces (PCA pool)


def _load_sf(root, model, task, key, K):
    from ..extract import load_cached

    return load_cached(root, model, task, None, key, K=K)


def load_set(root: Path, model: str, task: str, K: int, occs, tokenizer, extra_positions=None,
             verbose: bool = True):
    """Load cached sentences of ``occs`` (one per occurrence). Returns ``(ends, metas, fails)``:
    ``ends[key]`` = End at the target, ``metas[key]`` = SentMeta, ``fails`` = {key: reason}.
    ``extra_positions(key, words) -> list[int]``: further (word-initial) positions to keep as
    single-piece Ends under ``ends[(key, pos)]``."""
    ends, metas, fails = {}, {}, {}
    t0 = time.time()
    for i, oc in enumerate(occs):
        sf = _load_sf(root, model, task, oc.key, K)
        if sf is None:
            fails[oc.key] = "missing"
            continue
        prompt, ps, pe = prompt_offsets(task, oc.sentence, oc.start, oc.end)
        if sf.prompt != prompt:
            fails[oc.key] = "prompt_mismatch"
            continue
        span = align_target(tokenizer, sf.prompt, ps, pe, sf.input_ids)
        if not span.ok:
            fails[oc.key] = span.reason
            continue
        words = words_from_tokens(sf.tokens, sf.pos_type)
        pl = int(sf.prefix_len)
        ends[oc.key] = End(oc.key, [pos_data(sf, j) for j in span.positions], span.first - pl,
                           {"lemma": oc.lemma, "label": oc.label, "block": oc.block, "slot": oc.slot,
                            "surface": oc.surface.lower(), "word_index": next(
                                (w["index"] for w in words if w["first"] == span.first), -1)})
        metas[oc.key] = SentMeta(oc.key, oc.block, bool(sf.exact_copy), float(sf.overlap), sf.out_text, sf.T, sf.L, pl,
                                 float(np.mean(sf.eps)) if sf.T else float("nan"),
                                 float(sf.meta.get("seconds", float("nan"))), list(sf.tokens),
                                 np.asarray(sf.pos_type), words,
                                 np.asarray(sf.H, dtype=np.float64)[[w["first"] for w in words]]
                                 if words else np.zeros((0, sf.d)))
        if extra_positions is not None:
            for j in extra_positions(oc.key, words):
                if (oc.key, j) not in ends:
                    ends[(oc.key, j)] = End(oc.key, [pos_data(sf, j)], j - pl)
        if verbose and (i + 1) % 50 == 0:
            print(f"  loaded {i + 1}/{len(occs)} ({time.time() - t0:.0f}s)", flush=True)
    return ends, metas, fails


def complete_blocks(occs, ok_keys) -> list[int]:
    by_b = defaultdict(list)
    for o in occs:
        by_b[o.block].append(o.key in ok_keys)
    return sorted(b for b, v in by_b.items() if len(v) == 4 and all(v))


def cached_keys(root: Path, model: str, task: str) -> set:
    from ..extract import cache_path

    d = cache_path(root, model, task, None, "x").parent
    return {p.stem for p in d.glob("*.npz")} if d.exists() else set()


# ============================================================================================
# pair statistics


def _frac(delta, bases) -> tuple[float, int]:
    W = orthonormal_rows(np.vstack(bases)) if bases else np.zeros((0, delta.size))
    return (visible_fraction_np(delta, W) if W.shape[0] else float("nan")), int(W.shape[0])


class PCABasis:
    """Eigenvectors (descending variance) of the covariance of a pool of states."""

    def __init__(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.n = len(X)
        if self.n < 2:
            self.E = None
            return
        Xc = X - X.mean(0)
        C = Xc.T @ Xc / (self.n - 1)
        ev, Q = np.linalg.eigh(0.5 * (C + C.T))
        self.E = Q[:, ::-1].T                    # (d, d) rows

    def frac(self, delta, r: int) -> float:
        if self.E is None or r <= 0:
            return float("nan")
        return visible_fraction_np(delta, self.E[:r])


def pair_stats(A: End, B: End, cross=(), mis=(), pca: PCABasis | None = None,
               variants=("first", "mean")) -> dict:
    """Decomposition of delta = h_A - h_B (module docstring). Keys ``<variant>_<stat>[_<thr>]``."""
    out = {"dspos": abs(A.spos - B.spos), "multi": bool(A.multi or B.multi)}
    for var in variants:
        if var == "mean" and not out["multi"]:
            continue
        ha, hb = A.h(var), B.h(var)
        delta = ha - hb
        n = float(np.linalg.norm(delta))
        d = delta.size
        out[f"{var}_norm"] = n
        out[f"{var}_rel_norm"] = n / (0.5 * (np.linalg.norm(ha) + np.linalg.norm(hb)))
        out[f"{var}_cos"] = float(ha @ hb / (np.linalg.norm(ha) * np.linalg.norm(hb)))
        if n == 0:
            out[f"{var}_zero"] = True
            continue
        for t in THRS:
            pdc = pair_decomposition(delta, np.vstack(A.bases(t, var)), np.vstack(B.bases(t, var)))
            out[f"{var}_own_frac_{t}"] = pdc["frac"]
            out[f"{var}_own_r_{t}"] = pdc["r"]
            out[f"{var}_own_enr_{t}"] = pdc["enrichment"]
            out[f"{var}_own_p_{t}"] = pdc.get("p_greater", float("nan"))
            for name, ends in (("cross", cross), ("mis", mis)):
                if ends:
                    f, r = _frac(delta, [b for e in ends for b in e.bases(t, var)])
                    out[f"{var}_{name}_frac_{t}"] = f
                    out[f"{var}_{name}_r_{t}"] = r
                    out[f"{var}_{name}_enr_{t}"] = f / (r / d) if r else float("nan")
            if pca is not None:
                f = pca.frac(delta, pdc["r"])
                out[f"{var}_pca_frac_{t}"] = f
                out[f"{var}_pca_enr_{t}"] = f / (pdc["r"] / d) if pdc["r"] else float("nan")
                out[f"{var}_vis_over_pca_{t}"] = pdc["frac"] / f if f > 0 else float("nan")
        if var == "first":
            u = delta / n
            for name, ends in (("own", (A, B)), ("cross", cross), ("mis", mis)):
                if ends:
                    tr = sum(e.pieces[0].trace for e in ends)
                    q = sum(e.pieces[0].quad(u) for e in ends)
                    out[f"q_{name}"] = q / (tr / d) if tr > 0 else float("nan")
    return out


# ============================================================================================
# summaries


def _gm(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.exp(np.mean(np.log(v)))) if len(v) else float("nan")


def _mean(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if len(v) else float("nan")


def summarize(values, groups=None, kind: str = "gm", n_boot: int = 2000, seed: int = 0) -> dict:
    """Point estimate and cluster-bootstrap 95% CI. kind: gm (geometric mean of positive values),
    mean, median. NaNs (and non-positive values for gm) are dropped first."""
    v = np.asarray(values, dtype=np.float64)
    g = None if groups is None else np.asarray(groups)
    ok = np.isfinite(v) & ((v > 0) if kind == "gm" else True)
    v = v[ok]
    g = None if g is None else g[ok]
    stat = {"gm": _gm, "mean": _mean, "median": lambda x: float(np.median(x)) if len(x) else float("nan")}[kind]
    if len(v) == 0:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "clusters": 0}
    if len(v) < 3 or (g is not None and len(np.unique(g)) < 3):
        e = stat(v)
        return {"est": e, "lo": float("nan"), "hi": float("nan"), "n": int(len(v)),
                "clusters": int(len(np.unique(g))) if g is not None else int(len(v))}
    ci = S.bootstrap_ci(v, stat=stat, n_boot=n_boot, seed=seed, groups=g)
    return {"est": ci.estimate, "lo": ci.lo, "hi": ci.hi, "n": int(len(v)),
            "clusters": int(len(np.unique(g))) if g is not None else int(len(v))}


def ols_boot(y, X, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """OLS coefficients with a cluster-bootstrap 95% CI per coefficient.

    A non-intercept column that is constant in the sample (e.g. no multi-piece pairs) is not
    estimable: its coefficient and CI are NaN. In a bootstrap replicate where a column is constant,
    that coefficient is NaN for the replicate (the min-norm solution would report 0); CIs use the
    remaining replicates, and ``n_boot_valid`` counts them per coefficient."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    ok = np.isfinite(y) & np.all(np.isfinite(X), 1)
    y, X, g = y[ok], X[ok], np.asarray(groups)[ok]
    p = X.shape[1]
    nan = float("nan")
    if len(y) <= p + 1:
        return {"coef": [nan] * p, "lo": [nan] * p, "hi": [nan] * p, "n": int(len(y)), "n_boot_valid": [0] * p}

    def fit(idx):
        Xi, yi = X[idx], y[idx]
        var = np.ptp(Xi, 0) > 0
        var[0] = True                                    # intercept
        b = np.full(p, np.nan)
        b[var] = np.linalg.lstsq(Xi[:, var], yi, rcond=None)[0]
        return b

    beta = fit(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    from readout_geometry.stats import _resample_indices
    B = np.array([fit(i) for i in _resample_indices(len(y), n_boot, rng, g)])
    lo, hi, nv = [], [], []
    for k in range(p):
        b = B[:, k][np.isfinite(B[:, k])]
        nv.append(int(len(b)))
        q = np.quantile(b, [0.025, 0.975]) if len(b) and np.isfinite(beta[k]) else (nan, nan)
        lo.append(float(q[0]))
        hi.append(float(q[1]))
    return {"coef": [float(c) for c in beta], "lo": lo, "hi": hi, "n": int(len(y)), "n_boot_valid": nv}


# ============================================================================================
# analyses


def wic_pairs(occs, ends, metas, n_boot: int):
    """Per-pair rows for the two WiC pairs of every complete block."""
    blocks = defaultdict(dict)
    for o in occs:
        if o.key in ends:
            blocks[o.block][o.slot] = o
    full = sorted(b for b, s in blocks.items() if len(s) == 4)
    if not full:
        return [], full
    # PCA pools by block parity (fit on the other half)
    pool = {0: [], 1: []}
    for b in full:
        for s in range(4):
            pool[b % 2].append(metas[blocks[b][s].key].Hwords)
    pcas = {p: PCABasis(np.vstack(pool[1 - p]) if pool[1 - p] else np.zeros((0, 1))) for p in (0, 1)}
    rows = []
    for k, b in enumerate(full):
        nb = full[(k + 1) % len(full)] if len(full) > 1 else None
        for (sa, sb, sc, sd) in ((0, 1, 2, 3), (2, 3, 0, 1)):
            A, B = ends[blocks[b][sa].key], ends[blocks[b][sb].key]
            cross = [ends[blocks[b][sc].key], ends[blocks[b][sd].key]]
            mis = [ends[blocks[nb][sa].key], ends[blocks[nb][sb].key]] if nb is not None and nb != b else []
            st = pair_stats(A, B, cross, mis, pcas[b % 2])
            ma, mb = metas[A.key], metas[B.key]
            st.update({"block": b, "lemma": A.meta["lemma"], "label": int(blocks[b][sa].label),
                       "key_a": A.key, "key_b": B.key, "same_surface": A.meta["surface"] == B.meta["surface"],
                       "copy_any": bool(ma.exact_copy or mb.exact_copy),
                       "overlap_mean": 0.5 * (ma.overlap + mb.overlap),
                       "r95_a": A.pieces[0].ranks[95], "r95_b": B.pieces[0].ranks[95]})
            rows.append(st)
    return rows, full


def h3_summary(rows, n_boot: int) -> dict:
    """H3 statistics (a)-(d), position, norms, strata (module docstring)."""
    if not rows:
        return {}
    lab = np.array([r["label"] for r in rows])
    grp = np.array([r["lemma"] for r in rows])
    col = lambda k, rs=rows: np.array([r.get(k, np.nan) for r in rs], dtype=np.float64)  # noqa: E731
    out = {"n_pairs": len(rows), "n_blocks": len({r["block"] for r in rows})}
    # (a) enrichment by label, subspace source, threshold; (c) q; (d) vis/pca
    by = {}
    for name, sel in (("diff", lab == 0), ("same", lab == 1)):
        d = {}
        for src in ("own", "cross", "mis", "pca"):
            for t in THRS:
                d[f"{src}_enr_{t}"] = summarize(col(f"first_{src}_enr_{t}")[sel], grp[sel], "gm", n_boot)
                d[f"{src}_frac_{t}"] = summarize(col(f"first_{src}_frac_{t}")[sel], grp[sel], "mean", n_boot)
        for t in THRS:
            d[f"own_r_{t}"] = summarize(col(f"first_own_r_{t}")[sel], grp[sel], "median", n_boot)
            d[f"vis_over_pca_{t}"] = summarize(col(f"first_vis_over_pca_{t}")[sel], grp[sel], "gm", n_boot)
            d[f"mean_own_enr_{t}"] = summarize(col(f"mean_own_enr_{t}")[sel], grp[sel], "gm", n_boot)
            d[f"mean_cross_enr_{t}"] = summarize(col(f"mean_cross_enr_{t}")[sel], grp[sel], "gm", n_boot)
        for q in ("q_own", "q_cross", "q_mis"):
            d[q] = summarize(col(q)[sel], grp[sel], "gm", n_boot)
        for k in ("first_norm", "first_rel_norm", "first_cos"):
            d[k] = summarize(col(k)[sel], grp[sel], "mean", n_boot)
        d["n"] = int(sel.sum())
        by[name] = d
    out["by_label"] = by
    # (b) paired within block: diff - same of log statistics
    pairs = defaultdict(dict)
    for r in rows:
        pairs[r["block"]][r["label"]] = r
    blks = [b for b, v in pairs.items() if 0 in v and 1 in v]
    paired = {}
    for k in [f"first_{s}_enr_{t}" for s in ("own", "cross", "mis", "pca") for t in THRS] + \
             ["q_own", "q_cross", "first_vis_over_pca_95"]:
        a = np.array([pairs[b][0].get(k, np.nan) for b in blks], float)
        c = np.array([pairs[b][1].get(k, np.nan) for b in blks], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.log(a) - np.log(c)
        paired[k] = summarize(dl, np.array(blks), "mean", n_boot)
    for k in ("first_norm", "first_cos"):
        a = np.array([pairs[b][0].get(k, np.nan) for b in blks], float)
        c = np.array([pairs[b][1].get(k, np.nan) for b in blks], float)
        paired[k] = summarize(a - c, np.array(blks), "mean", n_boot)
    out["paired_diff_minus_same"] = paired
    # position control
    dpos = col("dspos")
    bins = [(0, 2), (3, 5), (6, 10), (11, 10 ** 6)]
    pos = {}
    for lo, hi in bins:
        sel = (dpos >= lo) & (dpos <= hi)
        pos[f"{lo}-{hi if hi < 10 ** 6 else 'inf'}"] = {
            nm: summarize(col("first_own_enr_95")[sel & s], grp[sel & s], "gm", n_boot)
            for nm, s in (("diff", lab == 0), ("same", lab == 1))}
        pos[f"{lo}-{hi if hi < 10 ** 6 else 'inf'}"].update({
            f"cross_{nm}": summarize(col("first_cross_enr_95")[sel & s], grp[sel & s], "gm", n_boot)
            for nm, s in (("diff", lab == 0), ("same", lab == 1))})
    out["by_dpos"] = pos
    X = np.column_stack([np.ones(len(rows)), (lab == 0).astype(float), np.log1p(dpos),
                         col("same_surface"), col("multi")])
    blk = np.array([r["block"] for r in rows])
    with np.errstate(divide="ignore"):
        out["ols_own_95"] = ols_boot(np.log(col("first_own_enr_95")), X, blk, n_boot)
        out["ols_cross_95"] = ols_boot(np.log(col("first_cross_enr_95")), X, blk, n_boot)
    out["ols_terms"] = ["intercept", "different_sense", "log1p_abs_dpos", "same_surface", "multi_piece"]
    # strata
    strata = {}
    for nm, sel in (("no_copy", ~col("copy_any").astype(bool)), ("any_copy", col("copy_any").astype(bool)),
                    ("same_surface", col("same_surface").astype(bool)),
                    ("diff_surface", ~col("same_surface").astype(bool)),
                    ("single_piece", ~col("multi").astype(bool))):
        strata[nm] = {lb: {f"{s}_enr_95": summarize(col(f"first_{s}_enr_95")[sel & (lab == v)],
                                                    grp[sel & (lab == v)], "gm", n_boot)
                           for s in ("own", "cross")} for lb, v in (("diff", 0), ("same", 1))}
    out["strata"] = strata
    return out


def within_type_wic(occs, ends, metas, full_blocks, n_boot: int, seed: int = 0):
    """Cross-record pairs of the same lemma (4 per block), cross-fitted on the other two
    occurrences, with matched different-word references from the same WiC sentences."""
    # pos = -1 marks "the target occurrence" (looked up in ``ends`` by key)
    tocc = [TypeOcc(o.key, -1, o.lemma, ends[o.key].spos, o.lemma, {"slot": o.slot, "block": o.block})
            for o in occs if o.block in set(full_blocks) and o.key in ends]
    pairs = within_type_pairs(tocc, n_cross=2, seed=seed,
                              pair_filter=lambda a, b: (a.extra["slot"] < 2) != (b.extra["slot"] < 2))
    # reference pool: content words of the WiC sentences (not the target)
    pool = []
    for o in tocc:
        m = metas[o.sid]
        tgt_first = ends[o.sid].spos + m.prefix_len
        for w in m.words:
            if w["first"] != tgt_first and w["word"] not in STOPWORDS and len(w["word"]) >= 3:
                pool.append(TypeOcc(o.sid, w["first"], w["word"], w["first"] - m.prefix_len, w["word"]))
    refs = matched_reference_pairs(pairs, tocc, pool, seed=seed)
    return pairs, refs, tocc, pool


def within_rows(pairs, refs, tocc, pool, get_end, pca_for, kind_source: str):
    rows = []
    for p, rf in zip(pairs, refs):
        A, B = get_end(tocc[p["a"]]), get_end(tocc[p["b"]])
        if A is None or B is None:
            continue
        cross = [e for e in (get_end(tocc[c]) for c in p["cross"]) if e is not None]
        st = pair_stats(A, B, cross, (), pca_for(tocc[p["a"]], tocc[p["b"]]), variants=("first",))
        st.update({"kind": "within", "source": kind_source, "word": p["word"], "group": p["group"],
                   "key_a": A.key, "key_b": B.key, "pid": len(rows)})
        if rf["x"] is not None:
            X = get_end(pool[rf["x"]])
            cr = [e for e in [get_end(tocc[c]) for c in rf["cross_a"]] + [get_end(pool[c]) for c in rf["cross_x"]]
                  if e is not None]
            if X is not None:
                sr = pair_stats(A, X, cr if len(cr) == 2 else (), (), pca_for(tocc[p["a"]], pool[rf["x"]]),
                                variants=("first",))
                for k, v in sr.items():
                    st[f"ref_{k}"] = v
                st["ref_word"] = pool[rf["x"]].word
                st["ref_dpos_match"] = rf["dpos_match"]
        rows.append(st)
    return rows


def within_summary(rows, n_boot: int) -> dict:
    if not rows:
        return {}
    g = np.array([r["group"] for r in rows])
    col = lambda k: np.array([r.get(k, np.nan) for r in rows], dtype=np.float64)  # noqa: E731
    out = {"n_pairs": len(rows), "n_types": int(len(set(g))),
           "n_with_ref": int(np.isfinite(col("ref_first_own_enr_95")).sum())}
    for pre, nm in (("", "within"), ("ref_", "reference")):
        d = {}
        for s in ("own", "cross", "pca"):
            for t in THRS:
                d[f"{s}_enr_{t}"] = summarize(col(f"{pre}first_{s}_enr_{t}"), g, "gm", n_boot)
        d["q_own"] = summarize(col(f"{pre}q_own"), g, "gm", n_boot)
        d["q_cross"] = summarize(col(f"{pre}q_cross"), g, "gm", n_boot)
        d["norm"] = summarize(col(f"{pre}first_norm"), g, "mean", n_boot)
        d["cos"] = summarize(col(f"{pre}first_cos"), g, "mean", n_boot)
        d["dspos"] = summarize(col(f"{pre}dspos"), g, "mean", n_boot)
        out[nm] = d
    paired = {}
    for k in [f"first_{s}_enr_{t}" for s in ("own", "cross") for t in THRS] + ["q_own", "q_cross"]:
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.log(col(k)) - np.log(col(f"ref_{k}"))
        paired[k] = summarize(dl, g, "mean", n_boot)
    out["paired_within_minus_ref_log"] = paired
    return out


# ---- S2 cache (general sentences), read if present


def s2_within(s2_root: Path, model: str, n_boot: int, wic_pca: PCABasis | None, seed: int = 0,
              max_pairs_per_type: int = 3, max_sentences: int | None = None):
    from ..extract import cache_path

    d = cache_path(s2_root, model, "paraphrase_reword", None, "x").parent
    files = sorted(d.glob("*.npz")) if d.exists() else []
    if max_sentences:
        files = files[:max_sentences]
    if not files:
        return None
    # pass 1: tokens only (cheap, lazy npz members)
    tocc, info = [], {}
    for f in files:
        try:
            with np.load(f, allow_pickle=False) as z:
                toks = [str(t) for t in z["tokens"]]
                pt = np.asarray(z["pos_type"]) if "pos_type" in z.files else None
                pl = int(z["prefix_len"])
        except Exception:
            continue
        ws = words_from_tokens(toks, pt, pl)
        info[f.stem] = pl
        seen = set()
        for w in ws:
            if w["word"] in STOPWORDS or len(w["word"]) < 3 or w["word"] in seen:
                continue
            seen.add(w["word"])           # one occurrence per sentence and type
            tocc.append(TypeOcc(f.stem, w["first"], w["word"], w["first"] - pl, w["word"]))
    pairs = within_type_pairs(tocc, max_pairs_per_type=max_pairs_per_type, n_cross=2, seed=seed)
    refs = matched_reference_pairs(pairs, tocc, None, seed=seed)
    need = defaultdict(set)
    for p, rf in zip(pairs, refs):
        for i in [p["a"], p["b"], *p["cross"], *rf["cross_a"]]:
            need[tocc[i].sid].add(tocc[i].pos)
        if rf["x"] is not None:
            for i in [rf["x"], *rf["cross_x"]]:
                need[tocc[i].sid].add(tocc[i].pos)
    ends = {}
    for sid, poss in need.items():
        sf = _load_sf(s2_root, model, "paraphrase_reword", sid, None)
        if sf is None:
            continue
        for j in poss:
            ends[(sid, j)] = End(sid, [pos_data(sf, j)], j - int(sf.prefix_len))
    get = lambda o: ends.get((o.sid, o.pos))  # noqa: E731
    rows = within_rows(pairs, refs, tocc, tocc, get, lambda a, b: wic_pca, "s2")
    return {"rows": rows, "summary": within_summary(rows, n_boot), "n_sentences": len(info)}


# ---- H4: task comparisons


def task_pair_kind(ta: str, Ka: int, tb: str, Kb: int) -> str:
    if ta == tb:
        return "floor_K" if Ka != Kb else "identical"
    if ta in PARAPHRASE_FAMILY and tb in PARAPHRASE_FAMILY:
        return "floor_template"
    return "cross_task"


def compare_tasks(setA, setB, occs, model, tokenizer, d_hint: int = 768) -> list[dict]:
    """Per (sentence, word-initial position) comparison of the visible subspaces of two cached sets.
    ``setX`` = (root, task, K). Positions are matched by offset from the sentence start (same tokens)."""
    (ra, ta, Ka), (rb, tb, Kb) = setA, setB
    rows = []
    for oc in occs:
        sa = _load_sf(ra, model, ta, oc.key, Ka)
        sb = _load_sf(rb, model, tb, oc.key, Kb)
        if sa is None or sb is None:
            continue
        pa, psa, pea = prompt_offsets(ta, oc.sentence, oc.start, oc.end)
        span = align_target(tokenizer, sa.prompt, psa, pea, sa.input_ids)
        if not span.ok:
            continue
        pla, plb = int(sa.prefix_len), int(sb.prefix_len)
        d = sa.d
        cand = [(w["first"], w["word"]) for w in words_from_tokens(sa.tokens, sa.pos_type)]
        if span.first not in {c[0] for c in cand}:
            cand.append((span.first, oc.surface.lower()))
        for ja, wword in cand:
            jb = ja - pla + plb
            if not (0 <= jb < sb.L) or sa.tokens[ja] != sb.tokens[jb]:
                continue
            r = {"key": oc.key, "lemma": oc.lemma, "target": ja == span.first, "word": wword, "pos": int(ja - pla),
                 "no_copy": not (sa.exact_copy or sb.exact_copy),
                 "cos_h": float(np.dot(sa.H[ja].astype(float), sb.H[jb].astype(float))
                                / (np.linalg.norm(sa.H[ja].astype(float)) * np.linalg.norm(sb.H[jb].astype(float))))}
            for t in (THRS if r["target"] else (95,)):
                r.update(subspace_overlap(sa.basis(ja, t), sb.basis(jb, t), sa.V[ja], sb.V[jb], t, d))
            rows.append(r)
    return rows


def subspace_overlap(Va, Vb, Va_full, Vb_full, t: int, d: int) -> dict:
    """Principal-angle summaries of span(Va) vs span(Vb) (orthonormal rows), as in
    :func:`codebook_geometry.subspace.principal_angles`: mean cos² = ||Va Vb^T||_F² / min(r1, r2),
    top-1 cos = ||Va Vb^T||_2; plus the matched-dimension version (leading min(r1, r2) rows of the
    full nested bases) and the random expectations max(r1, r2)/d and min/d."""
    r1, r2 = Va.shape[0], Vb.shape[0]
    m = min(r1, r2)
    nan = float("nan")
    if m == 0:
        return {f"mc2_{t}": nan, f"base_{t}": nan, f"enr_{t}": nan, f"mc2_matched_{t}": nan,
                f"enr_matched_{t}": nan, f"cos_top1_{t}": nan, f"r1_{t}": r1, f"r2_{t}": r2}
    M = np.asarray(Va, float) @ np.asarray(Vb, float).T
    mc2 = float(np.sum(M ** 2) / m)
    top1 = float(min(1.0, np.linalg.norm(M, 2)))
    Mm = np.asarray(Va_full[:m], float) @ np.asarray(Vb_full[:m], float).T
    mcm = float(np.sum(Mm ** 2) / m)
    base = max(r1, r2) / d
    return {f"mc2_{t}": mc2, f"base_{t}": base, f"enr_{t}": mc2 / base, f"mc2_matched_{t}": mcm,
            f"enr_matched_{t}": mcm / (m / d), f"cos_top1_{t}": top1, f"r1_{t}": r1, f"r2_{t}": r2}


def compare_summary(rows, n_boot: int) -> dict:
    out = {}
    for scope in ("target", "target_no_copy", "all_words"):
        rs = {"target": [r for r in rows if r["target"]],
              "target_no_copy": [r for r in rows if r["target"] and r.get("no_copy")],
              "all_words": rows}[scope]
        if not rs:
            continue
        g = np.array([r["lemma"] for r in rs])
        col = lambda k: np.array([r.get(k, np.nan) for r in rs], dtype=np.float64)  # noqa: E731
        d = {"n": len(rs), "cos_h": summarize(col("cos_h"), g, "mean", n_boot)}
        for t in (THRS if scope.startswith("target") else (95,)):
            d[f"mc2_{t}"] = summarize(col(f"mc2_{t}"), g, "mean", n_boot)
            d[f"base_{t}"] = summarize(col(f"base_{t}"), g, "mean", n_boot)
            d[f"enr_{t}"] = summarize(col(f"enr_{t}"), g, "gm", n_boot)
            d[f"mc2_matched_{t}"] = summarize(col(f"mc2_matched_{t}"), g, "mean", n_boot)
            d[f"cos_top1_{t}"] = summarize(col(f"cos_top1_{t}"), g, "mean", n_boot)
            d[f"r1_{t}"] = float(np.nanmedian(col(f"r1_{t}")))
            d[f"r2_{t}"] = float(np.nanmedian(col(f"r2_{t}")))
        out[scope] = d
    return out


def paired_compare(rows_x, rows_floor, n_boot: int) -> dict:
    """Cross-task minus floor on common (key, word position, word) rows."""
    idx = {(r["key"], r["pos"], r["target"]): r for r in rows_floor}
    out = {}
    for scope in ("target", "target_no_copy", "all_words"):
        a, b, g = [], [], []
        for r in rows_x:
            if scope.startswith("target") and not r["target"]:
                continue
            f = idx.get((r["key"], r["pos"], r["target"]))
            if f is None or (scope == "target_no_copy" and not (r.get("no_copy") and f.get("no_copy"))):
                continue
            a.append(r)
            b.append(f)
            g.append(r["lemma"])
        if not a:
            continue
        d = {"n": len(a)}
        keys = ["mc2_95", "mc2_matched_95", "cos_h"] + (["mc2_90", "mc2_99"] if scope.startswith("target") else [])
        for k in keys:
            d[k] = summarize(np.array([x.get(k, np.nan) for x in a], float) - np.array([y.get(k, np.nan) for y in b], float),
                             np.array(g), "mean", n_boot)
        out[scope] = d
    return out


# ============================================================================================
# analyse driver


def discover_sets(out: Path, model: str) -> list[tuple]:
    """(root, task, K) for every task directory under the K roots."""
    from ..extract import model_tag

    sets = []
    for root in sorted(Path(out).glob("fisher*")):
        m = re.fullmatch(r"fisher(?:_K(\d+))?", root.name)
        if not m:
            continue
        K = int(m.group(1)) if m.group(1) else 128
        mdir = root / model_tag(model)
        if not mdir.exists():
            continue
        for tdir in sorted(mdir.iterdir()):
            if (tdir / "H").exists() and any((tdir / "H").glob("*.npz")):
                sets.append((root, tdir.name, K))
    return sets


def _fmt(s, digits: int = 3) -> str:
    if not isinstance(s, dict):
        return "–" if s is None or (isinstance(s, float) and not np.isfinite(s)) else f"{s:.{digits}g}"
    e = s.get("est", float("nan"))
    if not np.isfinite(e):
        return "–"
    if np.isfinite(s.get("lo", np.nan)):
        return f"{e:.{digits}g} [{s['lo']:.{digits}g}, {s['hi']:.{digits}g}]"
    return f"{e:.{digits}g} (n={s.get('n', 0)}, no CI)"


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def run_analyse(args) -> dict:
    out = Path(args.out)
    tok = load_tokenizer(getattr(args, "tokenizer", None) or MODEL)
    sets = discover_sets(out, args.model)
    print(f"[s3 analyse] cached sets: {[(r.name, t, K) for r, t, K in sets]}", flush=True)
    wic_all, align_rep = design("wic", tok, None, args.seed, args.data_dir)
    results = {"model": args.model, "alignment": align_rep, "sets": {}, "within": {}, "tasks": {},
               "shuffled_vs_wic": {}}
    feas = out / "feasibility.json"
    if feas.exists():
        results["feasibility"] = {k: v["summary"] for k, v in json.loads(feas.read_text())["tasks"].items()}
    per_set_occs = {}
    wic_pca_reword = None
    for root, task, K in sets:
        keys = cached_keys(root, args.model, task)
        for cond in ("wic", "shuffled"):
            # map shuffled keys back to WiC occurrences
            pref = "wic-" if cond == "wic" else f"shuf{args.seed}-"
            ok = {o.key for o in wic_all if (pref + o.key[4:]) in keys}
            blocks = complete_blocks(wic_all, ok)
            if not blocks:
                continue
            occs = [o for o in wic_all if o.block in set(blocks)]
            if cond == "shuffled":
                occs, _ = design("shuffled", tok, None, args.seed, args.data_dir, blocks_subset=blocks)
            name = f"{cond}/{task}/K{K}"
            print(f"[s3 analyse] {name}: {len(blocks)} complete blocks", flush=True)
            ends, metas, fails = load_set(root, args.model, task, K, occs, tok)
            rows, full = wic_pairs(occs, ends, metas, args.n_boot)
            per_set_occs[(cond, task, K)] = (root, [o for o in occs if o.block in set(full)])
            summ = h3_summary(rows, args.n_boot)
            ext = {"n_sentences": len(metas), "load_failures": fails,
                   "exact_copy_rate": _mean([m.exact_copy for m in metas.values()]),
                   "overlap_mean": _mean([m.overlap for m in metas.values()]),
                   "T_mean": _mean([m.T for m in metas.values()]), "L_mean": _mean([m.L for m in metas.values()]),
                   "eps_mean": _mean([m.eps_mean for m in metas.values()]),
                   "seconds_mean": _mean([m.seconds for m in metas.values()]),
                   "r95_target_median": float(np.median([e.pieces[0].ranks[95] for k, e in ends.items()
                                                         if isinstance(k, str)])) if ends else float("nan")}
            results["sets"][name] = {"summary": summ, "extraction": ext, "blocks": full}
            (out / f"pairs_{cond}_{task}_K{K}.json").write_text(json.dumps(rows, default=_json_default))
            if cond == "wic" and K == 128:
                pr, rr, tocc, pool = within_type_wic(occs, ends, metas, full, args.n_boot, args.seed)
                # reference ends live at word-initial positions: load them now
                need = defaultdict(set)
                for rf in rr:
                    for i in ([rf["x"]] if rf["x"] is not None else []) + rf["cross_x"]:
                        need[pool[i].sid].add(pool[i].pos)
                xe = {}
                for sid, poss in need.items():
                    sf = _load_sf(root, args.model, task, sid, K)
                    for j in poss:
                        xe[(sid, j)] = End(sid, [pos_data(sf, j)], j - int(sf.prefix_len))
                blk_of = {o.key: o.block for o in occs}
                pool_all = {0: [], 1: []}
                for k_, m in metas.items():
                    pool_all[blk_of[k_] % 2].append(m.Hwords)
                pcas = {p: PCABasis(np.vstack(pool_all[1 - p]) if pool_all[1 - p] else np.zeros((0, 1)))
                        for p in (0, 1)}

                def get_end(o, ends=ends, xe=xe):
                    return ends.get(o.sid) if o.pos == -1 else xe.get((o.sid, o.pos))

                wrows = within_rows(pr, rr, tocc, pool, get_end, lambda a, b: pcas[blk_of[a.sid] % 2], "wic")
                results["within"][f"wic/{task}"] = within_summary(wrows, args.n_boot)
                (out / f"within_wic_{task}.json").write_text(json.dumps(wrows, default=_json_default))
                if task == "paraphrase_reword":
                    allH = [m.Hwords for m in metas.values()]
                    wic_pca_reword = PCABasis(np.vstack(allH)) if allH else None
    # shuffled vs wic (same blocks, same pair identity)
    for name, v in list(results["sets"].items()):
        cond, task, Ks = name.split("/")
        if cond != "shuffled" or f"wic/{task}/{Ks}" not in results["sets"]:
            continue
        rw = json.loads((out / f"pairs_wic_{task}_{Ks}.json").read_text())
        rs = json.loads((out / f"pairs_shuffled_{task}_{Ks}.json").read_text())
        iw = {(r["block"], r["label"]): r for r in rw}
        comp = {}
        for lbl, nm in ((0, "diff"), (1, "same")):
            a, b, g = [], [], []
            for r in rs:
                w = iw.get((r["block"], r["label"]))
                if w is None or r["label"] != lbl:
                    continue
                a.append(w.get("first_own_enr_95", np.nan))
                b.append(r.get("first_own_enr_95", np.nan))
                g.append(r["block"])
            if a:
                with np.errstate(divide="ignore", invalid="ignore"):
                    comp[nm] = summarize(np.log(a) - np.log(b), np.array(g), "mean", args.n_boot)
        results["shuffled_vs_wic"][task] = comp
    # S2 within-type
    s2 = s2_within(Path(args.s2_cache), args.model, args.n_boot, wic_pca_reword, args.seed,
                   max_sentences=args.s2_max)
    if s2 is not None:
        results["within"]["s2/paraphrase_reword"] = s2["summary"]
        results["within"]["s2/paraphrase_reword"]["n_sentences"] = s2["n_sentences"]
        (out / "within_s2.json").write_text(json.dumps(s2["rows"], default=_json_default))
    else:
        results["within"]["s2/paraphrase_reword"] = {"note": f"no S2 cache at {args.s2_cache}"}
    # H4 task comparisons on common WiC occurrences
    wic_sets = [(k, v) for k, v in per_set_occs.items() if k[0] == "wic"]
    comp_rows = {}
    for i in range(len(wic_sets)):
        for j in range(i + 1, len(wic_sets)):
            (ca, ta, Ka), (ra, oa) = wic_sets[i]
            (cb, tb, Kb), (rb, ob) = wic_sets[j]
            kind = task_pair_kind(ta, Ka, tb, Kb)
            if kind == "identical" or (ta != tb and Ka != Kb):      # skip mixed task-and-K contrasts
                continue
            # main set first (reword K128 preferred as A)
            if (tb, Kb) == ("paraphrase_reword", 128):
                (ra, ta, Ka, oa), (rb, tb, Kb, ob) = (rb, tb, Kb, ob), (ra, ta, Ka, oa)
            common = {o.key for o in ob}
            occs = [o for o in oa if o.key in common]
            rows = compare_tasks((ra, ta, Ka), (rb, tb, Kb), occs, args.model, tok)
            nm = f"{ta}/K{Ka} vs {tb}/K{Kb}"
            comp_rows[nm] = (kind, rows)
            results["tasks"][nm] = {"kind": kind, "summary": compare_summary(rows, args.n_boot),
                                    "n_sentences": len({r['key'] for r in rows})}
            (out / f"tasks_{ta}_K{Ka}__{tb}_K{Kb}.json").write_text(json.dumps(rows, default=_json_default))
    # paired cross-task minus floors (same A side)
    results["tasks_paired"] = {}
    for nx, (kx, rx) in comp_rows.items():
        if kx != "cross_task":
            continue
        for nf, (kf, rf) in comp_rows.items():
            if not kf.startswith("floor") or nx.split(" vs ")[0] != nf.split(" vs ")[0]:
                continue
            results["tasks_paired"][f"({nx}) - ({nf})"] = paired_compare(rx, rf, args.n_boot)
    (out / "summary.json").write_text(json.dumps(results, indent=1, default=_json_default))
    md = render_report(results, args)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(md)
    print(f"[s3 analyse] wrote {out / 'summary.json'} and {args.report}", flush=True)
    return results


# ============================================================================================
# report


def render_report(res: dict, args) -> str:
    L = []
    w = L.append
    w("# S3: where sense and context variation go (tables)\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `codebook_geometry/experiments/s3_sense.py --phase analyse` "
      f"from the caches under `{_show_path(args.out)}`. Model `{res['model']}`; Fisher about the final normed encoder "
      "output, accumulated over the teacher-forced greedy output; visible subspace = top eigenvectors "
      "carrying 90/95/99% of tr F. Enrichment = visible fraction / (r/d) (random-subspace expectation 1). "
      "Summaries of enrichments are geometric means; CIs are 95% percentile cluster-bootstrap intervals "
      f"({args.n_boot} replicates) over target lemmas (WiC) or word types (S2).\n")
    a = res["alignment"]
    w("## Design and alignment\n")
    w(f"WiC {a['split']}: {a['records']} records, {a['records_aligned']} with both targets aligned in the bare "
      f"sentence and in the prompts of {', '.join(CHECK_TASKS)} (failures: {a['alignment_failures']}); "
      f"{a['lemmas_both_labels']} lemmas with both labels, {a['lemmas_dropped_shared_sentence']} dropped because "
      f"their records share a sentence; {a['blocks']} blocks = at most {a['max_pairs']} pairs.\n")
    if "feasibility" in res:
        w("Task feasibility (greedy generation on the first design sentences; rule: kept iff empty + "
          "<=2-word outputs <= 10%, exact copies <= 50%, span corruption in sentinel format >= 50%):\n")
        w("| task | empty | <=2 words | exact copy | out-in-src overlap | sentinel format | mean words | kept |")
        w("|---|---|---|---|---|---|---|---|")
        for t, s in res["feasibility"].items():
            w(f"| {t} | {s['empty']:.2f} | {s['short_le2_words']:.2f} | {s['exact_copy']:.2f} | "
              f"{s['out_in_src_mean']:.2f} | {s['sentinel_format']:.2f} | {s['mean_words']:.1f} | {s['kept']} |")
        w("")
    w("Cached sets:\n")
    w("| set | blocks | pairs | sentences | load failures | exact-copy rate | overlap | mean L | mean T | "
      "mean dropped mass | median r95 at target | mean s/sentence |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, v in res["sets"].items():
        e, s = v["extraction"], v["summary"]
        w(f"| {nm} | {s.get('n_blocks', 0)} | {s.get('n_pairs', 0)} | {e['n_sentences']} | {len(e['load_failures'])} | "
          f"{_fmt(e['exact_copy_rate'])} | {_fmt(e['overlap_mean'])} | {_fmt(e['L_mean'])} | {_fmt(e['T_mean'])} | "
          f"{_fmt(e['eps_mean'])} | {_fmt(e['r95_target_median'])} | {_fmt(e['seconds_mean'])} |")
    w("")
    w("In-sample vs cross-fitted: `own` = U(h_A)+U(h_B) (in-sample: subspace and delta from the same "
      "two forward passes); `cross` = U(h_C)+U(h_D), the other two occurrences of the lemma in the block "
      "(cross-fitted, disjoint sentences); `mis` = the same slots of another lemma's block (generic "
      "alignment floor); `pca` = top-r PCA directions (r = own dimension) of word-initial encoder states "
      "of the other half of the blocks.\n")
    # H3 main
    for nm, v in res["sets"].items():
        s = v["summary"]
        if not s:
            continue
        w(f"## H3 — {nm}\n")
        bl = s["by_label"]
        w("(a) Enrichment of delta = h_A - h_B at the target (first piece), geometric mean [95% CI]:\n")
        w("| label | n | thr | own (in-sample) | cross (cross-fitted) | mis (other lemma) | PCA baseline | "
          "own frac (mean) | median own r |")
        w("|---|---|---|---|---|---|---|---|---|")
        for lb in ("diff", "same"):
            for t in THRS:
                d = bl[lb]
                w(f"| {lb} | {d['n']} | {t} | {_fmt(d[f'own_enr_{t}'])} | {_fmt(d[f'cross_enr_{t}'])} | "
                  f"{_fmt(d[f'mis_enr_{t}'])} | {_fmt(d[f'pca_enr_{t}'])} | {_fmt(d[f'own_frac_{t}'])} | "
                  f"{_fmt(d[f'own_r_{t}']['est'])} |")
        w("")
        p = s["paired_diff_minus_same"]
        w("(b) Different - same, paired within block (mean log ratio [95% CI]; > 0 = different-sense "
          "delta more enriched than the context-only control):\n")
        w("| statistic | 90 | 95 | 99 |")
        w("|---|---|---|---|")
        for src in ("own", "cross", "mis", "pca"):
            w(f"| log enr {src} | " + " | ".join(_fmt(p[f'first_{src}_enr_{t}']) for t in THRS) + " |")
        w(f"| log q own / q cross | {_fmt(p['q_own'])} / {_fmt(p['q_cross'])} | | |")
        w(f"| log vis/PCA (95) | {_fmt(p['first_vis_over_pca_95'])} | | |")
        w(f"| delta norm (diff - same) | {_fmt(p['first_norm'])} | | |")
        w(f"| cos(h_A, h_B) (diff - same) | {_fmt(p['first_cos'])} | | |")
        w("")
        w("(c) Rank-free Fisher-weighted size q (1 = average direction), (d) own fraction / PCA fraction, "
          "and size of delta:\n")
        w("| label | q own | q cross | q mis | vis/PCA 95 | ||delta|| | ||delta|| / ||h|| | cos(h_A, h_B) |")
        w("|---|---|---|---|---|---|---|---|")
        for lb in ("diff", "same"):
            d = bl[lb]
            w(f"| {lb} | {_fmt(d['q_own'])} | {_fmt(d['q_cross'])} | {_fmt(d['q_mis'])} | "
              f"{_fmt(d['vis_over_pca_95'])} | {_fmt(d['first_norm'])} | {_fmt(d['first_rel_norm'])} | "
              f"{_fmt(d['first_cos'])} |")
        w("")
        w("Position control: enrichment at 95% by |position difference| (tokens):\n")
        w("| abs dpos | own diff | own same | cross diff | cross same |")
        w("|---|---|---|---|---|")
        for b, d in s["by_dpos"].items():
            w(f"| {b} | {_fmt(d['diff'])} | {_fmt(d['same'])} | {_fmt(d['cross_diff'])} | {_fmt(d['cross_same'])} |")
        w("")
        for key in ("ols_own_95", "ols_cross_95"):
            o = s[key]
            nb = o.get("n_boot_valid", [args.n_boot] * len(o["coef"]))
            w(f"OLS of log enrichment ({key.split('_')[1]}, 95%), n = {o['n']}, cluster bootstrap over blocks "
              "(not estimable = no variation in the sample; [k/B] = replicates in which the term varied): " +
              "; ".join((f"{t} not estimable" if not np.isfinite(c) else
                         f"{t} {c:.3g} [{lo:.3g}, {hi:.3g}]" + (f" [{v}/{args.n_boot}]" if v < args.n_boot else ""))
                        for t, c, lo, hi, v in zip(s["ols_terms"], o["coef"], o["lo"], o["hi"], nb)) + "\n")
        w("Strata (95%, geometric mean enrichment):\n")
        w("| stratum | own diff | own same | cross diff | cross same |")
        w("|---|---|---|---|---|")
        for st, d in s["strata"].items():
            w(f"| {st} | {_fmt(d['diff']['own_enr_95'])} | {_fmt(d['same']['own_enr_95'])} | "
              f"{_fmt(d['diff']['cross_enr_95'])} | {_fmt(d['same']['cross_enr_95'])} |")
        w("")
        w("Secondary, mean over pieces (multi-piece pairs only; subspace = sum over pieces):\n")
        w("| label | own 95 | cross 95 |")
        w("|---|---|---|")
        for lb in ("diff", "same"):
            w(f"| {lb} | {_fmt(bl[lb]['mean_own_enr_95'])} | {_fmt(bl[lb]['mean_cross_enr_95'])} |")
        w("")
    if res.get("shuffled_vs_wic"):
        w("## Shuffled context vs WiC context (same blocks; mean log(own enr 95 WiC / shuffled))\n")
        w("| task | diff | same |")
        w("|---|---|---|")
        for t, c in res["shuffled_vs_wic"].items():
            w(f"| {t} | {_fmt(c.get('diff'))} | {_fmt(c.get('same'))} |")
        w("")
    w("## Within-type contextual variation\n")
    w("Same word in two sentences vs a matched reference (the same first occurrence paired with a "
      "different word at the nearest position of the second sentence). `cross` for within-type pairs = "
      "subspaces of up to two further occurrences of the word; for references = one further occurrence "
      "of each word.\n")
    w("| source | n pairs (with ref) | types | kind | own 90 | own 95 | own 99 | cross 95 | PCA 95 | q own | "
      "q cross | ||delta|| | cos | mean abs dpos |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for src, v in res["within"].items():
        if "within" not in v:
            w(f"| {src} | {v.get('note', 'no data')} | | | | | | | | | | | | |")
            continue
        for kind in ("within", "reference"):
            d = v[kind]
            w(f"| {src} | {v['n_pairs']} ({v['n_with_ref']}) | {v['n_types']} | {kind} | {_fmt(d['own_enr_90'])} | "
              f"{_fmt(d['own_enr_95'])} | {_fmt(d['own_enr_99'])} | {_fmt(d['cross_enr_95'])} | "
              f"{_fmt(d['pca_enr_95'])} | {_fmt(d['q_own'])} | {_fmt(d['q_cross'])} | {_fmt(d['norm'])} | "
              f"{_fmt(d['cos'])} | {_fmt(d['dspos'])} |")
        p = v["paired_within_minus_ref_log"]
        w(f"| {src} | | | within - ref (mean log) | {_fmt(p['first_own_enr_90'])} | {_fmt(p['first_own_enr_95'])} | "
          f"{_fmt(p['first_own_enr_99'])} | {_fmt(p['first_cross_enr_95'])} | | {_fmt(p['q_own'])} | "
          f"{_fmt(p['q_cross'])} | | | |")
    w("")
    w("## H4 — task dependence of the visible subspace at the same word\n")
    w("mean cos² = tr(P1 P2) / min(r1, r2) (1 = the smaller subspace lies inside the larger); random "
      "expectation max(r1, r2)/d; matched = leading min(r1, r2) eigenvectors of both. cos(h) = cosine of the "
      "encoder states at the word under the two prompts (the instruction is part of the encoder input, so "
      "the states differ; the comparison is at the same word, not the same state). Floors: `floor_K` = same "
      "task, K = 64 vs 128 (same states); `floor_template` = two paraphrase templates.\n")
    w("| comparison | kind | scope | n | mean cos² 95 | random 95 | enrichment 95 | matched mean cos² 95 | "
      "mean cos² 90 / 99 | top-1 cos 95 | cos(h) | median r1 / r2 (95) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, v in res["tasks"].items():
        for scope, d in v["summary"].items():
            w(f"| {nm} | {v['kind']} | {scope} | {d['n']} | {_fmt(d['mc2_95'])} | {_fmt(d['base_95'])} | "
              f"{_fmt(d['enr_95'])} | {_fmt(d['mc2_matched_95'])} | {_fmt(d.get('mc2_90', {}).get('est'))} / "
              f"{_fmt(d.get('mc2_99', {}).get('est'))} | {_fmt(d['cos_top1_95'])} | {_fmt(d['cos_h'])} | "
              f"{d['r1_95']:.0f} / {d['r2_95']:.0f} |")
    w("")
    if res.get("tasks_paired"):
        w("Cross-task minus floor, paired on the same words (mean difference [95% CI]; < 0 = the subspaces "
          "differ more across tasks than within the floor):\n")
        w("| contrast | scope | n | mean cos² 95 | matched 95 | mean cos² 90 | mean cos² 99 | cos(h) |")
        w("|---|---|---|---|---|---|---|---|")
        for nm, v in res["tasks_paired"].items():
            for scope, d in v.items():
                w(f"| {nm} | {scope} | {d['n']} | {_fmt(d['mc2_95'])} | {_fmt(d['mc2_matched_95'])} | "
                  f"{_fmt(d.get('mc2_90'))} | {_fmt(d.get('mc2_99'))} | {_fmt(d['cos_h'])} |")
        w("")
    w("## Decision statistics (fixed in advance of the full run)\n")
    w("* **H3, literal criterion (a):** geometric-mean cross-fitted enrichment at 95% of different-sense "
      "delta (`cross`, row diff/95 in table (a) of `wic/paraphrase_reword/K128`). H3 as stated is falsified "
      "if its CI lies above 1. The in-sample `own` value is reported next to it.")
    w("* **H3, sense-specific (b):** paired different - same mean log enrichment (cross and own, 95%). "
      "Different-sense delta preferentially visible beyond context variation iff the CI lies above 0.")
    w("* **H3, rank-free (c):** q for different-sense delta vs 1 and the paired log q difference.")
    w("* **H3 (d):** enrichment relative to the PCA baseline (vis/PCA) and the `mis` floor, to separate "
      "Fisher-specific alignment from generic anisotropy.")
    w("* **H4:** mean cos² (95%) between task subspaces at the target, cross-task (paraphrase_reword vs "
      "translate_de) vs the template floor (paraphrase_reword vs paraphrase_alt), paired on the same words. "
      "H4's criterion ('principal angles near zero') is met (H4 falsified) if the cross-task mean cos² is "
      "not below the floor (paired CI includes 0 or lies above it); H4 is supported if the paired CI lies "
      "below 0 while the floor itself is well above the random expectation.")
    return "\n".join(L) + "\n"


# ============================================================================================
# CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", choices=("feasibility", "extract", "analyse"), required=True)
    ap.add_argument("--condition", choices=("wic", "shuffled"), default="wic")
    ap.add_argument("--task", default="paraphrase_reword", help="key of codebook_geometry.tasks.TEMPLATES")
    ap.add_argument("--n-pairs", type=int, default=200, help="WiC pairs (= 2 per lemma block; nested prefixes)")
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--time-budget", default=None, help="stop starting new sentences after this (e.g. 7200, 90m, 2h)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tokenizer", default=MODEL, help="tokenizer for the analysis (cached locally)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--s2-cache", default=str(DEFAULT_S2))
    ap.add_argument("--s2-max", type=int, default=None, help="use at most this many S2 sentences")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--feas-n", type=int, default=20)
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.phase == "feasibility":
        run_feasibility(args)
    elif args.phase == "extract":
        run_extract(args)
    else:
        run_analyse(args)


if __name__ == "__main__":
    main(sys.argv[1:])

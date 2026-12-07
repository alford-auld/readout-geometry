"""Shared pieces of the M1 experiment stages: configuration, paths, logging with ETA, seeding,
JSON/parquet I/O, model and corpus loading, the frequency-matched codebook permutation, fast
participation ratios, batched sum-subspace projections and weighted (fast) bootstrap statistics.

Bootstrap helpers here reproduce :mod:`readout_geometry.stats` exactly: they draw the same random
numbers in the same order (``numpy.random.default_rng(seed)``, one ``integers`` call per replicate),
but evaluate each replicate through integer resampling weights instead of materialised index
arrays, which is what makes the clustered bootstrap over 50k sentences affordable. The tests check
equality with ``stats.bootstrap_ci`` / ``stats.bootstrap_distribution``.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import torch

from .. import stats as S

VARIANTS = ("trained", "init")          # M1 defaults; a run uses ``cfg.variants`` / ``cfg.conditions``
CONDITIONS = ("masked", "visible")
MODEL_NAME = "bert-base-uncased"        # M1 default; a run uses ``cfg.model_name``
REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------------------------
# configuration


@dataclass
class Config:
    """All knobs of one M1 run. ``smoke`` runs the identical code with the smaller sizes of
    :func:`get_config`."""

    out: Path
    report_dir: Path
    smoke: bool = False
    model_name: str = MODEL_NAME
    seed: int = 0
    data_dir: str = "data/rg"
    n_sentences: int = 50_000
    max_len: int = 64
    # position sets
    uniform_n: int = 50_000
    uniform_cap: int = 4            # at most this many uniform positions per sentence
    types_min_count: int = 200
    types_per_type: int = 250
    types_max: int | None = None    # smoke only: random subset of the eligible types
    wic_max_train: int | None = None
    wic_max_val: int | None = None
    # Fisher
    K: int = 256
    threshold: float = 0.95
    thresholds: tuple = (0.9, 0.95, 0.99)
    # E1
    e1_sens_n: int = 5000
    e1_Ks: tuple = (64, 256, 1024)
    e1_part_rows: int = 5000
    # E2
    e2_n_random: int = 10
    aniso_k: int = 3
    e2_part_types: int = 50
    # statistics
    n_boot: int = 2000
    # compute
    fwd_batch: int = 128
    fisher_chunk: int = 128
    consistency_rows: int = 2048
    device: str | None = None
    # model-dependent setup (defaults reproduce M1 on bert-base-uncased exactly)
    variants: tuple = VARIANTS
    conditions: tuple = CONDITIONS      # the first one is the primary condition
    e2_shuffled: bool = True            # run the shuffled-context control of E2 (visible, offset 0 only)
    with_wic: bool = True
    read_offset: int | None = None      # None: models.read_offset_for(model_name)
    min_pos: int = 0                    # studied positions i >= min_pos (2 for offset -1 models)
    positions_dir: Path | None = None   # shared position sets (default <out>/positions)
    fisher_mode: str = "topk"           # "topk" (K) or "exact" (full vocabulary)
    exact_batch: int = 1024             # rows per exact-Fisher call (shares the vocabulary GEMM)
    exact_k_head: int = 256             # tokens summed as a centred factor inside the exact path
    e1_sens_exact: bool = False         # add the exact Fisher to the E1 K sweep
    offset_check: bool = False          # read-offset / head-split check at extraction
    offset_check_rows: int = 512
    e2_dir: str = "e2"                  # output directory of the e2 stage under ``out``
    e2_cov_all: str = "uniform"         # Cov_all source: "uniform" set of the condition, or "pooled" rows of the set

    @property
    def primary(self) -> str:
        return self.conditions[0]

    @property
    def e2_conds(self) -> tuple:
        return tuple(self.conditions) + (("shuffled",) if self.e2_shuffled else ())

    @property
    def pdir(self) -> Path:
        return Path(self.positions_dir) if self.positions_dir is not None else self.out / "positions"

    @property
    def fisher_label(self) -> str:
        return "exact (full vocabulary)" if self.fisher_mode == "exact" else f"top-K, K = {self.K}"

    def to_json(self) -> dict:
        d = asdict(self)
        d["out"], d["report_dir"] = str(self.out), str(self.report_dir)
        d["positions_dir"] = None if self.positions_dir is None else str(self.positions_dir)
        return d


def get_config(smoke: bool = False, out: str | Path = "runs/rg/m1") -> Config:
    out = Path(out)
    if smoke:
        out = out.with_name(out.name + "_smoke")
        return Config(out=out, report_dir=Path("report/rg/smoke"), smoke=True,
                      n_sentences=2000, uniform_n=600, types_min_count=60, types_per_type=32,
                      types_max=30, wic_max_train=160, wic_max_val=80, e1_sens_n=300,
                      e1_Ks=(64, 256, 1024), e1_part_rows=300, e2_part_types=12, n_boot=300,
                      consistency_rows=512)
    return Config(out=out, report_dir=Path("report/rg"))


# --------------------------------------------------------------------------------------------
# Ettin (encoder/decoder pairs from the same data and recipe; jhu-clsp/ettin-*)

#: Per-model setup. ``attention`` and ``objective`` describe the final model, ``pretrained_as`` the
#: original pretraining (the cross-objective models continue a checkpoint of the other kind).
#: ``conditions``: the first is primary. ``init``: a random-init control is run for this model.
#: ``h9_from``: model whose random-init control is identical to this model's (same HF config hence
#: the same random weights at seed 0, same read offset and conditions), used for H9 when ``init`` is
#: False. Read offsets live in ``readout_geometry.models.READ_OFFSETS``.
ETTIN_MODELS = {
    "ettin-encoder": {"attention": "bidirectional", "objective": "MLM", "pretrained_as": "encoder (MLM)",
                      "conditions": ("masked", "visible"), "e2_shuffled": True, "init": True, "h9_from": None},
    "ettin-enc-from-dec": {"attention": "bidirectional", "objective": "MNTP", "pretrained_as": "decoder (CLM)",
                           "conditions": ("masked", "visible"), "e2_shuffled": False, "init": False,
                           "h9_from": None},
    "ettin-dec-from-enc": {"attention": "causal", "objective": "CLM", "pretrained_as": "encoder (MLM)",
                           "conditions": ("next",), "e2_shuffled": False, "init": False,
                           "h9_from": "ettin-decoder"},
    "ettin-decoder": {"attention": "causal", "objective": "CLM", "pretrained_as": "decoder (CLM)",
                      "conditions": ("next",), "e2_shuffled": False, "init": True, "h9_from": None},
}
ETTIN_ORDER = ("ettin-encoder", "ettin-enc-from-dec", "ettin-dec-from-enc", "ettin-decoder")  # 2x2 grid order


def get_ettin_config(model: str, size: str = "17m", smoke: bool = False, out: str | Path | None = None,
                     init: bool | None = None) -> Config:
    """Config of one Ettin model. ``out`` is the run root (default ``runs/rg/ettin<size>``; smoke:
    ``<root>_smoke``); the model writes to ``<root>/<model>/`` and all models share
    ``<root>/positions/``. ``init`` overrides whether the random-init control is run."""
    spec = ETTIN_MODELS[model]
    root = Path(out) if out is not None else Path(f"runs/rg/ettin{size}")
    if smoke:
        root = root.with_name(root.name + "_smoke")
    do_init = spec["init"] if init is None else init
    kw = dict(out=root / model, report_dir=Path("report/rg/smoke") if smoke else Path("report/rg"), smoke=smoke,
              model_name=f"jhu-clsp/{model}-{size}", variants=("trained", "init") if do_init else ("trained",),
              conditions=spec["conditions"], e2_shuffled=spec["e2_shuffled"], with_wic=False, min_pos=2,
              positions_dir=root / "positions", fisher_mode="exact", e1_sens_exact=True, offset_check=True,
              exact_batch=384, fwd_batch=128)
    if smoke:
        kw.update(n_sentences=2000, uniform_n=600, types_min_count=60, types_per_type=32, types_max=30,
                  e1_sens_n=300, e1_part_rows=300, e2_part_types=12, n_boot=300, consistency_rows=512,
                  offset_check_rows=256)
    return Config(**kw)


# --------------------------------------------------------------------------------------------
# logging, timing


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def fmt_dt(s: float) -> str:
    if not math.isfinite(s):
        return "?"
    s = int(round(s))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


class Progress:
    """Progress logger with elapsed time and ETA (rate measured on work done in this process)."""

    def __init__(self, total: int, label: str, every: float = 15.0, done: int = 0):
        self.total, self.label, self.every = int(total), label, every
        self.done = self.start_done = int(done)
        self.t0 = self.last = time.time()
        if done:
            log(f"{label}: resuming at {done}/{total}")

    def update(self, n: int = 1) -> None:
        self.done += n
        now = time.time()
        if now - self.last >= self.every or self.done >= self.total:
            self.last = now
            el = now - self.t0
            rate = (self.done - self.start_done) / el if el > 0 else float("nan")
            eta = (self.total - self.done) / rate if rate and rate > 0 else float("nan")
            log(f"{self.label}: {self.done}/{self.total} ({100 * self.done / max(self.total, 1):.0f}%) "
                f"elapsed {fmt_dt(el)}, ETA {fmt_dt(eta)}")


class StageTimer:
    """Records wall time of a stage into ``<out>/timings.json`` (merged across stages and runs)."""

    def __init__(self, cfg: Config, stage: str):
        self.cfg, self.stage = cfg, stage

    def __enter__(self):
        self.t0 = time.time()
        log(f"=== stage {self.stage} ({'smoke' if self.cfg.smoke else 'full'}) -> {self.cfg.out}")
        return self

    def __exit__(self, *exc):
        dt = time.time() - self.t0
        if exc[0] is None:
            p = self.cfg.out / "timings.json"
            t = read_json(p) if p.exists() else {}
            e = t.get(self.stage, {"runs": []})
            e.setdefault("runs", []).append({"seconds": round(dt, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
            e["seconds"] = round(sum(r["seconds"] for r in e["runs"]), 1)   # total over runs and resumptions
            t[self.stage] = e
            write_json(p, t)
            log(f"=== stage {self.stage} done in {fmt_dt(dt)}")
        return False


# --------------------------------------------------------------------------------------------
# seeds


def subseed(*parts) -> int:
    """Deterministic 31-bit seed from any parts (stable across processes, unlike ``hash``)."""
    return zlib.crc32("/".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def torch_gen(*parts) -> torch.Generator:
    return torch.Generator().manual_seed(subseed(*parts))


def np_rng(*parts) -> np.random.Generator:
    return np.random.default_rng(subseed(*parts))


# --------------------------------------------------------------------------------------------
# I/O


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return [_jsonable(x) for x in o.tolist()]
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, tuple):
        return list(o)
    if isinstance(o, S.CI):
        return {"estimate": o.estimate, "lo": o.lo, "hi": o.hi}
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _clean(o):
    """Replace non-finite floats by None (strict JSON) recursively."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, S.CI):
        return _clean({"estimate": o.estimate, "lo": o.lo, "hi": o.hi})
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_, np.ndarray, Path)):
        return _clean(_jsonable(o))
    return o


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_clean(obj), indent=1, allow_nan=False))
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_parquet(path: Path, df) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def save_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def dir_size(path: Path) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    return sum(f.stat().st_blocks * 512 for f in path.rglob("*") if f.is_file())


# --------------------------------------------------------------------------------------------
# paths


def store_path(cfg: Config, variant: str, set_name: str, cond: str) -> Path:
    return cfg.out / "cache" / variant / f"{set_name}_{cond}"


def positions_path(cfg: Config, set_name: str) -> Path:
    return cfg.pdir / f"{set_name}.npz"


# --------------------------------------------------------------------------------------------
# models, tokenizer, corpus


def load_tokenizer(cfg: Config):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cfg.model_name, local_files_only=True)


def load_variant(cfg: Config, variant: str):
    from ..models import load_mlm
    if variant not in VARIANTS:
        raise ValueError(variant)
    t0 = time.time()
    rm = load_mlm(cfg.model_name, random_init=(variant == "init"), seed=0, device=cfg.device,
                  local_files_only=True, read_offset=cfg.read_offset)
    log(f"loaded {variant} {cfg.model_name} on {rm.device} in {time.time() - t0:.1f}s "
        f"(read offset {rm.read_offset}, causal {rm.causal})")
    return rm


def load_corpus(cfg: Config, tokenizer):
    """The first ``cfg.n_sentences`` sentences of the cached 50k English sample, encoded (max_len)."""
    from .. import data as D
    sents = D.english_sentences(n=50_000, seed=0, data_dir=cfg.data_dir)[: cfg.n_sentences]
    return sents, D.encode_sentences(tokenizer, sents, max_len=cfg.max_len)


def corpus_counts(cfg: Config, encoded) -> np.ndarray:
    """Token counts over all non-special positions of the (possibly smoke-sized) corpus."""
    from .. import data as D
    return D.token_counts(encoded)


def token_class(tok: str, scheme: str = "wordpiece", word_initial_share: float | None = None) -> str:
    """'word' (alphabetic whole word), 'continuation' (alphabetic word-internal piece) or 'other'
    (punctuation, digits, mixed).

    ``scheme="wordpiece"`` (BERT): ``##`` pieces are continuations, other ASCII-alphabetic tokens words.
    ``scheme="bpe"`` (byte-level BPE with the ``Ġ`` word-initial marker): the token without its
    ``Ġ`` must be ASCII-alphabetic; with ``Ġ`` it is a word; without, it is a word if
    ``word_initial_share`` (the share of its corpus occurrences that start a word per ``word_ids()``,
    e.g. sentence-initial "The") is at least 0.5, else a continuation.
    """
    if scheme == "wordpiece":
        if tok.startswith("##"):
            return "continuation"
        if tok.isascii() and tok.isalpha():
            return "word"
        return "other"
    if scheme != "bpe":
        raise ValueError(f"unknown subword scheme {scheme!r}")
    marked = tok.startswith("\u0120")
    s = tok[1:] if marked else tok
    if not (s and s.isascii() and s.isalpha()):
        return "other"
    if marked or (word_initial_share is not None and word_initial_share >= 0.5):
        return "word"
    return "continuation"


# --------------------------------------------------------------------------------------------
# frequency-matched permuted codebook


def frequency_bins(counts: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Log-frequency bin of every vocabulary id, (V,) int64.

    Bin 0: ids with zero count. Bins 1..n_bins: deciles of log(count) over the ids with count > 0
    (quantile edges over vocabulary types; ``searchsorted(edges, log c, 'right')`` so ties stay in
    one bin and some deciles may be empty when many types share a count, e.g. count 1).
    """
    counts = np.asarray(counts)
    bins = np.zeros(len(counts), dtype=np.int64)
    nz = counts > 0
    if nz.any():
        lc = np.log(counts[nz].astype(np.float64))
        edges = np.quantile(lc, np.linspace(0, 1, n_bins + 1)[1:-1])
        bins[nz] = 1 + np.searchsorted(edges, lc, side="right")
    return bins


def permute_codebook_freq(idx: torch.Tensor, bins: np.ndarray, generator: torch.Generator | None = None,
                          exclude_special=None) -> torch.Tensor:
    """Frequency-matched permuted codebook: each id in ``idx`` (N, K) is replaced by a random id
    from the same frequency bin (``bins`` from :func:`frequency_bins`), distinct within a row,
    drawn uniformly without replacement from the bin minus ``exclude_special``. As in
    :func:`readout_geometry.fisher.permute_codebook`, slot k keeps its probability and an original
    id may be redrawn. Returns int64 on ``idx.device``.
    """
    bins = np.asarray(bins)
    allowed = np.ones(len(bins), dtype=bool)
    if exclude_special is not None:
        ex = np.asarray(list(exclude_special), dtype=np.int64)
        if ex.size:
            allowed[ex] = False
    ids = idx.detach().cpu().numpy().astype(np.int64)
    N, K = ids.shape
    b = bins[ids]
    out = np.full((N, K), -1, dtype=np.int64)
    for bv in np.unique(b):
        pool = np.flatnonzero((bins == bv) & allowed)
        mask = b == bv
        need = int(mask.sum(1).max())
        if pool.size < need:
            raise ValueError(f"frequency bin {bv} has {pool.size} allowed ids but a row needs {need}")
        keys = torch.rand(N, pool.size, generator=generator)
        choice = keys.topk(need, dim=-1).indices.numpy()          # (N, need) distinct, random order
        rank = np.cumsum(mask, 1) - 1
        r, c = np.nonzero(mask)
        out[r, c] = pool[choice[r, rank[r, c]]]
    assert (out >= 0).all()
    return torch.from_numpy(out).to(idx.device)


# --------------------------------------------------------------------------------------------
# fast effective-rank summaries


def pr_from_factor(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(tr F, PR) for F = M^T M per position without eigendecomposition: tr(F^2) = ||G||_F^2 with
    G the smaller Gram matrix (M M^T if K <= d else M^T M). ``M`` (N, K, d) on any device.
    Returns two (N,) float32 tensors on M's device; PR = 0 where tr F == 0 (as in fisher.py)."""
    K, d = M.shape[-2:]
    G = M @ M.mT if K <= d else M.mT @ M
    tr = torch.diagonal(G, dim1=-2, dim2=-1).sum(-1)
    s2 = G.square().sum((-2, -1))
    ok = (tr > 0) & (s2 > 0) & torch.isfinite(tr)
    pr = torch.where(ok, tr.square() / torch.where(ok, s2, torch.ones_like(s2)), torch.zeros_like(tr))
    return tr, pr


# --------------------------------------------------------------------------------------------
# sum-subspace projections, batched


def sumspace_sqnorm(V1: torch.Tensor, V2: torch.Tensor, D: torch.Tensor, tol: float = 4e-12):
    """||P D||^2 with P the orthogonal projector on span(V1) + span(V2), batched.

    ``V1``, ``V2`` (n, R, d): orthonormal rows, possibly followed by zero (padding) rows; ``D``
    (n, m, d) vectors. Returns ``(sq, r12)``: (n, m) squared norms of the projections and (n,)
    int64 dimension of the sum. Float64 on CPU. Equivalent to
    ``subspace.sum_subspace(V1_i, V2_i)`` (same tolerance semantics for nearly shared directions):
    span(V1 + V2) = span(V1) (+) span(W), W = V2 (I - V1^T V1); the part along W is resolved by an
    eigendecomposition of W W^T (eigenvalues 1 - cos^2 of the principal angles).
    """
    V1 = V1.detach().cpu().double()
    V2 = V2.detach().cpu().double()
    D = D.detach().cpu().double()
    r1 = (V1.square().sum(-1) > 0.5).sum(-1)
    W = V2 - (V2 @ V1.mT) @ V1                       # (n, R2, d)
    lam, U = torch.linalg.eigh(W @ W.mT)             # (n, R2), (n, R2, R2)
    keep = lam > tol
    a = D @ V1.mT                                    # (n, m, R1)
    c = (D @ W.mT) @ U                               # (n, m, R2)
    inv = torch.where(keep, 1.0 / torch.where(keep, lam, torch.ones_like(lam)), torch.zeros_like(lam))
    sq = a.square().sum(-1) + (c.square() * inv.unsqueeze(1)).sum(-1)
    return sq, r1 + keep.sum(-1)


# --------------------------------------------------------------------------------------------
# bootstrap via resampling weights (identical draws to readout_geometry.stats)


def boot_weights(n: int, n_boot: int, seed: int = 0, groups=None) -> Iterator[np.ndarray]:
    """Per-element integer resampling weights, one (n,) array per replicate, drawn exactly as
    ``stats._resample_indices`` draws its indices (so statistics agree with ``stats``)."""
    rng = np.random.default_rng(seed)
    if groups is None:
        for _ in range(n_boot):
            yield np.bincount(rng.integers(0, n, n), minlength=n)
        return
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError("groups must have the same length as the data")
    _, inv = np.unique(groups, return_inverse=True)
    inv = inv.reshape(-1)
    G = int(inv.max()) + 1 if n else 0
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, G, G), minlength=G)[inv]


class WeightedMedian:
    """Median of the multiset in which value i appears w_i times (== np.median of the resample)."""

    def __init__(self, v):
        v = np.asarray(v, dtype=np.float64)
        self.order = np.argsort(v, kind="stable")
        self.vs = v[self.order]

    def __call__(self, w) -> float:
        c = np.cumsum(np.asarray(w)[self.order])
        n = int(c[-1]) if len(c) else 0
        if n == 0:
            return float("nan")
        a = self.vs[np.searchsorted(c, (n - 1) // 2, side="right")]
        b = self.vs[np.searchsorted(c, n // 2, side="right")]
        return float(np.mean([a, b]))


class WeightedAUC:
    """ROC AUC (ties count 1/2) of ``scores`` for ``positive`` against the rest, with integer
    weights (== AUC of the resampled multiset). ``__call__(None)`` is the plain AUC."""

    def __init__(self, scores, positive):
        scores = np.asarray(scores, dtype=np.float64)
        self.pos = np.asarray(positive, dtype=bool)
        _, self.inv = np.unique(scores, return_inverse=True)
        self.inv = self.inv.reshape(-1)
        self.L = int(self.inv.max()) + 1 if len(scores) else 0

    def __call__(self, w=None) -> float:
        w = np.ones(len(self.inv)) if w is None else np.asarray(w, dtype=np.float64)
        wp = np.bincount(self.inv[self.pos], w[self.pos], self.L)
        wn = np.bincount(self.inv[~self.pos], w[~self.pos], self.L)
        Wp, Wn = wp.sum(), wn.sum()
        if Wp == 0 or Wn == 0:
            return float("nan")
        below = np.cumsum(wn) - wn
        return float((wp * (below + 0.5 * wn)).sum() / (Wp * Wn))


def boot_replicates(stat_w: Callable[[np.ndarray], float], n: int, n_boot: int, seed: int = 0,
                    groups=None) -> np.ndarray:
    return np.array([stat_w(w) for w in boot_weights(n, n_boot, seed, groups)], dtype=np.float64)


def ci_from_replicates(boot: np.ndarray, est: float, alpha: float = 0.05) -> dict:
    b = boot[np.isfinite(boot)]
    if len(b) == 0 or not np.isfinite(est):
        return {"estimate": est, "lo": float("nan"), "hi": float("nan"), "n_boot": int(len(b))}
    ci = S._ci_from(b, est, alpha)
    return {"estimate": ci.estimate, "lo": ci.lo, "hi": ci.hi, "n_boot": int(len(b))}


def median_ci(values, n_boot: int, seed: int = 0, groups=None) -> dict:
    """Median with percentile-bootstrap 95% CI (cluster bootstrap if ``groups``); NaNs dropped
    first. Same numbers as ``stats.bootstrap_ci(values, np.median, n_boot, seed=seed, groups=groups)``,
    plus ``n`` and a two-sided bootstrap p-value against 0 (``p0``)."""
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    g = None if groups is None else np.asarray(groups)[ok]
    v = v[ok]
    if len(v) == 0:
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    wm = WeightedMedian(v)
    boot = boot_replicates(wm, len(v), n_boot, seed, g)
    out = ci_from_replicates(boot, float(np.median(v)))
    out["n"] = int(len(v))
    out["n_groups"] = int(len(np.unique(g))) if g is not None else int(len(v))
    out["_boot"] = boot
    return out


def strip_boot(d):
    """Drop the private ``_boot`` arrays before writing JSON."""
    if isinstance(d, dict):
        return {k: strip_boot(v) for k, v in d.items() if k != "_boot"}
    if isinstance(d, list):
        return [strip_boot(v) for v in d]
    return d


def auc_ci(scores, positive, n_boot: int, seed: int = 0, groups=None) -> dict:
    """AUC of ``scores`` (higher = predicted positive) with a (clustered) bootstrap 95% CI."""
    s = np.asarray(scores, dtype=np.float64)
    pos = np.asarray(positive, dtype=bool)
    ok = np.isfinite(s)
    s, pos = s[ok], pos[ok]
    g = None if groups is None else np.asarray(groups)[ok]
    if len(s) == 0 or pos.all() or (~pos).all():
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": int(len(s))}
    wa = WeightedAUC(s, pos)
    boot = boot_replicates(wa, len(s), n_boot, seed, g)
    out = ci_from_replicates(boot, wa(None))
    out.update(n=int(len(s)), n_pos=int(pos.sum()), n_groups=int(len(np.unique(g))) if g is not None else int(len(s)))
    out["p_half"] = S.bootstrap_pvalue_from_replicates(boot, 0.5)
    return out


# --------------------------------------------------------------------------------------------
# misc statistics


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y controlling for z: Pearson correlation of the residuals of
    rank(x) and rank(y) after linear regression on rank(z) (with intercept)."""
    from scipy.stats import rankdata
    rx, ry, rz = (rankdata(np.asarray(a, dtype=np.float64)) for a in (x, y, z))
    Z = np.stack([np.ones_like(rz), rz], 1)
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    den = np.sqrt((ex * ex).sum() * (ey * ey).sum())
    return float((ex * ey).sum() / den) if den > 0 else float("nan")


def spearman(x, y) -> float:
    from scipy.stats import spearmanr
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def quartiles(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"q25": float("nan"), "median": float("nan"), "q75": float("nan"), "n": 0}
    q = np.quantile(v, [0.25, 0.5, 0.75])
    return {"q25": float(q[0]), "median": float(q[1]), "q75": float(q[2]), "n": int(len(v))}


def verdict(ci_ok: bool, h9: dict | None, sweep_ok: bool) -> str:
    """M1 verdict wording; ``h9`` None means no matching random-init control was run."""
    if not ci_ok:
        return "fails"
    if h9 is not None and h9["fails"]:
        return "fails H9 check"
    if not sweep_ok:
        return "fails sensitivity sweep"
    return "holds" if h9 is not None else "holds (H9 not evaluated)"


def h9_check(trained: float, init: float) -> dict:
    """Spec H9: the effect counts as learned unless the random-init model shows an effect of the
    same sign and at least half the size. Effects are signed deviations from the null value."""
    same = np.sign(trained) == np.sign(init) and trained != 0
    big = abs(init) >= 0.5 * abs(trained)
    return {"trained_effect": trained, "init_effect": init, "same_sign": bool(same),
            "init_at_least_half": bool(big), "fails": bool(same and big)}

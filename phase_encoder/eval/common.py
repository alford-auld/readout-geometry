"""Shared evaluation plumbing: loading a run, held-out spans, the per-block PSE trace, statistics
helpers (bootstrap, Spearman, partial correlation, ECE) and the eval JSON writer.

Every evaluation writes ``<run_dir>/eval/<name>.json`` with the keys
    name, run_dir, model_type, checkpoint (path), checkpoint_step, settings, results, created, eval_sec
so ``report.py`` can be regenerated without rerunning anything.
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import yaml
from mlx.utils import tree_flatten, tree_unflatten

from ..config import TrainConfig
from ..data import SpanDataset
from ..train import _json_default, build_model, config_from_dict, latest_checkpoint

EVAL_COV_MODE = "exact"
H2_WINDOWS = (0, 1, 2, 4, 8, 16, 32, 128)


# --------------------------------------------------------------------------------------------
# Runs and checkpoints
# --------------------------------------------------------------------------------------------

def resolve_checkpoint(run_dir, ckpt: str | None = None) -> Path:
    """``ckpt`` None -> ``ckpt/final`` if present, else the latest ``step_*``; otherwise a name
    under ``ckpt/`` or a path."""
    run_dir = Path(run_dir)
    if ckpt is not None:
        p = Path(ckpt)
        if not p.exists():
            p = run_dir / "ckpt" / ckpt
        if not (p / "model.safetensors").exists():
            raise FileNotFoundError(f"no checkpoint at {p}")
        return p
    final = run_dir / "ckpt" / "final"
    if (final / "model.safetensors").exists():
        return final
    p = latest_checkpoint(run_dir / "ckpt")
    if p is None:
        raise FileNotFoundError(f"no checkpoint in {run_dir / 'ckpt'}")
    return p


def load_cfg(run_dir) -> TrainConfig:
    return config_from_dict(yaml.safe_load((Path(run_dir) / "config.yaml").read_text()))


def load_run(run_dir, ckpt: str | None = None, **model_overrides):
    """-> (model, cfg, model_type) from the final (or the given) checkpoint, in eval mode.

    ``model_overrides`` replace ModelConfig fields before the model is built (PSE only), e.g.
    ``zero_c=True`` for the H3 inference ablation: same weights, different switch. The checkpoint
    path and step are attached as ``model.ckpt_info``."""
    cfg = load_cfg(run_dir)
    cfg = dataclasses.replace(cfg, act_checkpoint=False, compile=False)
    if model_overrides:
        if cfg.model_type != "pse":
            raise ValueError("model overrides only apply to the PSE")
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, **model_overrides))
    path = resolve_checkpoint(run_dir, ckpt)
    model = build_model(cfg)
    w = mx.load(str(path / "model.safetensors"))
    model.update(tree_unflatten(list(w.items())))
    mx.eval(model.parameters())
    model.eval()
    meta = json.loads((path / "meta.json").read_text())
    object.__setattr__(model, "ckpt_info", {"checkpoint": str(path), "checkpoint_step": meta.get("step"),
                                            "tokens": meta.get("tokens")})
    return model, cfg, cfg.model_type


def clone_with(model, cfg: TrainConfig, **model_overrides):
    """A new PSE with the same weights and a changed ModelConfig (e.g. zero_c=True)."""
    cfg2 = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, **model_overrides))
    m2 = build_model(cfg2)
    m2.update(tree_unflatten(tree_flatten(model.parameters())))
    mx.eval(m2.parameters())
    m2.eval()
    object.__setattr__(m2, "ckpt_info", dict(getattr(model, "ckpt_info", {})))
    return m2, cfg2


def token_encoder(model, model_type: str):
    """The module with ``token_logits`` (per-position log-probs) or None (TSDAE)."""
    if model_type == "pse":
        return model
    if model_type == "bert":
        return model
    if model_type == "simcse":
        return model.bert
    return None


def token_log_probs(model, model_type, ids, pm, attn_window=None):
    """(B, L, V) normalized log-probabilities. PSE: exact covariance mode."""
    if model_type == "pse":
        return model.log_probs(model.encode(ids, pm, attn_window=attn_window, cov_mode=EVAL_COV_MODE))
    enc = token_encoder(model, model_type)
    if enc is None:
        raise ValueError(f"{model_type} has no per-position token posterior")
    return enc.token_logits(ids, pm, attn_window)


# --------------------------------------------------------------------------------------------
# Held-out spans
# --------------------------------------------------------------------------------------------

def heldout_indices(cfg: TrainConfig, n: int, seed: int | None = None) -> np.ndarray:
    """First n spans of a fixed permutation of the held-out set (seed default: cfg.eval_seed)."""
    ds = SpanDataset(cfg.eval_data)
    order = np.random.default_rng(cfg.eval_seed if seed is None else seed).permutation(len(ds))
    return order[:min(n, len(ds))]


def heldout_chunks(cfg: TrainConfig, n: int, chunk: int, seed: int | None = None):
    """Yields (idx, ids (B, l) int32 numpy, pad_mask (B, l) bool numpy): clean spans, padded to the
    longest span of each chunk (outputs at real positions do not depend on pad columns)."""
    ds = SpanDataset(cfg.eval_data)
    idx = heldout_indices(cfg, n, seed)
    for c in range(0, len(idx), chunk):
        sub = idx[c:c + chunk]
        ids, pm = ds.get_batch(sub)
        yield sub, ids.astype(np.int32), pm


def fixed_corrupted_batches(cfg: TrainConfig, n_spans: int, batch_size: int = 16):
    """Held-out batches with a fixed corruption seed, built exactly as the training loop's own
    evaluation batches (``train.eval_batches``: cfg.eval_seed, two corrupted views)."""
    from ..noise import load_corruptor
    from ..train import eval_batches
    nb = max(1, -(-n_spans // batch_size))
    c2 = dataclasses.replace(cfg, batch_size=batch_size, eval_batches=nb)
    return eval_batches(c2, load_corruptor(cfg.data_dir, cfg.model.vocab_size, cfg.noise))


# --------------------------------------------------------------------------------------------
# PSE trace through the blocks (reads the model, does not change it)
# --------------------------------------------------------------------------------------------

def pse_trace(model, ids, pad_mask, attn_window=None, cov_mode: str = EVAL_COV_MODE):
    """Re-runs ``Encoder.__call__`` block by block and returns the intermediate states:
    {"embed": State, "after_A": [State]*n_blocks, "after_B": [State]*n_blocks}.
    The final ``after_B`` state equals ``model.encode`` (checked in tests). Not for hutchinson
    mode (no probes are drawn here)."""
    if cov_mode == "hutchinson" and model.cfg.shear == "wide":
        raise ValueError("pse_trace does not draw Hutchinson probes; use exact or diag")
    enc = model.encoder
    pad_mask = pad_mask.astype(mx.bool_)
    hbar = enc.hbar
    state = enc.embedding(ids)
    out = {"embed": state, "after_A": [], "after_B": []}
    for i in range(model.cfg.n_blocks):
        st, ctx = enc.blocks_a[i](state, pad_mask, hbar, attn_window)
        out["after_A"].append(st)
        state, _ = enc.blocks_b[i](st, ctx, hbar, cov_mode, model.cfg.n_probes, (None, None))
        out["after_B"].append(state)
    return out


# --------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------

def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0, stat=np.mean):
    """Percentile bootstrap over the first axis. Returns (estimate, lo, hi)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)] if x.ndim == 1 else x
    if len(x) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = np.array([stat(x[i]) for i in idx]) if stat is not np.mean else x[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [alpha / 2, 1 - alpha / 2])
    return float(stat(x)), float(lo), float(hi)


def rankdata(x) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based, like scipy.stats.rankdata."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def pearson(x, y) -> float:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def spearman(x, y) -> float:
    return pearson(rankdata(x), rankdata(y))


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y controlling for z (partial Pearson on ranks)."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    rxy, rxz, ryz = pearson(rx, ry), pearson(rx, rz), pearson(ry, rz)
    d = np.sqrt(max((1 - rxz ** 2) * (1 - ryz ** 2), 0.0))
    return float((rxy - rxz * ryz) / d) if d > 0 else float("nan")


def ece_bins(conf, correct, n_bins: int = 15) -> dict:
    """Expected calibration error with n_bins equal-width confidence bins on [0, 1].
    ECE = sum_b (n_b / N) |acc_b - conf_b|. Returns ECE plus the reliability-diagram bins."""
    conf = np.asarray(conf, np.float64).ravel()
    correct = np.asarray(correct, np.float64).ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins).astype(np.float64)
    sc = np.bincount(b, weights=conf, minlength=n_bins)
    sa = np.bincount(b, weights=correct, minlength=n_bins)
    N = max(cnt.sum(), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mc, ma = sc / cnt, sa / cnt
    ece = float(np.nansum(cnt / N * np.abs(ma - mc)))
    return {"ece": ece, "n": int(cnt.sum()), "edges": edges.tolist(), "count": cnt.astype(int).tolist(),
            "mean_conf": [None if c == 0 else float(v) for c, v in zip(cnt, mc)],
            "accuracy": [None if c == 0 else float(v) for c, v in zip(cnt, ma)],
            "mean_confidence_overall": float(conf.mean()) if len(conf) else None,
            "accuracy_overall": float(correct.mean()) if len(conf) else None}


def entropy_from_logp(logp: mx.array) -> mx.array:
    """-sum p log p over the last axis (specials have p == 0 exactly and contribute 0)."""
    p = mx.exp(logp)
    return -mx.sum(mx.where(p > 0, p * logp, 0.0), axis=-1)


# --------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------

def write_eval(run_dir, name: str, model, model_type: str, settings: dict, results: dict,
               t0: float | None = None) -> Path:
    out = Path(run_dir) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    info = getattr(model, "ckpt_info", {}) if model is not None else {}
    rec = {"name": name, "run_dir": str(run_dir), "model_type": model_type,
           "checkpoint": info.get("checkpoint"), "checkpoint_step": info.get("checkpoint_step"),
           "settings": settings, "results": results,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "eval_sec": None if t0 is None else time.time() - t0}
    p = out / f"{name}.json"
    p.write_text(json.dumps(rec, indent=1, default=_json_default))
    return p


def read_log(run_dir) -> list[dict]:
    p = Path(run_dir) / "log.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out

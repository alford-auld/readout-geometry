"""One training loop for the PSE and the three baselines (spec §8, PLAN §4).

    uv run python -m phase_encoder.train --config configs/X.yaml [--set key=value ...]
        [--run-dir runs/NAME] [--resume] [--max-steps N]

``--max-steps N`` stops at absolute step N (the LR schedule still spans the full run, so a
smoke run sees the real warmup). ``--set`` takes dotted keys (``model.hidden_mult=8``,
``baseline.views=noise``); values are parsed as YAML.

Reproducibility: the data order (epoch permutation), the corruption RNG, the Hutchinson/L_rec key
and the global MLX RNG (dropout, TSDAE deletion) are all derived from (seed, step), so a resumed
run sees exactly the stream an uninterrupted run would.

Outputs in ``runs/NAME``: ``config.yaml`` (resolved), ``log.jsonl`` (train lines every
``log_every`` steps, eval lines with ``"eval": true``), ``ckpt/step_XXXXXX`` (last ``keep_ckpts``),
``ckpt/final``, and ``ckpt/diag_step_XXXXXX`` if a non-finite loss/gradient aborts the run.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import sys
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import yaml
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from baselines.bert import BertConfig, BertSmall
from baselines.common import make_batch
from baselines.simcse import SimCSE, SimCSEConfig
from baselines.tsdae import TSDAE, TSDAEConfig
from .config import (KIND_CLEAN, KIND_MASK, KIND_RANDOM, KIND_SYNONYM, KIND_TYPO, N_SPECIAL,
                     PAD_ID, ModelConfig, NoiseConfig, TrainConfig)
from .data import SpanDataset
from .losses import add_readout_index, info_nce, pse_aux, pse_loss, rec_term, target_ok
from .model import PhaseSpaceEncoder
from .noise import load_corruptor

MODEL_TYPES = ("pse", "bert", "simcse", "tsdae")
BASELINES = {"bert": (BertSmall, BertConfig), "simcse": (SimCSE, SimCSEConfig),
             "tsdae": (TSDAE, TSDAEConfig)}
KIND_NAMES = {KIND_CLEAN: "clean", KIND_TYPO: "typo", KIND_SYNONYM: "synonym",
              KIND_RANDOM: "random", KIND_MASK: "mask"}
NN_SUBSET = 2000

# Parameters without weight decay: every parameter with ndim < 2 (biases, LayerNorm gains, the
# gains g / g_s, FiLM gamma0/beta0, per-mode k, a_mask, nu_mask_raw, and the log-scale scalars
# log_hbar, log_sigma_m, log_tau, log_var) plus these embedding-like tables:
NO_DECAY_TABLES = ("embedding.E_U", "embedding.P", "rec_decoder.pos", "embedding.weight")


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------

def _set_path(d: dict, key: str, value) -> None:
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def _coerce(cls, d: dict) -> dict:
    """YAML 1.1 reads '2e-3' as a string: cast numeric strings for float-typed fields."""
    out = dict(d)
    for f in dataclasses.fields(cls):
        v = out.get(f.name)
        if isinstance(v, (str, int)) and not isinstance(v, bool) and "float" in str(f.type):
            try:
                out[f.name] = float(v)
            except ValueError:
                pass
    return out


def config_from_dict(d: dict) -> TrainConfig:
    d = _coerce(TrainConfig, d)
    model = ModelConfig(**_coerce(ModelConfig, d.pop("model", None) or {}))
    noise = NoiseConfig(**_coerce(NoiseConfig, d.pop("noise", None) or {}))
    names = {f.name for f in dataclasses.fields(TrainConfig)}
    bad = set(d) - names
    if bad:
        raise ValueError(f"unknown config keys: {sorted(bad)}")
    cfg = TrainConfig(model=model, noise=noise, **d)
    if cfg.model_type not in MODEL_TYPES:
        raise ValueError(f"model_type must be one of {MODEL_TYPES}, got {cfg.model_type!r}")
    if cfg.model_type != "pse":
        BASELINES[cfg.model_type][1](**cfg.baseline)        # validate keys early
    return cfg


def load_config(path, overrides=()) -> TrainConfig:
    d = yaml.safe_load(Path(path).read_text()) or {}
    for o in overrides:
        k, _, v = o.partition("=")
        if not _:
            raise ValueError(f"--set expects key=value, got {o!r}")
        _set_path(d, k.strip(), yaml.safe_load(v))
    return config_from_dict(d)


def total_steps(cfg: TrainConfig) -> int:
    return max(1, round(cfg.total_tokens / (cfg.batch_size * cfg.seq_len)))


def warmup_steps(cfg: TrainConfig, T: int) -> int:
    return max(1, min(cfg.warmup_steps, int(0.1 * T)))


def late_start(cfg: TrainConfig, T: int) -> int:
    """First step that uses ``late_probes`` (the last 10% of steps)."""
    return T - int(round(0.1 * T))


def lr_at(cfg: TrainConfig, T: int, s):
    """LR of update number s (0-based): linear warmup to lr, then cosine to 0 at s = T - 1.
    Works on python numbers and on mx arrays (inside the optimizer)."""
    W = warmup_steps(cfg, T)
    if isinstance(s, mx.array):
        s = s.astype(mx.float32)
        warm = cfg.lr * (s + 1) / W
        prog = mx.clip((s - W + 1) / max(T - W, 1), 0.0, 1.0)
        cos = cfg.lr * 0.5 * (1 + mx.cos(math.pi * prog))
        return mx.where(s < W, warm, cos)
    if s < W:
        return cfg.lr * (s + 1) / W
    prog = min(max((s - W + 1) / max(T - W, 1), 0.0), 1.0)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * prog))


# --------------------------------------------------------------------------------------------
# Model / optimizer
# --------------------------------------------------------------------------------------------

def build_model(cfg: TrainConfig) -> nn.Module:
    mx.random.seed(cfg.seed)
    if cfg.model_type == "pse":
        assert cfg.model.max_len >= cfg.seq_len
        model = PhaseSpaceEncoder(cfg.model, checkpoint=cfg.act_checkpoint)
    else:
        cls, ccls = BASELINES[cfg.model_type]
        kw = {"vocab_size": cfg.model.vocab_size, "max_len": cfg.seq_len, **cfg.baseline}
        model = cls(ccls(**kw))
    mx.eval(model.parameters())
    return model


def no_decay(path: str, p: mx.array) -> bool:
    return p.ndim < 2 or any(path.endswith(t) for t in NO_DECAY_TABLES)


def decay_split(model) -> tuple[list[str], list[str]]:
    flat = tree_flatten(model.trainable_parameters())
    nd = [k for k, v in flat if no_decay(k, v)]
    return [k for k, v in flat if not no_decay(k, v)], nd


def build_optimizer(cfg: TrainConfig, T: int):
    sched = partial(lr_at, cfg, T)
    return optim.MultiOptimizer(
        [optim.AdamW(learning_rate=sched, weight_decay=0.0),
         optim.AdamW(learning_rate=sched, weight_decay=cfg.weight_decay)],
        [no_decay])


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------

def pad_to(ids: np.ndarray, pm: np.ndarray, L: int):
    B, l = ids.shape
    if l > L:
        raise ValueError(f"span longer than seq_len ({l} > {L})")
    if l == L:
        return ids, pm
    out = np.full((B, L), PAD_ID, dtype=ids.dtype)
    m = np.zeros((B, L), dtype=bool)
    out[:, :l], m[:, :l] = ids, pm
    return out, m


class Stream:
    """Batch number ``step`` is a pure function of (seed, step): epoch e uses the permutation
    default_rng([seed, e]); the corruption RNG of a step is default_rng([seed, 1, step])."""

    def __init__(self, ds: SpanDataset, corruptor, batch_size: int, seq_len: int, seed: int):
        self.ds, self.corruptor, self.B, self.L, self.seed = ds, corruptor, batch_size, seq_len, seed
        self.per_epoch = len(ds) // batch_size
        assert self.per_epoch > 0, "dataset smaller than one batch"
        self._perm = (None, None)

    def position(self, step: int) -> dict:
        e, k = divmod(step, self.per_epoch)
        return {"seed": self.seed, "epoch": e, "batch_in_epoch": k}

    def get(self, step: int) -> dict:
        e, k = divmod(step, self.per_epoch)
        if self._perm[0] != e:
            self._perm = (e, np.random.default_rng([self.seed, e]).permutation(len(self.ds)))
        idx = self._perm[1][k * self.B:(k + 1) * self.B]
        ids, pm = pad_to(*self.ds.get_batch(idx), self.L)
        return make_batch(ids, pm, self.corruptor, np.random.default_rng([self.seed, 1, step]))


def eval_batches(cfg: TrainConfig, corruptor) -> list[dict]:
    ds = SpanDataset(cfg.eval_data)
    order = np.random.default_rng(cfg.eval_seed).permutation(len(ds))
    out = []
    for b in range(cfg.eval_batches):
        idx = np.sort(order[b * cfg.batch_size:(b + 1) * cfg.batch_size])
        if len(idx) == 0:
            break
        ids, pm = pad_to(*ds.get_batch(idx), cfg.seq_len)
        out.append(make_batch(ids, pm, corruptor, np.random.default_rng([cfg.eval_seed, 1, b])))
    return out


def swap_views(batch: dict) -> dict:
    out = dict(batch)
    for k in ("ids", "kind", "loss_mask", "weight"):
        out[f"v1_{k}"], out[f"v2_{k}"] = batch[f"v2_{k}"], batch[f"v1_{k}"]
    return out


def step_key(seed: int, step: int):
    return mx.random.key(int(seed) * 1_000_003 + int(step) + 1)


# --------------------------------------------------------------------------------------------
# Loss functions per model type
# --------------------------------------------------------------------------------------------

def separate_aux(cfg: TrainConfig) -> bool:
    """PSE aux statistics from a separate no-grad forward (same key, same probes) instead of
    inside the differentiated forward. Needed with compile + activation checkpointing: in MLX
    0.32.5, mx.compile(value_and_grad(...)) of the encoder with checkpoint=True and return_aux
    raises 'unordered_map::at: key not found' for n_blocks >= 4."""
    if cfg.model_type != "pse":
        return False
    if cfg.aux_mode == "auto":
        return cfg.compile and cfg.act_checkpoint
    return cfg.aux_mode == "separate"


def make_loss_fn(cfg: TrainConfig, model, n_probes: int | None = None):
    """-> f(batch, key) -> (loss, metrics)."""
    t = cfg.model_type
    if t == "pse":
        aux = not separate_aux(cfg)
        return lambda batch, key: pse_loss(model, batch, key, cfg.alpha_sent, cfg.gamma_rec,
                                           n_probes=n_probes, concat=cfg.concat_views, aux=aux)
    if t == "bert":
        def f(batch, key):
            l1, m1 = model.loss(batch)
            l2, m2 = model.loss(swap_views(batch))
            return 0.5 * (l1 + l2), {k: 0.5 * (m1[k] + m2[k]) for k in m1}
        return f
    return lambda batch, key: model.loss(batch)


def make_step(cfg: TrainConfig, model, opt, n_probes=None):
    loss_fn = make_loss_fn(cfg, model, n_probes)
    vg = nn.value_and_grad(model, loss_fn)

    def step(batch, key):
        (loss, metrics), grads = vg(batch, key)
        grads, gnorm = optim.clip_grad_norm(grads, cfg.grad_clip)
        ok = mx.isfinite(loss) & mx.isfinite(gnorm)
        # No in-graph gating (mx.where over every parameter cost ~200 ms/step at full size):
        # the loop keeps references to the pre-step parameters/optimizer state and restores
        # them before writing the diagnostic checkpoint if ok is false.
        opt.update(model, grads)
        return {**metrics, "grad_norm": gnorm, "ok": ok}

    if cfg.compile:
        state = [model.state, opt.state, mx.random.state]
        step = mx.compile(step, inputs=state, outputs=state)
    if not separate_aux(cfg):
        return step, None

    def aux_fn(batch, key):
        return pse_aux(model, batch, key, n_probes=n_probes, concat=cfg.concat_views)

    if cfg.compile:
        aux_fn = mx.compile(aux_fn, inputs=[model.state])
    return step, aux_fn


# --------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------

class TokenAgg:
    """Pools per-position NLL / hit over loss positions (weighted, unweighted) and by kind."""

    def __init__(self):
        self.s = {"w_nll": 0.0, "nll": 0.0, "hit": 0.0, "n_loss": 0.0}
        self.k = {k: np.zeros(3) for k in KIND_NAMES}   # sum nll, sum hit, count

    def add(self, nll, hit, kind, loss_mask, weight, pm):
        lm = loss_mask & pm
        self.s["w_nll"] += float((weight * nll)[lm].sum())
        self.s["nll"] += float(nll[lm].sum())
        self.s["hit"] += float(hit[lm].sum())
        self.s["n_loss"] += float(lm.sum())
        for k in KIND_NAMES:
            sel = pm & (kind == k)
            self.k[k] += (nll[sel].sum(), hit[sel].sum(), sel.sum())

    def result(self) -> dict:
        n = max(self.s["n_loss"], 1.0)
        out = {"tok_loss": self.s["w_nll"] / n, "tok_nll": self.s["nll"] / n,
               "tok_acc": self.s["hit"] / n}
        for k, name in KIND_NAMES.items():
            snll, shit, c = self.k[k]
            out[f"nll_{name}"] = float(snll / c) if c else None
            out[f"acc_{name}"] = float(shit / c) if c else None
            out[f"n_{name}"] = int(c)
        return out


def _tok_add(agg, logp, batch, v, sl):
    tgt = batch["ids"][sl]
    nll = -mx.take_along_axis(logp, tgt[..., None], axis=-1)[..., 0]
    hit = mx.argmax(logp, axis=-1) == tgt
    mx.eval(nll, hit)
    # positions with a special clean target ([UNK]) are excluded for every model type (the PSE
    # readouts give them probability 0)
    agg.add(np.array(nll), np.array(hit), np.array(batch[f"{v}_kind"][sl]),
            np.array(batch[f"{v}_loss_mask"][sl]), np.array(batch[f"{v}_weight"][sl]),
            np.array(batch["pad_mask"][sl] & target_ok(tgt)))


def nn_median_sq_dist(E: mx.array, n_sub: int = NN_SUBSET, seed: int = 0) -> float:
    """Median over a fixed random subset of rows (non-special) of the squared distance to the
    nearest other row of E."""
    V = E.shape[0]
    rows = np.random.default_rng(seed).choice(np.arange(N_SPECIAL, V), size=min(n_sub, V - N_SPECIAL),
                                              replace=False)
    X = E[mx.array(rows)]
    Er = E[N_SPECIAL:]
    d2 = (X * X).sum(1)[:, None] + (Er * Er).sum(1)[None, :] - 2 * X @ Er.T
    d2 = mx.where(mx.array(rows - N_SPECIAL)[:, None] == mx.arange(V - N_SPECIAL)[None, :], mx.inf, d2)
    return float(np.median(np.array(mx.min(d2, axis=1))))


def pse_scalars(model) -> dict:
    hbar = float(model.hbar)
    sm = float(mx.exp(model.decoder.log_sigma_m))
    return {"hbar": hbar, "sigma_m": sm, "tau": float(mx.exp(model.sentence_head.log_tau)),
            "hbar_over_sigma_m2": hbar / (sm * sm)}


def evaluate(cfg: TrainConfig, model, batches: list[dict]) -> dict:
    t0 = time.time()
    agg = TokenAgg()
    sums, n = {}, 0
    t = cfg.model_type
    model.eval()
    try:
        for bi, batch in enumerate(batches):
            B = batch["ids"].shape[0]
            ch = range(0, B, cfg.eval_chunk)
            key = mx.random.key(cfg.eval_seed + 7919 * bi)
            mx.random.seed(cfg.eval_seed + bi)
            if t == "pse":
                hb = model.hbar
                mus, Ss, near, nreal = {"v1": [], "v2": []}, {"v1": [], "v2": []}, 0.0, 0.0
                for v in ("v1", "v2"):
                    for c in ch:
                        sl = slice(c, c + cfg.eval_chunk)
                        st = model.encode(batch[f"{v}_ids"][sl], batch["pad_mask"][sl],
                                          cov_mode=cfg.eval_cov_mode, n_probes=cfg.late_probes,
                                          key=key)
                        _tok_add(agg, model.log_probs(st), batch, v, sl)
                        mu, S = model.sentence_from_state(st, batch["pad_mask"][sl])
                        m = batch["pad_mask"][sl][..., None]
                        close = (st.det <= 1.05 * hb * hb / 4) & m
                        near += float(close.sum())
                        nreal += float(m.sum()) * st.a.shape[-1]
                        mx.eval(mu, S)
                        mus[v].append(mu)
                        Ss[v].append(S)
                mu1, S1 = mx.concatenate(mus["v1"]), mx.concatenate(Ss["v1"])
                mu2, S2 = mx.concatenate(mus["v2"]), mx.concatenate(Ss["v2"])
                l_sent, sm = info_nce(model, mu1, S1, mu2, S2)
                l_rec = 0.0
                for c in ch:
                    sl = slice(c, c + cfg.eval_chunk)
                    m = batch["pad_mask"][sl]
                    nm = (m & target_ok(batch["ids"][sl])).sum()
                    l_rec = l_rec + rec_term(model, mu1[sl], S1[sl], batch["ids"][sl], m, key) * nm
                l_rec = l_rec / (batch["pad_mask"] & target_ok(batch["ids"])).sum()
                vals = {"sent_loss": l_sent, "rec_loss": l_rec, **sm,
                        "frac_near_bound": mx.array(near / max(nreal, 1.0))}
            else:
                if t == "bert":
                    vals = {k: 0.5 * (a + b) for (k, a), b in
                            zip(model.loss(batch)[1].items(), model.loss(swap_views(batch))[1].values())}
                else:
                    vals = dict(model.loss(batch)[1])
                vals = {f"loss_{k}" if k.startswith("tok_") else k: v for k, v in vals.items()}
                bert = {"bert": model, "simcse": getattr(model, "bert", None)}.get(t)
                if bert is not None:
                    for v in ("v1", "v2"):
                        for c in ch:
                            sl = slice(c, c + cfg.eval_chunk)
                            lg = bert.logits_from_hidden(bert.hidden(batch[f"{v}_ids"][sl],
                                                                     batch["pad_mask"][sl]))
                            _tok_add(agg, lg - mx.logsumexp(lg, axis=-1, keepdims=True), batch, v, sl)
            mx.eval(vals)
            for k, x in vals.items():
                sums[k] = sums.get(k, 0.0) + float(x)
            n += 1
    finally:
        model.train()
    out = {k: v / max(n, 1) for k, v in sums.items()}
    if agg.s["n_loss"] > 0:
        out.update(agg.result())
    if t == "pse":
        out["loss"] = out["tok_loss"] + cfg.alpha_sent * out["sent_loss"] + cfg.gamma_rec * out["rec_loss"]
        sc = pse_scalars(model)
        out.update(sc)
        nn2 = nn_median_sq_dist(model.E_U)
        out["nn_median_sq_dist"] = nn2
        out["hbar_over_nn2"] = sc["hbar"] / nn2
        out["cov_mode"] = cfg.eval_cov_mode
    out["eval_batches"] = n
    out["eval_sec"] = time.time() - t0
    return out


# --------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------

def save_checkpoint(path: Path, model, opt, cfg: TrainConfig, run_state: dict, extra=None):
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    mx.save_safetensors(str(tmp / "model.safetensors"), dict(tree_flatten(model.parameters())))
    ost = dict(tree_flatten(opt.state))
    if ost:
        mx.save_safetensors(str(tmp / "optimizer.safetensors"), ost)
    meta = {"config": cfg.to_dict(), **run_state, **(extra or {})}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=_json_default))
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)


def load_checkpoint(path: Path, model, opt) -> dict:
    w = mx.load(str(path / "model.safetensors"))
    model.update(tree_unflatten(list(w.items())))
    op = path / "optimizer.safetensors"
    if op.exists():
        opt.state = tree_unflatten(list(mx.load(str(op)).items()))
    mx.eval(model.parameters(), opt.state)
    return json.loads((path / "meta.json").read_text())


def latest_checkpoint(ckdir: Path) -> Path | None:
    best, best_step = None, -1
    for p in ckdir.glob("*"):
        if p.name.startswith(("step_", "final")) and (p / "meta.json").exists():
            s = json.loads((p / "meta.json").read_text())["step"]
            if s > best_step:
                best, best_step = p, s
    return best


def prune_checkpoints(ckdir: Path, keep: int) -> None:
    steps = sorted(p for p in ckdir.glob("step_*") if not p.name.endswith(".tmp"))
    for p in steps[:-keep] if keep > 0 else steps:
        shutil.rmtree(p)


# --------------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------------

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, mx.array):
        return np.array(o).tolist()
    raise TypeError(type(o))


class Logger:
    def __init__(self, path: Path, quiet=False):
        self.path, self.quiet = path, quiet

    def write(self, rec: dict):
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=_json_default) + "\n")

    def say(self, msg: str):
        if not self.quiet:
            print(msg, flush=True)


def _fmt(x, nd=4):
    return "nan" if x is None else f"{x:.{nd}g}"


# --------------------------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------------------------

def run(cfg: TrainConfig, run_dir, resume: bool = False, max_steps: int | None = None,
        quiet: bool = False) -> dict:
    run_dir = Path(run_dir)
    ckdir = run_dir / "ckpt"
    ckdir.mkdir(parents=True, exist_ok=True)
    log = Logger(run_dir / "log.jsonl", quiet)
    T = total_steps(cfg)
    end = T if max_steps is None else min(T, max_steps)
    is_pse = cfg.model_type == "pse"

    model = build_model(cfg)
    opt = build_optimizer(cfg, T)
    opt.init(model.trainable_parameters())
    mx.eval(opt.state)
    rs = {"step": 0, "tokens": 0, "violations_total": 0, "aux_steps": 0}
    if resume:
        ck = latest_checkpoint(ckdir)
        if ck is None:
            log.say(f"[resume] no checkpoint in {ckdir}; starting from scratch")
        else:
            meta = load_checkpoint(ck, model, opt)
            rs = {k: meta.get(k, 0) for k in rs}
            log.say(f"[resume] {ck.name}: step {rs['step']}, tokens {rs['tokens']}")
    elif (run_dir / "log.jsonl").exists():
        (run_dir / "log.jsonl").unlink()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    nd, ndk = decay_split(model)
    if rs["step"] == 0:
        log.write({"setup": True, "model_type": cfg.model_type, "total_steps": T,
                   "warmup": warmup_steps(cfg, T), "late_probe_start": late_start(cfg, T) if is_pse else None,
                   "params": sum(v.size for _, v in tree_flatten(model.parameters())),
                   "no_decay_params": ndk})

    corruptor = load_corruptor(cfg.data_dir, cfg.model.vocab_size, cfg.noise)
    stream = Stream(SpanDataset(cfg.data), corruptor, cfg.batch_size, cfg.seq_len, cfg.seed)
    ev = eval_batches(cfg, load_corruptor(cfg.data_dir, cfg.model.vocab_size, cfg.noise)) \
        if cfg.eval_batches > 0 else []
    ls = late_start(cfg, T)
    steps = {}

    def get_step(s):
        np_ = (cfg.late_probes if s >= ls else cfg.model.n_probes) if is_pse else None
        if np_ not in steps:
            steps[np_] = make_step(cfg, model, opt, np_)
        return steps[np_]

    def do_eval(step):
        r = evaluate(cfg, model, ev)
        r.update(eval=True, step=step, tokens=rs["tokens"])
        log.write(r)
        if is_pse:
            log.say(f"[eval {step}] tok {_fmt(r['tok_loss'])} nll {_fmt(r['tok_nll'])} acc {_fmt(r['tok_acc'])}"
                    f" | sent {_fmt(r['sent_loss'])} acc {_fmt(r['sent_acc'])} | rec {_fmt(r['rec_loss'])}"
                    f" | hbar/nn2 {_fmt(r['hbar_over_nn2'])} | {r['eval_sec']:.0f}s")
        else:
            log.say(f"[eval {step}] " + " ".join(f"{k} {_fmt(v)}" for k, v in r.items()
                                                  if isinstance(v, float) and k != "eval_sec"))
        return r

    win, dts = [], []
    last_eval = None
    mx.reset_peak_memory()
    step = rs["step"]
    while step < end:
        batch = stream.get(step)
        real = int(np.array(batch["pad_mask"]).sum())
        if is_pse:
            batch = add_readout_index(batch, cfg.idx_bucket)
        mx.random.seed(cfg.seed * 1_000_003 + step + 7)
        prev = (model.trainable_parameters(), tree_map(lambda x: x, opt.state))   # references only
        fn, aux_fn = get_step(step)
        key = step_key(cfg.seed, step)
        t0 = time.perf_counter()
        a = {}
        if aux_fn is not None and (step % cfg.aux_every == 0 or (step + 1) % cfg.log_every == 0
                                       or step + 1 == end):
            a = aux_fn(batch, key)       # pre-update parameters: the forward the step differentiates
        m = {**fn(batch, key), **a}
        mx.eval(m)
        dt = time.perf_counter() - t0
        if not bool(m["ok"]):
            model.update(prev[0])
            opt.state = prev[1]
            _abort(cfg, model, opt, run_dir, rs, step, batch, m, log)
        step += 1
        rs["step"], rs["tokens"] = step, rs["tokens"] + real
        if "violations" in m:
            rs["violations_total"] += int(m["violations"])
            rs["aux_steps"] += 1
        win.append({k: np.array(v) for k, v in m.items() if k != "ok"})
        dts.append(dt)
        if step % cfg.log_every == 0 or step == end:
            rec = {"step": step, "tokens": rs["tokens"], "lr": lr_at(cfg, T, step - 1)}
            for k in dict.fromkeys(k for w in win for k in w if k != "out_min_det_ratio"):
                vals = np.stack([w[k] for w in win if k in w]).astype(np.float64)
                rec[k] = vals.mean(0).tolist() if k.startswith("blk_") else float(vals.mean())
            rec["grad_norm_max"] = float(max(w["grad_norm"] for w in win))
            # median: robust to the steps that (re)compile for a new shape
            rec["ms_per_step"] = 1000 * float(np.median(dts))
            rec["ms_per_step_mean"] = 1000 * float(np.mean(dts))
            rec["peak_mem_gb"] = mx.get_peak_memory() / 1e9
            if is_pse:
                rec["violations_window"] = int(sum(int(w.get("violations", 0)) for w in win))
                rec["violations_total"] = rs["violations_total"]
                rec["aux_steps_total"] = rs["aux_steps"]        # steps whose violations were counted
                rec["out_min_det_ratio"] = float(min(w["out_min_det_ratio"] for w in win
                                                     if "out_min_det_ratio" in w))
                rec["out_gross_viol"] = int(sum(int(w.get("out_gross_viol", 0)) for w in win))
                rec.pop("violations", None)
                rec.update(pse_scalars(model))
            log.write(rec)
            msg = (f"step {step}/{T} | loss {_fmt(rec['loss'])}"
                   + (f" tok {_fmt(rec['tok_loss'])} sent {_fmt(rec['sent_loss'])} rec {_fmt(rec['rec_loss'])}"
                      if is_pse else "")
                   + f" | gn {_fmt(rec['grad_norm'], 3)} | lr {rec['lr']:.2e} | {rec['ms_per_step']:.0f} ms/step"
                   + f" | {rec['peak_mem_gb']:.2f} GB")
            if is_pse:
                msg += (f" | hbar {_fmt(rec['hbar'])} viol {rec['violations_total']}"
                        f" | lam {_fmt(min(rec['blk_lam']), 3)}..{_fmt(max(rec['blk_lam']), 3)}"
                        f" |r| max {_fmt(max(rec['blk_abs_r']), 3)} sb max {_fmt(max(rec['blk_sb']), 3)}")
            log.say(msg)
            win, dts = [], []
        if ev and (step % cfg.eval_every == 0 or step == end):
            last_eval = do_eval(step)
        if step % cfg.ckpt_every == 0 and step != T:
            save_checkpoint(ckdir / f"step_{step:06d}", model, opt, cfg, {**rs, "data": stream.position(step)})
            prune_checkpoints(ckdir, cfg.keep_ckpts)
    # end of this invocation
    if rs["step"] == T:
        save_checkpoint(ckdir / "final", model, opt, cfg, {**rs, "data": stream.position(step)})
    elif not (ckdir / f"step_{step:06d}").exists():
        save_checkpoint(ckdir / f"step_{step:06d}", model, opt, cfg, {**rs, "data": stream.position(step)})
        prune_checkpoints(ckdir, cfg.keep_ckpts)
    return {"step": rs["step"], "total_steps": T, "violations_total": rs["violations_total"],
            "eval": last_eval, "model": model}


def _abort(cfg, model, opt, run_dir, rs, step, batch, m, log):
    """Non-finite loss or gradient: the update was not applied (gated in the step). Save the
    pre-update state, the batch and the names of parameters with non-finite gradients, then exit."""
    bad = []
    try:
        loss_fn = make_loss_fn(cfg, model, cfg.model.n_probes if cfg.model_type == "pse" else None)
        (_, _), g = nn.value_and_grad(model, loss_fn)(batch, step_key(cfg.seed, step))
        bad = [k for k, v in tree_flatten(g) if not bool(mx.all(mx.isfinite(v)))]
    except Exception as e:                                   # diagnostics must not mask the abort
        bad = [f"<gradient recomputation failed: {e!r}>"]
    path = run_dir / "ckpt" / f"diag_step_{step:06d}"
    metrics = {k: np.array(v).tolist() for k, v in m.items()}
    save_checkpoint(path, model, opt, cfg, {**rs, "step": step},
                    {"abort": True, "metrics": metrics, "nonfinite_grads": bad})
    np.savez(path / "batch.npz", **{k: np.array(v) for k, v in batch.items()})
    msg = (f"ABORT at step {step}: non-finite loss ({metrics.get('loss')}) or gradient norm "
           f"({metrics.get('grad_norm')}). Update not applied. Non-finite gradients in: "
           f"{bad[:10]}{' ...' if len(bad) > 10 else ''}. Diagnostic checkpoint: {path}")
    log.write({"abort": True, "step": step, "metrics": metrics, "nonfinite_grads": bad})
    print(msg, file=sys.stderr, flush=True)
    raise SystemExit(2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    run_dir = a.run_dir or f"runs/{Path(a.config).stem}"
    out = run(cfg, run_dir, resume=a.resume, max_steps=a.max_steps)
    print(f"done: step {out['step']}/{out['total_steps']}, constraint violations {out['violations_total']}")


if __name__ == "__main__":
    main()

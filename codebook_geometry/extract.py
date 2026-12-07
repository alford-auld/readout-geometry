"""Shared, resumable per-sentence Fisher extraction cache (spec sections 2.2, 2.3).

One call of :func:`fisher_for_text` does, for one source text:

1. prompt = ``tasks.format_prompt(task, sentence)`` (or the given ``prompt``), tokenised with
   the fast tokenizer (no truncation);
2. greedy decoding with HF ``generate`` (KV cache; ``cm.greedy`` is ~10x slower), then teacher
   forcing on that output; greediness is re-checked under teacher forcing (``greedy_consistent``
   = fraction of steps where the teacher-forced argmax equals the generated token). Alternatively
   ``out_ids`` teacher-forces a given output (used e.g. for the random-init control, which is run on
   the trained model's output so both have the same steps);
3. :func:`codebook_geometry.fisher.step_fisher` (top-K head Fisher pulled back to every source
   position, about the final normed encoder output H when ``layer is None``, or about the input of
   encoder block ``layer``), accumulated over all output steps with
   :class:`codebook_geometry.fisher.FisherAccumulator`;
4. a per-position float64 eigendecomposition of the accumulated F_j; only summaries are kept
   (raw factors are ~200 MB per sentence).

Cache layout: ``<cache_dir>/<model_tag>/<task>/<H | Lxx>/<key>.npz`` (atomic write: temp file +
``os.replace``). ``model_tag`` = model name with "/" -> "__", plus ``__random_init`` for a
random-init model. A cached file is reused only if it is *compatible* with the request: same
format version, prompt, layer, K, and either the same ``max_new_tokens`` or a cached output that
ended with EOS within the new limit (then the greedy output cannot differ); and, if ``out_ids`` is
given, the same output ids. Anything else is recomputed and overwritten (never silently reused).

Stored per sentence (see :class:`SentenceFisher`): prompt, ids, tokens, char offsets, position
types, output, lexical overlap, exact-copy flag, the leaf states, per-step dropped mass /
entropy / trace per position, per-step-and-row squared factor-row norms (for the isotropic null of
S2), per position the FULL eigenvalue spectrum (min(T(K-1), d) values, float32) and the
eigenvectors up to the 99% trace threshold (float16 on disk; re-orthonormalised on load with a
QR that preserves the nested leading spans, so ``basis(j, 90) ⊂ basis(j, 95) ⊂ basis(j, 99)``).
Optionally (``growth_steps``) spectra summaries of the partial sums F_j^{(<=t)}.
"""
from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

FORMAT_VERSION = 1
THRESHOLDS = (90, 95, 99)
STORE_THR = 99                    # eigenvectors kept up to this % of the trace

__all__ = ["SentenceFisher", "fisher_for_text", "load_cached", "cache_path", "model_tag", "layer_tag",
           "prefix_len_for", "rank_at", "FORMAT_VERSION"]


# --------------------------------------------------------------------------------------------
# small helpers


def model_tag(cm_or_name, random_init: bool | None = None) -> str:
    """Directory tag of a model: ``google/flan-t5-base`` -> ``google__flan-t5-base``; a random-init
    :class:`CodebookModel` gets ``__random_init`` appended. Strings that already are tags pass through."""
    if isinstance(cm_or_name, str):
        tag = cm_or_name.replace("/", "__")
        if random_init and not tag.endswith("__random_init"):
            tag += "__random_init"
        return tag
    ri = cm_or_name.random_init if random_init is None else random_init
    return model_tag(cm_or_name.name or "model", ri)


def layer_tag(layer: int | None) -> str:
    return "H" if layer is None else f"L{int(layer):02d}"


def cache_path(cache_dir, model, task: str, layer: int | None, key: str) -> Path:
    """``<cache_dir>/<model_tag>/<task>/<H|Lxx>/<key>.npz``; ``model`` is a name, tag or CodebookModel."""
    return Path(cache_dir) / model_tag(model) / task / layer_tag(layer) / f"{key}.npz"


def rank_at(lam, threshold: float) -> np.ndarray:
    """Rank at ``threshold`` (fraction in (0, 1] or percent > 1) for spectra ``lam`` (..., R) descending.
    0 where the trace is 0. Same convention as :func:`codebook_geometry.subspace.rank_at_threshold`."""
    thr = threshold / 100.0 if threshold > 1 else float(threshold)
    lam = np.clip(np.asarray(lam, dtype=np.float64), 0, None)
    tot = lam.sum(-1, keepdims=True)
    ok = tot[..., 0] > 0
    cum = np.cumsum(lam, -1) / np.where(tot > 0, tot, 1.0)
    r = np.minimum(lam.shape[-1], (cum < thr - 1e-12).sum(-1) + 1)
    return np.where(ok, r, 0).astype(np.int64)


def _pr(lam) -> np.ndarray:
    lam = np.clip(np.asarray(lam, dtype=np.float64), 0, None)
    s1, s2 = lam.sum(-1), (lam ** 2).sum(-1)
    return np.where(s2 > 0, s1 ** 2 / np.where(s2 > 0, s2, 1.0), 0.0)


def _orthonormalize_nested(V: np.ndarray) -> np.ndarray:
    """Rows (r, d) -> orthonormal rows spanning the same nested leading subspaces (QR, sign-fixed)."""
    if V.shape[0] == 0:
        return V.astype(np.float64)
    Q, R = np.linalg.qr(np.asarray(V, dtype=np.float64).T)
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return (Q * s).T


def prefix_len_for(tokenizer, prompt: str, sentence: str, input_ids=None):
    """Position types and character offsets of a prompt, from the fast tokenizer's offsets.

    Returns ``(prefix_len, pos_type (L,) int8, offsets (L, 2) int)``: pos_type 0 = sentence token
    (its character span overlaps the LAST occurrence of ``sentence`` in ``prompt``), 1 = other
    (instruction template) token, 2 = special token (EOS). ``prefix_len`` = index of the first
    sentence token. Raises ``ValueError`` if the sentence is not in the prompt or its tokens are
    not a contiguous block followed only by template/special tokens of the expected layout."""
    enc = tokenizer(prompt, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"])
    if input_ids is not None and not np.array_equal(ids, np.asarray(input_ids).ravel()):
        raise ValueError("offset tokenization does not match the model input")
    off = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    start = prompt.rfind(sentence)
    if start < 0 or not sentence:
        raise ValueError("sentence not found in prompt; pass prefix_len explicitly")
    end = start + len(sentence)
    pt = np.empty(len(ids), dtype=np.int8)
    for i, (a, b) in enumerate(off):
        pt[i] = 2 if b <= a else (0 if (b > start and a < end) else 1)
    sent = np.flatnonzero(pt == 0)
    if len(sent) == 0:
        raise ValueError("no sentence tokens found")
    if not np.all(np.diff(sent) == 1):
        raise ValueError("sentence tokens are not contiguous")
    return int(sent[0]), pt, off


# --------------------------------------------------------------------------------------------
# data class


@dataclass
class SentenceFisher:
    """Cached accumulated-Fisher summaries for one source text (one model, task, layer).

    Positions j = 0..L-1 index the encoder input ``input_ids``. Sentence tokens are
    ``[prefix_len : L-1]`` for the standard templates (sentence last, then EOS); ``pos_type``
    gives the general labelling (0 sentence, 1 template, 2 special).
    """

    key: str
    task: str
    layer: int | None
    K: int
    prompt: str
    input_ids: np.ndarray           # (L,)
    tokens: list[str]
    prefix_len: int
    out_ids: np.ndarray             # (T,) generated tokens = teacher-forcing targets (incl. EOS if reached)
    out_text: str
    overlap: float                  # tasks.lexical_overlap(sentence, out_text)["out_in_src"]
    exact_copy: bool
    H: np.ndarray                   # (L, d) leaf states (float16 unless that overflows)
    eps: np.ndarray                 # (T,) dropped mass outside the top K
    entropy: np.ndarray             # (T,) full-distribution entropy (nats)
    trace_steps: np.ndarray         # (T, L) tr F_j^{(t)}
    lam: list[np.ndarray]           # per position: eigenvalues (descending) up to the 99% threshold
    V: list[np.ndarray]             # per position: (r99, d) orthonormal rows (float64 in memory)
    trace: np.ndarray               # (L,) tr F_j^{(<=T)} (= trace_steps.sum(0))
    pr: np.ndarray                  # (L,) participation ratio of the full spectrum
    ranks: dict[int, np.ndarray]    # {90, 95, 99: (L,)}
    # additions (not in the original interface sketch)
    sentence: str = ""
    lam_full: np.ndarray | None = None      # (L, R) full spectrum, R = min(T*K, d), float32
    pos_type: np.ndarray | None = None      # (L,) int8
    offsets: np.ndarray | None = None       # (L, 2) char offsets into prompt
    row_norm2: np.ndarray | None = None     # (T, K, L) squared norms of the pulled-back factor rows
    growth: dict | None = None              # optional partial-sum summaries, see fisher_for_text
    meta: dict = field(default_factory=dict)

    @property
    def L(self) -> int:
        return int(len(self.input_ids))

    @property
    def T(self) -> int:
        return int(len(self.out_ids))

    @property
    def d(self) -> int:
        return int(self.H.shape[1])

    @property
    def rank_ceiling(self) -> int:
        """Upper bound on rank F_j: min(T (K - 1), d) (each step's head covariance has rank <= K - 1)."""
        return int(min(self.T * (self.K - 1), self.d))

    @property
    def sentence_positions(self) -> np.ndarray:
        return np.flatnonzero(self.pos_type == 0) if self.pos_type is not None else \
            np.arange(self.prefix_len, self.L - 1)

    def rank(self, thr: float) -> np.ndarray:
        """(L,) rank at any threshold (percent or fraction), from the full spectrum."""
        t = int(round(thr * 100)) if thr <= 1 else thr
        if t in self.ranks:
            return self.ranks[t]
        return rank_at(self.lam_full, thr)

    def basis(self, j: int, thr: int = 95) -> np.ndarray:
        """(r_thr, d) orthonormal rows of the local visible subspace of position j (thr in percent)."""
        r = int(self.rank(thr)[j])
        Vj = self.V[j]
        if r > Vj.shape[0]:
            raise ValueError(f"threshold {thr} needs rank {r} > stored {Vj.shape[0]} (stored up to {STORE_THR}%)")
        return Vj[:r]


# --------------------------------------------------------------------------------------------
# load / save


def _scalar(z, k, default=None):
    if k not in z:
        return default
    v = z[k]
    return v.item() if v.shape == () else v


def _from_npz(z: dict) -> SentenceFisher:
    L = int(len(z["input_ids"]))
    offs = np.asarray(z["v_offsets"])
    vecs = np.asarray(z["vecs"])
    lam_full = np.asarray(z["lam_full"], dtype=np.float32)
    r99 = np.asarray(z["rank_99"])
    V = [_orthonormalize_nested(vecs[offs[j]:offs[j + 1]]) for j in range(L)]
    lam = [lam_full[j, : r99[j]].astype(np.float64) for j in range(L)]
    layer = int(_scalar(z, "layer"))
    layer = None if layer < 0 else layer
    growth = None
    if "growth_t" in z:
        growth = {k[len("growth_"):]: np.asarray(z[k]) for k in z if k.startswith("growth_")}
    meta = {k[len("meta_"):]: _scalar(z, k) for k in z if k.startswith("meta_")}
    return SentenceFisher(
        key=str(_scalar(z, "key")), task=str(_scalar(z, "task")), layer=layer, K=int(_scalar(z, "K")),
        prompt=str(_scalar(z, "prompt")), input_ids=np.asarray(z["input_ids"]),
        tokens=[str(t) for t in z["tokens"]], prefix_len=int(_scalar(z, "prefix_len")),
        out_ids=np.asarray(z["out_ids"]), out_text=str(_scalar(z, "out_text")),
        overlap=float(_scalar(z, "overlap")), exact_copy=bool(_scalar(z, "exact_copy")),
        H=np.asarray(z["H"]), eps=np.asarray(z["eps"], dtype=np.float64),
        entropy=np.asarray(z["entropy"], dtype=np.float64),
        trace_steps=np.asarray(z["trace_steps"], dtype=np.float64), lam=lam, V=V,
        trace=np.asarray(z["trace"], dtype=np.float64), pr=np.asarray(z["pr"], dtype=np.float64),
        ranks={t: np.asarray(z[f"rank_{t}"]) for t in THRESHOLDS},
        sentence=str(_scalar(z, "sentence", "")), lam_full=lam_full,
        pos_type=np.asarray(z["pos_type"]), offsets=np.asarray(z["offsets"]),
        row_norm2=np.asarray(z["row_norm2"]) if "row_norm2" in z else None,
        growth=growth, meta=meta)


def _compatible(z: dict, *, K=None, max_new_tokens=None, prompt=None, out_ids=None) -> bool:
    if int(_scalar(z, "version", -1)) != FORMAT_VERSION:
        return False
    if prompt is not None and str(_scalar(z, "prompt")) != prompt:
        return False
    if K is not None and int(_scalar(z, "K")) != int(K):
        return False
    if out_ids is not None:
        return np.array_equal(np.asarray(z["out_ids"]), np.asarray(out_ids).ravel())
    if max_new_tokens is not None and str(_scalar(z, "meta_decode")) == "greedy":
        old = int(_scalar(z, "max_new_tokens"))
        if old != int(max_new_tokens):
            finished = bool(_scalar(z, "finished"))
            if not (finished and len(z["out_ids"]) <= int(max_new_tokens)):
                return False
    elif max_new_tokens is not None and str(_scalar(z, "meta_decode")) != "greedy":
        return False                        # cached output was forced; a greedy request needs greedy
    return True


def load_cached(cache_dir, model_name, task: str, layer: int | None, key: str, *, K: int | None = None,
                max_new_tokens: int | None = None, prompt: str | None = None,
                out_ids=None) -> SentenceFisher | None:
    """Load a cached :class:`SentenceFisher` or None. ``model_name``: HF name, model tag or a
    CodebookModel (random-init models are tagged separately, see :func:`model_tag`; for a name
    string of a random-init model pass the tag, e.g. ``"google/flan-t5-base__random_init"``).
    The optional keyword checks (K, max_new_tokens, prompt, out_ids) return None for an
    incompatible file (see the module docstring); without them any readable file is returned."""
    path = cache_path(cache_dir, model_name, task, layer, key)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as zf:
            z = {k: zf[k] for k in zf.files}
    except Exception:                       # truncated / corrupt file: treat as missing
        return None
    if int(_scalar(z, "version", -1)) != FORMAT_VERSION:
        return None
    if not _compatible(z, K=K, max_new_tokens=max_new_tokens, prompt=prompt, out_ids=out_ids):
        return None
    return _from_npz(z)


def _atomic_savez(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------
# computation


def _is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return "out of memory" in s or "failed to allocate" in s


@torch.no_grad()
def _greedy_generate(cm, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """(1, 1 + T) greedy output (start token first), trimmed after the first EOS; HF generate."""
    ids = cm.model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                            do_sample=False, num_beams=1, max_new_tokens=max_new_tokens)
    D, tg = cm.teacher_forcing(ids[:1])
    return torch.cat([D, tg[:, -1:]], 1)


def _compute(cm, input_ids: np.ndarray, out_ids: np.ndarray | None, K: int, layer: int | None,
             max_new_tokens: int, growth_steps, strategy: str) -> dict:
    from .fisher import FisherAccumulator, leaf_states, step_fisher

    dev = cm.device
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=dev)[None]
    if out_ids is None:
        full = _greedy_generate(cm, ids, max_new_tokens)
        decode = "greedy"
    else:
        start = torch.tensor([[cm.decoder_start_token_id]], device=dev)
        full = torch.cat([start, torch.as_tensor(out_ids, dtype=torch.long, device=dev).view(1, -1)], 1)
        decode = "forced"
    dec, tgt = full[:, :-1], full[:, 1:]
    eos = cm.eos_token_id
    finished = bool(eos is not None and int(tgt[0, -1]) == eos)
    leaf = leaf_states(cm, ids, None, layer)                                  # (1, L, d)
    sf = step_fisher(cm, leaf, dec, None, K=K, layer=layer, strategy=strategy, targets=tgt)
    T, Kk, L, d = sf.G.shape
    greedy_ok = float((sf.idx[:, 0] == tgt[0]).float().mean())
    eps = sf.dropped.detach().cpu().double().numpy()
    ent = sf.entropy.detach().cpu().double().numpy()
    row_norm2 = sf.G.square().sum(-1).detach().cpu().float().numpy()          # (T, K, L)
    acc = FisherAccumulator(L, d)
    growth_t = sorted({int(t) for t in (growth_steps or ()) if 1 <= int(t) < T})
    g_rows = []
    for t in range(T):
        acc.add(sf.G[t])
        if (t + 1) in growth_t:
            ev = torch.linalg.eigvalsh(acc.dense()).flip(-1).clamp_min(0).numpy()      # (L, d)
            g_rows.append(ev)
    del sf
    trace_steps = acc.trace_per_step().numpy()                                 # (T, L)
    F = acc.dense()
    del acc
    F = 0.5 * (F + F.transpose(1, 2))
    ev, Q = torch.linalg.eigh(F)
    del F
    ev, Q = ev.flip(-1).clamp_min(0).numpy(), Q.flip(-1).numpy()
    R = int(min(T * Kk, d))
    lam_full = ev[:, :R]
    ranks = {t: rank_at(lam_full, t) for t in THRESHOLDS}
    r99 = ranks[STORE_THR]
    vecs = np.concatenate([Q[j, :, : r99[j]].T for j in range(L)], 0) if L else np.zeros((0, d))
    H = leaf[0].detach().cpu().float().numpy()
    with np.errstate(over="ignore"):
        H16 = H.astype(np.float16)
    H_store = H16 if np.all(np.isfinite(H16)) else H
    out = {"out_ids": tgt[0].cpu().numpy(), "finished": finished, "greedy_consistent": greedy_ok,
           "decode": decode, "eps": eps, "entropy": ent, "trace_steps": trace_steps,
           "trace": trace_steps.sum(0), "lam_full": lam_full.astype(np.float32), "pr": _pr(lam_full),
           "vecs": vecs.astype(np.float16), "v_offsets": np.concatenate([[0], np.cumsum(r99)]).astype(np.int64),
           "H": H_store, "row_norm2": row_norm2, "R": R}
    out.update({f"rank_{t}": r for t, r in ranks.items()})
    if g_rows:
        G = np.stack(g_rows)                                                   # (n, L, d)
        out["growth"] = {"t": np.array(growth_t), "pr": _pr(G), "r90": rank_at(G, 90), "r95": rank_at(G, 95),
                         "r99": rank_at(G, 99), "r999": rank_at(G, 99.9),
                         "trace": G.sum(-1)}
    return out


def fisher_for_text(cm, sentence: str, *, task: str, key: str, cache_dir, K: int = 128,
                    layer: int | None = None, max_new_tokens: int = 48, prompt: str | None = None,
                    force: bool = False, prefix_len: int | None = None, out_ids=None,
                    growth_steps: Sequence[int] | None = None, strategy: str = "auto",
                    tag: str | None = None) -> SentenceFisher:
    """Accumulated teacher-forced Fisher summaries for one text, cached (see module docstring).

    ``sentence``: the source sentence; ``prompt`` defaults to ``tasks.format_prompt(task, sentence)``.
    With a custom ``prompt`` the sentence is located in it to find ``prefix_len`` and the position
    types; pass ``prefix_len`` explicitly if the sentence is not a substring of the prompt (all
    tokens from ``prefix_len`` to L-2 are then labelled sentence tokens).
    ``out_ids`` (T,): teacher-force this output instead of greedy decoding (e.g. the trained
    model's output for a random-init control). ``growth_steps``: also store summaries (PR, ranks
    at 90/95/99/99.9%, trace) of the partial sums F^{(<=t)} for these t < T (costs one batched
    eigvalsh per t). ``tag``: override the model directory tag. ``force``: recompute even if a
    compatible cache file exists. On MPS out-of-memory the model is moved to CPU and the sentence
    recomputed (the model stays on CPU afterwards; ``meta['device']`` records it).
    """
    from .tasks import format_prompt, lexical_overlap

    if cm.tokenizer is None:
        raise ValueError("fisher_for_text needs a model with a tokenizer")
    if prompt is None:
        prompt = format_prompt(task, sentence)
    mtag = tag or model_tag(cm)
    path = cache_path(cache_dir, mtag, task, layer, key)
    oi = None if out_ids is None else np.asarray(out_ids, dtype=np.int64).ravel()
    if not force:
        hit = load_cached(cache_dir, mtag, task, layer, key, K=K, max_new_tokens=None if oi is not None else max_new_tokens,
                          prompt=prompt, out_ids=oi)
        if hit is not None and (not growth_steps or hit.growth is not None
                                or not any(1 <= t < hit.T for t in growth_steps)):
            return hit
    input_ids = np.asarray(cm.tokenizer(prompt)["input_ids"], dtype=np.int64)
    if prefix_len is None:
        pl, pos_type, offsets = prefix_len_for(cm.tokenizer, prompt, sentence, input_ids)
    else:
        enc = cm.tokenizer(prompt, return_offsets_mapping=True)
        offsets = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
        pl = int(prefix_len)
        pos_type = np.ones(len(input_ids), dtype=np.int8)
        pos_type[pl:len(input_ids) - 1] = 0
        pos_type[offsets[:, 1] <= offsets[:, 0]] = 2
    t0 = time.time()
    try:
        res = _compute(cm, input_ids, oi, K, layer, max_new_tokens, growth_steps, strategy)
    except RuntimeError as e:
        if not (_is_oom(e) and cm.device.type == "mps"):
            raise
        print(f"  [extract] MPS OOM on {key}; moving model to CPU", flush=True)
        torch.mps.empty_cache()
        cm.to("cpu")
        res = _compute(cm, input_ids, oi, K, layer, max_new_tokens, growth_steps, strategy)
    seconds = time.time() - t0
    tok = cm.tokenizer
    out_text = tok.decode(res["out_ids"], skip_special_tokens=True)
    ov = lexical_overlap(sentence, out_text)
    arrays = {
        "version": np.array(FORMAT_VERSION), "key": np.array(key), "task": np.array(task),
        "layer": np.array(-1 if layer is None else int(layer)), "K": np.array(int(K)),
        "max_new_tokens": np.array(int(max_new_tokens)), "finished": np.array(res["finished"]),
        "prompt": np.array(prompt), "sentence": np.array(sentence), "input_ids": input_ids,
        "tokens": np.array(tok.convert_ids_to_tokens(input_ids.tolist())), "prefix_len": np.array(pl),
        "pos_type": pos_type, "offsets": offsets, "out_ids": res["out_ids"], "out_text": np.array(out_text),
        "overlap": np.array(float(ov["out_in_src"])), "exact_copy": np.array(bool(ov["exact"] == 1.0)),
        "H": res["H"], "eps": res["eps"], "entropy": res["entropy"], "trace_steps": res["trace_steps"],
        "trace": res["trace"], "pr": res["pr"], "lam_full": res["lam_full"], "vecs": res["vecs"],
        "v_offsets": res["v_offsets"], "row_norm2": res["row_norm2"],
        "meta_seconds": np.array(seconds), "meta_device": np.array(str(cm.device)),
        "meta_model": np.array(mtag), "meta_decode": np.array(res["decode"]),
        "meta_greedy_consistent": np.array(res["greedy_consistent"]),
        "meta_src_in_out": np.array(float(ov["src_in_out"])),
        "meta_bigram_out_in_src": np.array(float(ov["bigram_out_in_src"])),
        "meta_rank_ceiling": np.array(int(min(len(res["out_ids"]) * (K - 1), res["H"].shape[1]))),
    }
    arrays.update({f"rank_{t}": res[f"rank_{t}"] for t in THRESHOLDS})
    if "growth" in res:
        arrays.update({f"growth_{k}": v for k, v in res["growth"].items()})
    _atomic_savez(path, arrays)
    if cm.device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    out = load_cached(cache_dir, mtag, task, layer, key)
    if out is None:                                   # pragma: no cover
        raise RuntimeError(f"failed to re-read {path}")
    return out

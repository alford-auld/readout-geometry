"""Word-level codebook on top of a subword (or byte) decoder (spec sections 2.2 "Word-level Fisher", S4.1).

Word-boundary rule (tokenizer-driven, :class:`BoundaryRule`)
-----------------------------------------------------------
A rule is a boolean mask ``starts`` (V,) over the head vocabulary — "this unit begins a new word" —
plus the EOS id. The *boundary set* is ``B = starts | {EOS}``.

* SentencePiece (T5 / FLAN-T5, :meth:`BoundaryRule.from_tokenizer`): a piece starts a word iff its
  string begins with "▁" (U+2581, SentencePiece's whitespace marker). Special tokens (pad,
  ``<extra_id_*>``; not <unk>, which replaces characters inside a word, e.g. "ï" in "naïve")
  and head rows beyond the tokenizer (32100..32127 for T5) also count as starts
  (they are standalone units). Punctuation pieces without "▁" (".", ",", "'", ")" ...) CONTINUE
  the current word, so words are exactly the **whitespace-delimited words** of the decoded text
  ("mat." is one word; "▁", "s", "at" spell "sat").
* Bytes (ByT5): a unit starts a word iff it is the space byte (the space plays the role of "▁":
  it is the first unit of the following word). Same interface, ``kind="byte"``.
* Any other rule: :meth:`BoundaryRule.from_ids` / :meth:`BoundaryRule.from_predicate`.

Segmentation of a decoded sequence (:func:`segment_words`): with targets ``y_0, y_1, ...`` (step t
predicts y_t; EOS and anything after it are not part of a word), step t is a *word-start step*
iff t = 0 or y_t is a start unit; a word spans the steps [s, e) from one word-start step to the
next (or to the EOS step / end).

The word random variable at a word-start step (:func:`enumerate_words`)
-----------------------------------------------------------------------
Given the teacher-forced prefix up to word-start step t, the outcome is
    Y = EOS                         if u_1 = EOS;
    Y = (u_1, ..., u_n)             if u_2..u_n are not in B and u_{n+1} in B   (n <= max_len);
    Y = (u_1, ..., u_max_len)+      ("capped": the word is longer than max_len), u_2.. not in B,
                                     u_{max_len+1} not in B.
u_1 is any non-EOS unit (if it is not a start unit the model is extending the previous word; that
mass is reported as ``nonstart_first_mass``). Probabilities
    p(Y = u_1..u_n) = prod_k p(u_k | prefix, u_<k) * p(B | prefix, u_1..u_n),
    p(capped)       = prod_k p(u_k | ...) * (1 - p(B | prefix, u_1..u_max_len)),
    p(EOS)          = p(EOS | prefix),
form an exact distribution (sum = 1 over all outcomes). Without the boundary factor the
"words" are prefixes of each other and their probabilities do not sum to 1.
Y is a function of the subword sequence, stopped at the step that decides the boundary.

Enumeration is a batched beam search over partial words (one decoder call per depth, batched over
the beam). Pruning is exact where possible: a partial word's probability bounds every completion,
so a partial word below the current K_w-th best outcome is discarded without loss; the beam-width
cap may discard more, and ``exact_topk`` certifies (True) that nothing discarded by the cap could
have entered the final top-K_w.

Scores and the word-level Fisher (:func:`word_scores`, :func:`word_fisher`)
--------------------------------------------------------------------------
s_Y = grad_X log p(Y) = sum_k grad log p(u_k | ...) [+ grad log p(B | ...)], computed by teacher
forcing each candidate: in head space step k contributes w_{u_k} - E_p[w]; the boundary factor
contributes grad_z log sum_{v in B} p(v) = E_{p|B}[w] - E_p[w] (exact gradient of the log of the
summed probability; for "capped" outcomes, E_{p|not B}[w] - E_p[w]). All steps of one candidate
are pulled back with ONE vector-Jacobian product (cotangent with one row per step), batched over
candidates by replicating the leaf (no vmap). ``include_boundary=False`` drops the boundary term
(the literal spec formula s_word = sum_k grad log p(u_k | u_<k)); the weights p~ are the same
(boundary-inclusive) distribution in both variants.

Truncation convention (same as :mod:`codebook_geometry.fisher`): p~ = top-K_w probabilities
renormalised to sum to 1, ``dropped`` = 1 - covered mass, and
    F_word = sum_w p~_w (s_w - s_bar)(s_w - s_bar)^T,   s_bar = sum_w p~_w s_w,
returned as factor rows G[w] = sqrt(p~_w) (s_w - s_bar) of shape (K_w, L, d) (the shape of
``StepFisher.G[t]``, so :class:`~codebook_geometry.fisher.FisherAccumulator` consumes it). For a
single subword step the subword module centres in head space with the renormalised truncated mean;
since the scores there are J^T(w_u - E_p w) with ONE Jacobian J, that is identical to centring the
exact (full-softmax) scores by their p~-mean in leaf space — which is what is done here (a word
spans several steps with different Jacobians, so centring can only be done in leaf space; the two
conventions coincide, there is no residual difference). For the exact full distribution E[s] = 0
and centring is a no-op.

Data-processing relations (exact distributions; tested on a toy model)
---------------------------------------------------------------------
Let F_1 be the Fisher of the first subword step, F_Y the word Fisher (with boundary), and
F_acc = E[ sum_{steps k = 1 .. m+1} F^{(k)} ] the expected (model-sampled, not teacher-forced)
accumulated subword Fisher over the steps up to and including the step that decides the boundary
(m = min(word length, max_len)). Then
    F_1  <=  F_Y  =  E[ sum_k F~^{(k)} ]  <=  F_acc        (Loewner order, every position j),
where F~^{(k)} is the Fisher of the *coarsened* step-k outcome (all boundary units lumped into one
category; at the cap step, the Bernoulli boundary/not-boundary). u_1 is a function of Y (left
inequality); Y is a function of the stopped subword sequence and the chain rule gives the middle
equality (right inequality: coarsening a categorical cannot increase its Fisher). The
teacher-forced accumulation over the observed word's steps (S4.1 (b)) is a single trajectory,
not an expectation, and is in general not ordered with F_Y.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from .fisher import FisherAccumulator, StepFisher, step_fisher
from .models import CodebookModel

__all__ = ["BoundaryRule", "segment_words", "word_start_steps", "WordSet", "enumerate_words",
           "word_scores", "WordFisher", "word_fisher", "WordComparison", "compare_word_subword",
           "word_strings"]

SP_SPACE = "▁"


# --------------------------------------------------------------------------------------------
# boundary rule and segmentation


@dataclass
class BoundaryRule:
    """``starts`` (V,) bool: unit begins a new word; ``eos_id``: sequence end (also a boundary)."""

    starts: torch.Tensor
    eos_id: int | None
    name: str = ""

    def __post_init__(self):
        self.starts = torch.as_tensor(self.starts, dtype=torch.bool).cpu()
        if self.eos_id is not None:
            self.starts = self.starts.clone()
            self.starts[self.eos_id] = False          # EOS is a terminator, not a word start

    @property
    def V(self) -> int:
        return int(self.starts.numel())

    @property
    def boundary(self) -> torch.Tensor:
        """(V,) bool: B = starts | {EOS} (the event "the current word is complete")."""
        b = self.starts.clone()
        if self.eos_id is not None:
            b[self.eos_id] = True
        return b

    def is_start(self, u: int) -> bool:
        return bool(self.starts[int(u)])

    # constructors ---------------------------------------------------------------------------
    @classmethod
    def from_ids(cls, V: int, start_ids: Sequence[int], eos_id: int | None, name: str = "ids"):
        s = torch.zeros(V, dtype=torch.bool)
        s[torch.as_tensor(list(start_ids), dtype=torch.long)] = True
        return cls(s, eos_id, name)

    @classmethod
    def from_predicate(cls, tokenizer, pred: Callable[[str], bool], vocab_size: int | None = None,
                       eos_id: int | None = None, name: str = "predicate"):
        """``pred(piece_string) -> bool`` over ``tokenizer.convert_ids_to_tokens``; special tokens
        (except <unk>, which stands in for unknown characters inside a word and so continues it)
        and head rows beyond the tokenizer are starts."""
        n_tok = len(tokenizer)
        V = n_tok if vocab_size is None else int(vocab_size)
        pieces = tokenizer.convert_ids_to_tokens(list(range(min(n_tok, V))))
        special = set(getattr(tokenizer, "all_special_ids", []) or [])
        special.discard(getattr(tokenizer, "unk_token_id", None))   # <unk> replaces chars mid-word
        s = torch.ones(V, dtype=torch.bool)
        for i, p in enumerate(pieces):
            if i in special or p is None:
                continue
            s[i] = bool(pred(p))
        eos = tokenizer.eos_token_id if eos_id is None else eos_id
        return cls(s, eos, name)

    @classmethod
    def from_tokenizer(cls, tokenizer, vocab_size: int | None = None, kind: str = "auto"):
        """``kind="sentencepiece"`` (piece starts with "▁"), ``"byte"`` (piece is the space byte),
        or ``"auto"`` (byte if the tokenizer class name contains "ByT5", else sentencepiece)."""
        if kind == "auto":
            kind = "byte" if "byt5" in type(tokenizer).__name__.lower() else "sentencepiece"
        if kind == "sentencepiece":
            return cls.from_predicate(tokenizer, lambda p: p.startswith(SP_SPACE), vocab_size,
                                      name="sentencepiece")
        if kind == "byte":
            return cls.from_predicate(tokenizer, lambda p: p == " ", vocab_size, name="byte")
        raise ValueError(f"unknown kind {kind!r}")


def _as_list(ids) -> list[int]:
    if isinstance(ids, torch.Tensor):
        ids = ids.reshape(-1).tolist()
    return [int(i) for i in ids]


def segment_words(targets, rule: BoundaryRule) -> list[tuple[int, int]]:
    """Word spans [s, e) over decoding steps for generated ``targets`` (step t predicts targets[t];
    i.e. ``out[0, 1:]`` of :meth:`CodebookModel.greedy`). Stops at the first EOS (not a word)."""
    ys = _as_list(targets)
    spans: list[tuple[int, int]] = []
    s = None
    end = 0
    for t, y in enumerate(ys):
        if rule.eos_id is not None and y == rule.eos_id:
            break
        if s is None:
            s = t
        elif rule.is_start(y):
            spans.append((s, t))
            s = t
        end = t + 1
    if s is not None:
        spans.append((s, end))
    return spans


def word_start_steps(targets, rule: BoundaryRule) -> list[int]:
    """Steps at which a word starts (first step of every span of :func:`segment_words`)."""
    return [s for s, _ in segment_words(targets, rule)]


# --------------------------------------------------------------------------------------------
# enumeration


@dataclass
class WordSet:
    """Top-K_w outcomes of the word variable at one word-start step (see module docstring).

    ``base_ids`` (1, T0): teacher-forced prefix (start token first); the word's first unit is
    predicted at step T0 - 1. ``pieces[i]`` unit ids of outcome i (() for EOS), ``kind[i]`` in
    {"word", "capped", "eos"}, ``logp`` (K,) float64 log p(outcome) (boundary factor included),
    ``logp_units`` (K,) sum_k log p(u_k | ...) without the boundary factor, ``p_top`` (K,)
    renormalised. Mass bookkeeping: ``covered`` = sum p (top K), ``dropped`` = 1 - covered,
    ``capped_mass`` (in the top K), ``capped_mass_seen`` (all capped outcomes generated; lower
    bound on P(word longer than max_len)), ``eos_mass``, ``nonstart_first_mass`` (top K whose
    first unit is not a start unit). ``exact_topk``: certificate that the beam cap lost nothing.
    """

    base_ids: torch.Tensor
    pieces: list[tuple[int, ...]]
    kind: list[str]
    logp: torch.Tensor
    logp_units: torch.Tensor
    max_len: int
    exact_topk: bool
    capped_mass_seen: float
    nonstart_first: list[bool]
    extra: dict = field(default_factory=dict)

    @property
    def K(self) -> int:
        return len(self.pieces)

    @property
    def step(self) -> int:
        return self.base_ids.shape[1] - 1

    @property
    def p(self) -> torch.Tensor:
        return self.logp.exp()

    @property
    def covered(self) -> float:
        return float(self.p.sum())

    @property
    def dropped(self) -> float:
        return max(0.0, 1.0 - self.covered)

    @property
    def p_top(self) -> torch.Tensor:
        p = self.p
        return p / p.sum()

    def _mass(self, sel) -> float:
        return float(sum(float(pi) for pi, s in zip(self.p, sel) if s))

    @property
    def capped_mass(self) -> float:
        return self._mass([k == "capped" for k in self.kind])

    @property
    def eos_mass(self) -> float:
        return self._mass([k == "eos" for k in self.kind])

    @property
    def nonstart_first_mass(self) -> float:
        return self._mass(self.nonstart_first)

    def index(self, pieces: Sequence[int], kind: str = "word") -> int | None:
        """Position of an outcome in the set (None if not enumerated)."""
        key = (tuple(int(u) for u in pieces), kind)
        for i, k in enumerate(zip(self.pieces, self.kind)):
            if k == key:
                return i
        return None


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(x)) for x <= 0, stable."""
    x = x.clamp(max=0.0)
    return torch.where(x > -math.log(2), torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


@torch.no_grad()
def _next_logp(cm, H, mask, ids: torch.Tensor, chunk: int) -> torch.Tensor:
    """log p(. | ids) at the last position for a batch of sequences ids (N, T) -> (N, V) float64."""
    out = []
    for s in range(0, ids.shape[0], chunk):
        b = ids[s:s + chunk]
        B = b.shape[0]
        m = None if mask is None else mask.expand(B, -1)
        z = cm.decode(H.expand(B, -1, -1), m, b)[:, -1]
        out.append(torch.log_softmax(cm.logits(z).double(), -1))
    return torch.cat(out, 0)


@torch.no_grad()
def enumerate_words(cm: CodebookModel, leaf: torch.Tensor, base_ids: torch.Tensor, rule: BoundaryRule,
                    attention_mask: torch.Tensor | None = None, K_w: int = 64, max_len: int = 6,
                    beam: int | None = None, layer: int | None = None, chunk: int = 64) -> WordSet:
    """Top-``K_w`` word outcomes at the step that reads ``base_ids`` (1, T0) (see module docstring).

    ``leaf`` (1, L, d) encoder states at ``layer``. ``beam`` (default 2 K_w) caps the number of
    partial words kept per depth (on flan-t5-base, beam = K_w often fails the ``exact_topk``
    certificate and loses ~0.1-0.4% covered mass; 2 K_w was certified exact on every step tried); one batched decoder call (chunks of ``chunk``) per depth.
    """
    t0 = time.perf_counter()
    dev = cm.device
    leaf = leaf.to(dev, cm.dtype)
    mask = None if attention_mask is None else attention_mask.to(dev)
    base_ids = base_ids.to(dev)
    H = cm.encode_from(leaf, layer, mask)
    beam = 2 * K_w if beam is None else int(beam)
    V = cm.vocab_size
    if rule.V != V:
        raise ValueError(f"rule covers {rule.V} units, head has {V}")
    Bmask = rule.boundary.to(dev)
    nonB = ~Bmask
    eos = rule.eos_id
    starts = rule.starts

    done_lp: list[float] = []          # completed outcomes
    done_units: list[float] = []
    done_pieces: list[tuple[int, ...]] = []
    done_kind: list[str] = []
    capped_seen = 0.0
    pruned_max = -math.inf             # best partial word discarded by the beam cap
    n_calls = 0

    def kth_best() -> float:
        if len(done_lp) < K_w:
            return -math.inf
        return float(torch.tensor(done_lp).topk(K_w).values[-1])

    lp0 = _next_logp(cm, H, mask, base_ids, chunk)[0]                   # (V,)
    n_calls += 1
    if eos is not None:
        done_lp.append(float(lp0[eos])); done_units.append(float(lp0[eos]))
        done_pieces.append(()); done_kind.append("eos")
    first = torch.ones(V, dtype=torch.bool, device=dev)
    if eos is not None:
        first[eos] = False
    cand_lp = torch.where(first, lp0, torch.full_like(lp0, -math.inf))
    n_keep = min(beam, int(first.sum()))
    top = cand_lp.topk(min(n_keep + 1, V))
    if n_keep < int(first.sum()):
        pruned_max = max(pruned_max, float(top.values[n_keep]))
    live_lp = top.values[:n_keep]
    live = [(int(u),) for u in top.indices[:n_keep].tolist()]
    live_lp = live_lp[torch.isfinite(live_lp)]
    live = live[: live_lp.numel()]

    for depth in range(1, max_len + 1):
        if not live:
            break
        ids = torch.cat([base_ids.expand(len(live), -1),
                         torch.tensor(live, dtype=torch.long, device=dev)], 1)
        lp = _next_logp(cm, H, mask, ids, chunk)                        # (N, V)
        n_calls += -(-len(live) // chunk)
        lpB = torch.logsumexp(lp.masked_fill(~Bmask, -math.inf), -1)    # log p(B | prefix, word)
        for i, w in enumerate(live):
            done_lp.append(float(live_lp[i] + lpB[i])); done_units.append(float(live_lp[i]))
            done_pieces.append(w); done_kind.append("word")
        if depth == max_len:
            lp_cap = live_lp + _log1mexp(lpB)
            capped_seen += float(lp_cap.exp().sum())
            for i, w in enumerate(live):
                done_lp.append(float(lp_cap[i])); done_units.append(float(live_lp[i]))
                done_pieces.append(w); done_kind.append("capped")
            break
        ext = (live_lp[:, None] + lp).masked_fill(~nonB[None, :], -math.inf)   # (N, V)
        thr = kth_best()
        flat = ext.reshape(-1)
        n_ok = int((flat > thr).sum())             # exact pruning: completions <= prefix prob
        n_keep = min(beam, n_ok)
        if n_keep == 0:
            break
        top = flat.topk(min(n_keep + 1, flat.numel()))
        if n_ok > n_keep:
            pruned_max = max(pruned_max, float(top.values[n_keep]))
        idx = top.indices[:n_keep]
        rows, cols = (idx // V).tolist(), (idx % V).tolist()
        live = [live[r] + (c,) for r, c in zip(rows, cols)]
        live_lp = top.values[:n_keep]

    lp_all = torch.tensor(done_lp, dtype=torch.float64)
    K = min(K_w, len(done_lp))
    order = lp_all.topk(K).indices.tolist()
    final_thr = float(lp_all[order[-1]]) if len(done_lp) >= K_w else -math.inf
    exact = pruned_max <= final_thr
    pieces = [done_pieces[i] for i in order]
    ws = WordSet(base_ids=base_ids, pieces=pieces, kind=[done_kind[i] for i in order],
                 logp=lp_all[order], logp_units=torch.tensor([done_units[i] for i in order],
                                                             dtype=torch.float64),
                 max_len=max_len, exact_topk=bool(exact), capped_mass_seen=capped_seen,
                 nonstart_first=[len(p) > 0 and not bool(starts[p[0]]) for p in pieces],
                 extra={"n_outcomes_seen": len(done_lp), "decoder_calls": n_calls,
                        "pruned_max_logp": pruned_max, "seconds": time.perf_counter() - t0})
    return ws


def word_strings(ws: WordSet, tokenizer) -> list[str]:
    """Readable outcomes ("<eos>", "+" suffix for capped words)."""
    out = []
    for p, k in zip(ws.pieces, ws.kind):
        if k == "eos":
            out.append("<eos>")
            continue
        s = tokenizer.convert_tokens_to_string(tokenizer.convert_ids_to_tokens(list(p)))
        out.append(s + ("+" if k == "capped" else ""))
    return out


# --------------------------------------------------------------------------------------------
# scores and word-level Fisher


def word_scores(cm: CodebookModel, leaf: torch.Tensor, ws: WordSet, rule: BoundaryRule,
                attention_mask: torch.Tensor | None = None, layer: int | None = None,
                include_boundary: bool = True, chunk: int = 16) -> torch.Tensor:
    """Exact s_Y = grad_X log p(Y) for every outcome of ``ws`` -> (K, L, d) (see module docstring).

    One VJP per outcome (all of its steps at once), batched ``chunk`` outcomes at a time by
    replicating the leaf. ``ws.extra["logp_check"]`` / ``["logp_units_check"]`` receive log p
    recomputed from the same teacher-forced forward (consistency with the enumeration).
    """
    dev = cm.device
    leaf = leaf.to(dev, cm.dtype).detach()
    mask = None if attention_mask is None else attention_mask.to(dev)
    base = ws.base_ids.to(dev)
    T0 = base.shape[1]
    W = cm.W_head
    Bm = rule.boundary.to(dev, W.dtype)
    nBm = 1.0 - Bm
    pad = int(cm.config.pad_token_id)
    eos = rule.eos_id
    out = leaf.new_empty(ws.K, *leaf.shape[1:])
    lp_chk = torch.empty(ws.K, dtype=torch.float64)
    lpu_chk = torch.empty(ws.K, dtype=torch.float64)
    for s in range(0, ws.K, chunk):
        e = min(ws.K, s + chunk)
        C = e - s
        n = [len(ws.pieces[i]) for i in range(s, e)]
        Tmax = T0 + max(n)
        ids = torch.full((C, Tmax), pad, dtype=torch.long, device=dev)
        ids[:, :T0] = base
        for c, i in enumerate(range(s, e)):
            if n[c]:
                ids[c, T0:T0 + n[c]] = torch.tensor(ws.pieces[i], device=dev)
        with torch.enable_grad():
            X = leaf.expand(C, *leaf.shape[1:]).clone().requires_grad_(True)
            m = None if mask is None else mask.expand(C, -1)
            z = cm.decode_from(X, layer, m, ids)                       # (C, Tmax, d)
            with torch.no_grad():
                zt = z[:, T0 - 1:].detach()                              # (C, P, d), P = max n + 1
                p = torch.softmax(cm.logits(zt).to(W.dtype), -1)         # (C, P, V)
                logp = torch.log_softmax(cm.logits(zt).double(), -1)
                Ew = p @ W                                               # (C, P, d)
                cot = torch.zeros_like(z)
                for c, i in enumerate(range(s, e)):
                    kind, pc = ws.kind[i], ws.pieces[i]
                    units = [eos] if kind == "eos" else list(pc)
                    lpu = 0.0
                    for k, u in enumerate(units):
                        cot[c, T0 - 1 + k] += W[u] - Ew[c, k]
                        lpu += float(logp[c, k, u])
                    lp = lpu
                    if kind != "eos":
                        q = p[c, len(units)] * (Bm if kind == "word" else nBm)
                        qB = q.sum()
                        if include_boundary:
                            cot[c, T0 - 1 + len(units)] += (q @ W) / qB - Ew[c, len(units)]
                        lB = torch.logsumexp(logp[c, len(units)].masked_fill(
                            ~rule.boundary.to(dev), -math.inf), -1)
                        lp += float(lB) if kind == "word" else float(_log1mexp(lB))
                    lp_chk[i], lpu_chk[i] = lp, lpu
            (g,) = torch.autograd.grad(z, X, cot)
        out[s:e] = g
    ws.extra["logp_check"] = lp_chk
    ws.extra["logp_units_check"] = lpu_chk
    return out


@dataclass
class WordFisher:
    """Word-level Fisher at one word-start step.

    ``G`` (K_w, L, d): rows sqrt(p~_w)(s_w - s_bar), F_j = G[:, j]^T G[:, j] (same layout as
    ``StepFisher.G[t]``; feed to ``FisherAccumulator.add``). ``S`` (K_w, L, d) raw scores,
    ``p_top`` (K_w,) renormalised weights, ``words`` the :class:`WordSet`, ``include_boundary``.
    """

    G: torch.Tensor
    S: torch.Tensor
    p_top: torch.Tensor
    words: WordSet
    include_boundary: bool
    extra: dict = field(default_factory=dict)

    @property
    def dropped(self) -> float:
        return self.words.dropped

    def trace(self) -> torch.Tensor:
        """(L,) tr F_j."""
        return self.G.square().sum((0, 2))

    def dense(self, j: int) -> torch.Tensor:
        M = self.G[:, j]
        return M.T @ M

    def accumulate(self, mode: str = "auto") -> FisherAccumulator:
        acc = FisherAccumulator(self.G.shape[1], self.G.shape[2], mode=mode)
        acc.add(self.G)
        return acc


def fisher_factor_from_scores(S: torch.Tensor, p_top: torch.Tensor) -> torch.Tensor:
    """Rows sqrt(p~)(s - sum p~ s) of the centred truncated score covariance: (K, L, d)."""
    w = p_top.to(S.device, S.dtype)
    sbar = torch.einsum("k,kld->ld", w, S)
    return w.clamp_min(0).sqrt()[:, None, None] * (S - sbar)


def word_fisher(cm: CodebookModel, leaf: torch.Tensor, base_ids: torch.Tensor, rule: BoundaryRule,
                attention_mask: torch.Tensor | None = None, K_w: int = 64, max_len: int = 6,
                beam: int | None = None, layer: int | None = None, include_boundary: bool = True,
                chunk: int = 16, words: WordSet | None = None) -> WordFisher:
    """Enumerate (unless ``words`` is given), score and build the word-level Fisher at the step
    reading ``base_ids`` (1, T0). ``extra``: seconds for enumeration / scores."""
    t0 = time.perf_counter()
    ws = words if words is not None else enumerate_words(
        cm, leaf, base_ids, rule, attention_mask, K_w=K_w, max_len=max_len, beam=beam, layer=layer)
    t1 = time.perf_counter()
    S = word_scores(cm, leaf, ws, rule, attention_mask, layer, include_boundary, chunk)
    p_top = ws.p_top
    G = fisher_factor_from_scores(S, p_top)
    t2 = time.perf_counter()
    return WordFisher(G=G, S=S, p_top=p_top, words=ws, include_boundary=include_boundary,
                      extra={"seconds_enumerate": t1 - t0, "seconds_scores": t2 - t1})


# --------------------------------------------------------------------------------------------
# S4.1 comparison helper


@dataclass
class WordComparison:
    """One observed word occurrence spanning steps [s, e) of a teacher-forced output.

    ``first`` (K, L, d): subword factor at step s. ``accumulated``: FisherAccumulator over steps
    s..e-1 (the units that spell the observed word, teacher-forced). ``boundary_step`` (K, L, d) or
    None: factor at step e (the step that emits the next word's first unit / EOS; not part of the
    word's spelling, reported separately). ``word``: :class:`WordFisher` at step s. ``traces``:
    (L,) per-position traces for "first", "accumulated", "accumulated_with_boundary_step", "word".
    ``observed_index``: position of the observed word in the word set (None if not enumerated);
    ``observed_complete``: whether the observed word ends inside the decoded output.
    """

    span: tuple[int, int]
    first: torch.Tensor
    accumulated: FisherAccumulator
    boundary_step: torch.Tensor | None
    word: WordFisher
    traces: dict
    observed_index: int | None
    observed_complete: bool
    step_fisher: StepFisher
    extra: dict = field(default_factory=dict)


def compare_word_subword(cm: CodebookModel, leaf: torch.Tensor, out_ids: torch.Tensor,
                         span: tuple[int, int], rule: BoundaryRule,
                         attention_mask: torch.Tensor | None = None, K: int = 128, K_w: int = 64,
                         max_len: int = 6, layer: int | None = None, include_boundary: bool = True,
                         strategy: str = "auto", chunk: int = 16) -> WordComparison:
    """S4.1: subword Fisher at the word's first step, subword Fisher accumulated over the steps
    spelling the observed word, and the word-level Fisher, for the word at steps [s, e).

    ``out_ids`` (1, 1 + T): an output sequence starting with the decoder start token (e.g.
    :meth:`CodebookModel.greedy`, truncated after EOS); step t reads ``out_ids[:, :t+1]`` and
    emits ``out_ids[0, t+1]``. ``span`` from :func:`segment_words` on ``out_ids[0, 1:]``.
    All subword quantities are teacher-forced on ``out_ids``; top-``K`` truncation as in
    :func:`codebook_geometry.fisher.step_fisher`.
    """
    s, e = int(span[0]), int(span[1])
    T = out_ids.shape[1] - 1                         # number of emitted units
    if not 0 <= s < e <= T:
        raise ValueError(f"span {span} outside 0..{T}")
    has_b = e < T                                   # the boundary-deciding unit was emitted
    steps = list(range(s, e + (1 if has_b else 0)))
    sf = step_fisher(cm, leaf, out_ids[:, : steps[-1] + 1], attention_mask, K=K,
                     layer=layer, steps=steps, strategy=strategy)
    n = e - s
    acc = FisherAccumulator(sf.L, sf.G.shape[-1])
    for k in range(n):
        acc.add(sf.G[k])
    wf = word_fisher(cm, leaf, out_ids[:, : s + 1], rule, attention_mask, K_w=K_w,
                     max_len=max_len, layer=layer, include_boundary=include_boundary, chunk=chunk)
    obs = _as_list(out_ids[0, s + 1: e + 1])
    idx = None
    if has_b:
        idx = wf.words.index(obs[:max_len], "word" if n <= max_len else "capped")
    tr_acc = acc.trace().to(sf.G.device)
    traces = {"first": sf.G[0].square().sum((0, 2)), "accumulated": tr_acc, "word": wf.trace()}
    if has_b:
        traces["accumulated_with_boundary_step"] = tr_acc + sf.G[n].square().sum((0, 2))
    return WordComparison(span=(s, e), first=sf.G[0], accumulated=acc,
                          boundary_step=sf.G[n] if has_b else None, word=wf, traces=traces,
                          observed_index=idx, observed_complete=has_b, step_fisher=sf)

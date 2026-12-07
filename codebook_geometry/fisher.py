"""Fisher information that decoder steps carry about encoder states (spec sections 2.2, 2.3).

Notation (one source sentence, batch of 1)
------------------------------------------
* ``X`` (1, L, d): the differentiation leaf — encoder states at ``layer`` (``None`` = the final,
  normed encoder output H that cross-attention reads; an int = an intermediate encoder layer, see
  :mod:`codebook_geometry.models`).
* ``z_t`` (d,): final decoder state at step t under teacher forcing on ``decoder_input_ids``
  (1, T) (step t reads ids[:t+1]). ``logits_t = W z_t`` with ``W = cm.W_head`` (V, d).
* Per step, the head-space Fisher is ``Cov_{p_t}(w) = A_t^T A_t`` and the pulled-back factor is
  ``G_t = A_t . dz_t/dX`` (K, L, d), so that F_j^{(t)} = G_t[:, j]^T G_t[:, j] (d, d) for every
  source position j at once (one VJP per row of A_t).

Top-K truncation convention (identical to ``readout_geometry.fisher.topk_probs`` / ``a_tilde``)
---------------------------------------------------------------------------------------------
``p_top`` are the K largest probabilities **renormalised to sum to 1**; ``dropped`` = epsilon is
the full-distribution mass outside the top K (0 when K = V). Rows are
``A_t[k] = sqrt(p_top[k]) (w_k - w_bar)`` with ``w_bar = sum_k p_top[k] w_k`` — the
**renormalised** truncated mean — so ``A_t^T A_t`` is exactly the covariance of the K head rows
under the renormalised truncated distribution. With K = V this is the exact Fisher.

Factors stay on the model device; anything spectral (eigh) runs on CPU in float64 (spec §10).

VJP strategies (``strategy=``)
------------------------------
All strategies except "loop" group rows by step by default (``per_step=True``): rows of step t
are pulled back through a decoder run on the prefix ids[:t+1] only (causal truncation, ~2x less
work than differentiating the full-length graph with zero cotangents on later steps).
``"replicate"``: the leaf is replicated ``chunk`` times along the batch dimension and one
    ordinary backward of ``sum_c <z_t^{(c)}, a_c>`` gives ``chunk`` independent VJPs (forward is
    recomputed per chunk). No vmap: works on any device.
``"batched"``: one forward per step, then ``torch.autograd.grad(..., is_grads_batched=True,
    retain_graph=True)`` over chunks of cotangents (vmap over the backward).
``"vmap"``: ``torch.func.vjp`` once, ``torch.func.vmap`` over chunks of cotangents.
``"loop"``: one shared forward, one ``autograd.grad`` per row (reference; slow).
``"auto"`` (default): "batched" on CPU, "replicate" on MPS (and anything else); if the preferred
    strategy raises, falls back to "replicate".

Measured on an M4 (16 GB), flan-t5-base, L = 25 source tokens, T = 19 steps, K = 128, fp32,
eager attention, seconds per sentence (pull-back only):
    MPS: replicate 9.4 (chunk 64 or 128), batched 28.2, loop ~39; shared-graph batched and
         vmap ran out of MPS memory (>20 GB) or crashed the Metal allocator.
    CPU: batched 10.5 (per step; 15.1 with one shared graph), replicate 15.6, loop ~55.
``head_rank_tol=0.01`` (SVD-compress A_t) gives 6.8 s on MPS at ~0.6% trace error.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from readout_geometry.fisher import (  # noqa: F401  (re-exported)
    Spectrum,
    TopK,
    a_tilde,
    entropy_from_logprobs,
    entropy_rank,
    fisher_dense,
    participation_ratio,
    spectrum,
    topk_probs,
    trace,
    trace_from_factor,
    valid_mask,
    visible_rank,
)

from .models import CodebookModel

STRATEGIES = ("replicate", "batched", "vmap", "loop")
#: ``strategy="auto"`` per device type (measured, see module docstring); anything else -> replicate
AUTO_STRATEGY = {"cpu": "batched", "mps": "replicate"}

# --------------------------------------------------------------------------------------------
# generic batched VJP


def _resolve(strategy: str, device: torch.device | str | None = None) -> str:
    dtype_ = torch.device(device).type if device is not None else "cpu"
    s = AUTO_STRATEGY.get(dtype_, "replicate") if strategy == "auto" else strategy
    if s not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES + ('auto',)}")
    return s


def _dense_cot(rows_t: torch.Tensor, rows_v: torch.Tensor, T: int) -> torch.Tensor:
    """(N,) step indices + (N, D) vectors -> (N, T, D) cotangent with one nonzero row each."""
    N, D = rows_v.shape
    cot = rows_v.new_zeros(N, T, D)
    cot[torch.arange(N, device=rows_v.device), rows_t] = rows_v
    return cot


def vjp_rows(fn: Callable[[torch.Tensor], torch.Tensor], leaf: torch.Tensor, rows_t: torch.Tensor,
             rows_v: torch.Tensor, strategy: str = "auto", chunk: int = 128) -> torch.Tensor:
    """Many VJPs through one function: returns (N, L, d) with row i = ``rows_v[i] . d out[rows_t[i]] / d leaf``.

    ``fn`` maps a batch of leaves (B, L, d) -> (B, T, D) with batch elements independent (so
    ``"replicate"`` is valid); ``leaf`` (1, L, d); ``rows_t`` (N,) int64 step indices into T;
    ``rows_v`` (N, D). Works under an outer ``torch.no_grad``.
    """
    strategy = _resolve(strategy, leaf.device)
    N = rows_v.shape[0]
    leaf = leaf.detach()
    rows_t = rows_t.to(leaf.device)
    rows_v = rows_v.to(leaf.device, leaf.dtype)
    out = leaf.new_empty(N, *leaf.shape[1:])
    if N == 0:
        return out
    with torch.enable_grad():
        if strategy == "replicate":
            for s in range(0, N, chunk):
                e = min(N, s + chunk)
                X = leaf.expand(e - s, *leaf.shape[1:]).clone().requires_grad_(True)
                y = fn(X)                                             # (C, T, D)
                sel = y[torch.arange(e - s, device=y.device), rows_t[s:e]]   # (C, D)
                (g,) = torch.autograd.grad(sel, X, rows_v[s:e])
                out[s:e] = g
            return out
        X = leaf.clone().requires_grad_(True)
        if strategy == "vmap":
            y, vjp_fn = torch.func.vjp(fn, X)
            T = y.shape[1]
            vm = torch.func.vmap(vjp_fn)
            for s in range(0, N, chunk):
                e = min(N, s + chunk)
                cot = _dense_cot(rows_t[s:e], rows_v[s:e], T).unsqueeze(1)   # (C, 1, T, D)
                (g,) = vm(cot)
                out[s:e] = g[:, 0]
            return out
        y = fn(X)                                                     # (1, T, D)
        T = y.shape[1]
        if strategy == "loop":
            for i in range(N):
                (g,) = torch.autograd.grad(y[0, rows_t[i]], X, rows_v[i], retain_graph=True)
                out[i] = g[0]
            return out
        for s in range(0, N, chunk):                                  # "batched"
            e = min(N, s + chunk)
            cot = _dense_cot(rows_t[s:e], rows_v[s:e], T).unsqueeze(1)
            (g,) = torch.autograd.grad(y, X, cot, is_grads_batched=True, retain_graph=True)
            out[s:e] = g[:, 0]
    return out


def _decoder_fn(cm: CodebookModel, attention_mask, decoder_input_ids, layer):
    """fn(X (B, L, d)) -> z (B, T, d) for the given (single-sentence) inputs, batch-expanded."""
    def fn(X):
        B = X.shape[0]
        m = None if attention_mask is None else attention_mask.expand(B, -1)
        return cm.decode_from(X, layer, m, decoder_input_ids.expand(B, -1))
    return fn


def pullback(cm: CodebookModel, leaf: torch.Tensor, attention_mask: torch.Tensor | None,
             decoder_input_ids: torch.Tensor, rows_t: torch.Tensor, rows_v: torch.Tensor,
             layer: int | None = None, strategy: str = "auto", chunk: int = 128,
             per_step: bool | None = None) -> torch.Tensor:
    """Pull head-space vectors back to the leaf: row i -> ``rows_v[i] . dz_{rows_t[i]} / dX`` (N, L, d).

    ``leaf`` (1, L, d) encoder states at ``layer``; ``decoder_input_ids`` (1, T).
    ``per_step`` (default: True except for "loop") groups the rows by step and runs the decoder
    only on the prefix that step depends on (causal truncation). With ``strategy="auto"`` a
    failure of the device's preferred strategy (e.g. a vmap gap) falls back to "replicate".
    """
    if strategy == "auto":
        s = _resolve("auto", leaf.device)
        try:
            return pullback(cm, leaf, attention_mask, decoder_input_ids, rows_t, rows_v, layer, s,
                            chunk, per_step)
        except (RuntimeError, NotImplementedError):
            if s == "replicate":
                raise
            return pullback(cm, leaf, attention_mask, decoder_input_ids, rows_t, rows_v, layer,
                            "replicate", chunk, per_step)
    strategy = _resolve(strategy, leaf.device)
    dev = leaf.device
    decoder_input_ids = decoder_input_ids.to(dev)
    mask = None if attention_mask is None else attention_mask.to(dev)
    rows_t = torch.as_tensor(rows_t, device=dev, dtype=torch.long)
    if per_step is None:
        per_step = strategy != "loop"
    if not per_step:
        fn = _decoder_fn(cm, mask, decoder_input_ids, layer)
        return vjp_rows(fn, leaf, rows_t, rows_v, strategy, chunk)
    out = leaf.new_empty(rows_v.shape[0], *leaf.shape[1:])
    for t in torch.unique(rows_t).tolist():
        sel = (rows_t == t).nonzero().squeeze(-1)
        fn = _decoder_fn(cm, mask, decoder_input_ids[:, : t + 1], layer)
        out[sel] = vjp_rows(fn, leaf, torch.full_like(sel, t), rows_v[sel], strategy, chunk)
    return out


# --------------------------------------------------------------------------------------------
# per-step factors


@dataclass
class StepFisher:
    """Pulled-back Fisher factors for one sentence.

    ``G`` (T, K, L, d): F_j^{(t)} = G[t, :, j]^T G[t, :, j]. ``A`` (T, K, d) head-space factor.
    ``p_top`` (T, K) renormalised top-K probs, ``idx`` (T, K) unit ids, ``dropped`` (T,) mass
    outside the top K, ``entropy`` (T,) full-distribution entropy (nats), ``targets`` (T,)
    teacher-forced next ids (or None), ``decoder_input_ids`` (1, T), ``layer`` leaf layer.
    """

    G: torch.Tensor
    A: torch.Tensor
    p_top: torch.Tensor
    idx: torch.Tensor
    dropped: torch.Tensor
    entropy: torch.Tensor
    decoder_input_ids: torch.Tensor
    targets: torch.Tensor | None = None
    layer: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return self.G.shape[0]

    @property
    def L(self) -> int:
        return self.G.shape[2]

    def factor(self, t: int, j: int) -> torch.Tensor:
        """(K, d) factor of F_j^{(t)}."""
        return self.G[t, :, j]

    def dense(self, t: int, j: int) -> torch.Tensor:
        """F_j^{(t)} (d, d) (materialised; tests/inspection only)."""
        M = self.G[t, :, j]
        return M.T @ M

    def trace(self) -> torch.Tensor:
        """(T, L) tr F_j^{(t)}."""
        return self.G.square().sum((1, 3))

    def accumulate(self, mode: str = "auto") -> "FisherAccumulator":
        """Teacher-forced accumulation over all steps (see :class:`FisherAccumulator`)."""
        acc = FisherAccumulator(self.L, self.G.shape[-1], mode=mode)
        for t in range(self.T):
            acc.add(self.G[t])
        return acc


def topk_probs_native(logits: torch.Tensor, K: int) -> TopK:
    """:func:`readout_geometry.fisher.topk_probs` (same convention: renormalised top-K, dropped
    mass via logsumexp of the excluded log-probs, full entropy) but in the dtype of ``logits``
    (the readout version casts to float32, which would spoil float64 tests)."""
    logp = torch.log_softmax(logits, dim=-1)
    V = logp.shape[-1]
    K = min(K, V)
    top_lp, idx = logp.topk(K, dim=-1, sorted=True)
    p_top = torch.softmax(top_lp, dim=-1)
    if K < V:
        dropped = torch.logsumexp(logp.scatter(-1, idx, float("-inf")), dim=-1).exp()
    else:
        dropped = torch.zeros(logp.shape[:-1], dtype=logp.dtype, device=logp.device)
    return TopK(p_top, idx, dropped, entropy_from_logprobs(logp))


@torch.no_grad()
def head_topk(cm: CodebookModel, z: torch.Tensor, K: int = 128):
    """Top-K truncation of p_t = softmax(logits(z_t)) for z (T, d) -> readout_geometry TopK
    ``(p_top (T, K), idx (T, K), dropped (T,), entropy (T,))`` plus the factor A (T, K, d)."""
    tk = topk_probs_native(cm.logits(z), K)
    W_top = cm.W_head[tk.idx]                       # (T, K, d)
    A = a_tilde(tk.p_top.to(W_top.dtype), W_top)
    return tk, A


def leaf_states(cm: CodebookModel, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                layer: int | None = None) -> torch.Tensor:
    """Encoder states (B, L, d) at ``layer`` (None = final normed H), detached."""
    with torch.no_grad():
        if layer is None:
            return cm.encode(input_ids, attention_mask).detach()
        return cm.encoder_states(input_ids, attention_mask)[layer].detach()


def step_fisher(cm: CodebookModel, leaf: torch.Tensor, decoder_input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None, K: int = 128, layer: int | None = None,
                steps: Sequence[int] | None = None, strategy: str = "auto", chunk: int = 128,
                targets: torch.Tensor | None = None, per_step: bool | None = None,
                head_rank_tol: float | None = None) -> StepFisher:
    """Top-K head Fisher at every decoding step, pulled back to all source positions.

    ``leaf`` (1, L, d) encoder states at ``layer``; ``decoder_input_ids`` (1, T) teacher-forced
    prefix (start token first). ``steps`` restricts to a subset of steps (G then has
    ``len(steps)`` rows in that order). See the module docstring for the truncation convention
    and strategies. Returns :class:`StepFisher` (tensors on the model device).

    ``head_rank_tol`` (optional speed-up, default None = exact): replace each A_t by its SVD
    rows ``s_i v_i^T`` and keep the fewest rows carrying >= 1 - head_rank_tol of tr(A_t^T A_t)
    (head-space Fisher energy); only those rows are pulled back, the rest of G is zero. F is then
    exact up to the dropped head-space directions (exact if head_rank_tol = 0). Rows of G no longer
    correspond to units. ``extra["head_rank"]`` (T,) and ``extra["head_energy_dropped"]`` (T,)
    record the kept rank and dropped relative energy.
    """
    if leaf.dim() != 3 or leaf.shape[0] != 1:
        raise ValueError("step_fisher expects a single sentence: leaf of shape (1, L, d)")
    dev = cm.device
    leaf = leaf.to(dev, cm.dtype)
    decoder_input_ids = decoder_input_ids.to(dev)
    mask = None if attention_mask is None else attention_mask.to(dev)
    with torch.no_grad():
        z = cm.decode_from(leaf, layer, mask, decoder_input_ids)[0]     # (T, d)
    T = z.shape[0]
    steps = list(range(T)) if steps is None else [int(s) for s in steps]
    tk, A = head_topk(cm, z[steps], K)
    Kk = A.shape[1]
    extra = {"steps": steps}
    A_pull = A
    keep = torch.ones(len(steps), Kk, dtype=torch.bool)
    if head_rank_tol is not None:
        A_pull, keep, rank, drop = compress_head_factor(A, head_rank_tol)
        extra.update(head_rank=rank, head_energy_dropped=drop)
    keep_flat = keep.reshape(-1).to(dev)
    rows_t = torch.tensor(steps, device=dev).repeat_interleave(Kk)
    rows_v = A_pull.reshape(-1, A.shape[-1])
    G = leaf.new_zeros(len(steps) * Kk, *leaf.shape[1:])
    G[keep_flat] = pullback(cm, leaf, mask, decoder_input_ids, rows_t[keep_flat], rows_v[keep_flat],
                            layer=layer, strategy=strategy, chunk=chunk, per_step=per_step)
    G = G.reshape(len(steps), Kk, *leaf.shape[1:])
    return StepFisher(G=G, A=A, p_top=tk.p_top, idx=tk.idx, dropped=tk.dropped, entropy=tk.entropy,
                      decoder_input_ids=decoder_input_ids, targets=targets, layer=layer, extra=extra)


def compress_head_factor(A: torch.Tensor, tol: float):
    """SVD-compress head factors A (T, K, d) -> (A_c (T, K, d) with rows s_i v_i^T in the first
    r_t slots and zeros after, keep mask (T, K) bool CPU, rank r_t (T,), dropped relative energy (T,)).
    A_c^T A_c equals A^T A restricted to the kept singular directions. SVD on CPU float64."""
    A64 = A.detach().cpu().double()
    _, S, Vh = torch.linalg.svd(A64, full_matrices=False)          # S (T, R), Vh (T, R, d)
    e = S.square()
    tot = e.sum(-1, keepdim=True)
    frac = torch.where(tot > 0, e.cumsum(-1) / torch.where(tot > 0, tot, torch.ones_like(tot)),
                       torch.ones_like(e))
    rank = ((frac < 1 - tol - 1e-12).sum(-1) + 1).clamp(max=S.shape[-1])
    rank = torch.where(tot[:, 0] > 0, rank, torch.zeros_like(rank))
    T, K, d = A.shape
    keep = torch.arange(K)[None, :] < rank[:, None]
    A_c = torch.zeros(T, K, d, dtype=torch.float64)
    R = S.shape[-1]
    A_c[:, :R] = S.unsqueeze(-1) * Vh
    A_c = A_c * keep.unsqueeze(-1)
    kept = (e * (torch.arange(R)[None, :] < rank[:, None])).sum(-1)
    drop = torch.where(tot[:, 0] > 0, 1 - kept / torch.where(tot[:, 0] > 0, tot[:, 0], 1.0), 0.0)
    return A_c.to(A.dtype).to(A.device), keep, rank, drop


def sentence_fisher(cm: CodebookModel, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                    decoder_input_ids: torch.Tensor | None = None, max_new_tokens: int = 32,
                    K: int = 128, layer: int | None = None, strategy: str = "auto",
                    chunk: int = 128, head_rank_tol: float | None = None) -> StepFisher:
    """One-call: greedy-decode (unless ``decoder_input_ids`` is given), then teacher-forced
    :func:`step_fisher` on the greedy output (all steps up to and including the EOS step)."""
    input_ids = input_ids.to(cm.device)
    targets = None
    if decoder_input_ids is None:
        out = cm.greedy(input_ids, attention_mask, max_new_tokens=max_new_tokens)
        decoder_input_ids, targets = cm.teacher_forcing(out)
    leaf = leaf_states(cm, input_ids, attention_mask, layer)
    sf = step_fisher(cm, leaf, decoder_input_ids, attention_mask, K=K, layer=layer,
                     strategy=strategy, chunk=chunk, targets=targets, head_rank_tol=head_rank_tol)
    return sf


# --------------------------------------------------------------------------------------------
# exact score-function path


def score_vectors(cm: CodebookModel, leaf: torch.Tensor, decoder_input_ids: torch.Tensor,
                  pairs, attention_mask: torch.Tensor | None = None, layer: int | None = None,
                  method: str = "head", strategy: str = "auto", chunk: int = 128) -> torch.Tensor:
    """Exact scores s = grad_X log p(u | prefix up to step t) for (step, unit) ``pairs`` (N, 2).

    ``decoder_input_ids`` (1, T) is any teacher-forced continuation (start token first); pair
    (t, u) scores unit u as the prediction at step t (which reads ids[:t+1]). Returns (N, L, d).
    Reusable for word-level Fisher: a word's score is the sum of its subword scores
    (t_k, u_k) along a teacher-forced candidate.

    ``method="head"``: uses d log p(u)/dz_t = w_u - E_p[w] (full softmax, exact) and pulls that
    back with :func:`pullback`. ``method="autograd"``: differentiates log_softmax(logits) itself
    with a one-hot cotangent over V (independent check; memory N*T*V).
    """
    dev = cm.device
    leaf = leaf.to(dev, cm.dtype)
    decoder_input_ids = decoder_input_ids.to(dev)
    mask = None if attention_mask is None else attention_mask.to(dev)
    pairs = torch.as_tensor(pairs, dtype=torch.long, device=dev).reshape(-1, 2)
    t, u = pairs[:, 0], pairs[:, 1]
    if method == "head":
        with torch.no_grad():
            z = cm.decode_from(leaf, layer, mask, decoder_input_ids)[0]     # (T, d)
            p = torch.softmax(cm.logits(z), -1)                              # (T, V)
            W = cm.W_head
            rows_v = W[u] - p[t] @ W
        return pullback(cm, leaf, mask, decoder_input_ids, t, rows_v, layer=layer,
                        strategy=strategy, chunk=chunk)
    if method != "autograd":
        raise ValueError(f"method must be 'head' or 'autograd', got {method!r}")
    V = cm.vocab_size
    fn_z = _decoder_fn(cm, mask, decoder_input_ids, layer)

    def fn(X):
        return torch.log_softmax(cm.logits(fn_z(X)), -1)

    onehot = torch.nn.functional.one_hot(u, V).to(cm.dtype)
    return vjp_rows(fn, leaf, t, onehot, strategy=strategy, chunk=chunk)


def score_fisher(scores: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """E[s s^T] per position: ``scores`` (N, L, d), ``weights`` (N,) (e.g. p_t(u)) -> (L, d, d)."""
    return torch.einsum("n,nld,nle->lde", weights.to(scores.dtype), scores, scores)


def step_fisher_dense_reference(cm: CodebookModel, leaf: torch.Tensor, decoder_input_ids: torch.Tensor,
                                t: int, attention_mask: torch.Tensor | None = None,
                                layer: int | None = None) -> torch.Tensor:
    """Reference F_j^{(t)} = J^T Cov_p(w) J for all j, J = dz_t/dh_j from a dense autograd Jacobian,
    full softmax (no truncation). (L, d, d). Tiny models only."""
    dev = cm.device
    leaf = leaf.to(dev, cm.dtype)
    ids = decoder_input_ids.to(dev)
    mask = None if attention_mask is None else attention_mask.to(dev)

    def f(X):
        return cm.decode_from(X, layer, mask, ids)[0, t]

    with torch.enable_grad():
        J = torch.autograd.functional.jacobian(f, leaf)[:, 0]     # (d_out, L, d_in)
    with torch.no_grad():
        p = torch.softmax(cm.logits(f(leaf)), -1)
    C = fisher_dense(p, cm.W_head)                                # (d, d)
    return torch.einsum("alb,ac,cle->lbe", J, C, J)


# --------------------------------------------------------------------------------------------
# accumulation over steps


def spectrum_dense(F: torch.Tensor, r_max: int | None = None, eigvals_only: bool = False) -> Spectrum:
    """Eigendecomposition of symmetric PSD matrices F (N, d, d) on CPU in float64.
    Same output convention as :func:`readout_geometry.fisher.spectrum`: ``lam`` (N, d) descending,
    clamped >= 0, CPU float32; ``V`` (N, r, d) top eigenvectors as rows (vectors with
    lam <= 1e-12 * lam_max are zero rows), or None."""
    F64 = F.detach().cpu().double()
    F64 = 0.5 * (F64 + F64.transpose(-1, -2))
    d = F64.shape[-1]
    r = d if r_max is None else min(r_max, d)
    if eigvals_only:
        return Spectrum(torch.linalg.eigvalsh(F64).flip(-1).clamp_min(0).float(), None)
    evals, Q = torch.linalg.eigh(F64)
    evals, Q = evals.flip(-1).clamp_min(0), Q.flip(-1)
    ok = evals[:, :r] > 1e-12 * evals[:, :1]
    V = Q[:, :, :r].transpose(1, 2) * ok.unsqueeze(-1)
    return Spectrum(evals.float(), V.float().contiguous())


class FisherAccumulator:
    """Teacher-forced accumulation F_j^{(<=t)} = sum_{s<=t} w_s F_j^{(s)} for all positions j.

    Storage (``mode``):
      ``"factor"``: keep the stacked factor rows (R, L, d), R = sum of K over steps; spectra via
          the R x R Gram matrix (cheap while R < d).
      ``"dense"``: keep F (L, d, d) (float64 on CPU, float32 on MPS).
      ``"auto"`` (default): factor rows while R <= d, then switch to dense once R exceeds d
          (for flan-t5-base: K=128 rows/step, d=768, so after 6 steps).
    Per-step traces (T, L) are always kept, for the information curve.
    """

    def __init__(self, L: int, d: int, mode: str = "auto"):
        if mode not in ("auto", "factor", "dense"):
            raise ValueError(f"unknown mode {mode!r}")
        self.L, self.d, self.mode = L, d, mode
        self._rows: list[torch.Tensor] = []
        self._R = 0
        self._F: torch.Tensor | None = None
        self._traces: list[torch.Tensor] = []

    @property
    def n_steps(self) -> int:
        return len(self._traces)

    @property
    def is_dense(self) -> bool:
        return self._F is not None

    def _to_dense(self, M: torch.Tensor) -> None:
        acc_dtype = torch.float64 if M.device.type == "cpu" else torch.float32
        Mx = M.to(acc_dtype)
        F = torch.einsum("rld,rle->lde", Mx, Mx)
        self._F = F if self._F is None else self._F + F

    def add(self, G_t: torch.Tensor, weight: float = 1.0) -> None:
        """Add one step: ``G_t`` (K, L, d) with F_j^{(t)} = G_t[:, j]^T G_t[:, j], scaled by ``weight`` >= 0."""
        if G_t.dim() != 3 or G_t.shape[1:] != (self.L, self.d):
            raise ValueError(f"expected (K, {self.L}, {self.d}), got {tuple(G_t.shape)}")
        G_t = G_t.detach()
        if weight != 1.0:
            if weight < 0:
                raise ValueError("weight must be >= 0")
            G_t = G_t * (weight ** 0.5)
        self._traces.append(G_t.square().sum((0, 2)).cpu().double())
        if self.mode == "dense" or self._F is not None:
            self._to_dense(G_t)
            return
        self._rows.append(G_t)
        self._R += G_t.shape[0]
        if self.mode == "auto" and self._R > self.d:
            self._to_dense(torch.cat(self._rows, 0))
            self._rows, self._R = [], 0

    def add_steps(self, G: torch.Tensor, weights: Sequence[float] | None = None) -> None:
        """Add (T, K, L, d) step factors in order."""
        for t in range(G.shape[0]):
            self.add(G[t], 1.0 if weights is None else float(weights[t]))

    # traces / information curve
    def trace_per_step(self) -> torch.Tensor:
        """(T, L) float64 tr F_j^{(t)} (weighted)."""
        return torch.stack(self._traces) if self._traces else torch.zeros(0, self.L, dtype=torch.float64)

    def trace_curve(self) -> torch.Tensor:
        """(T, L) tr F_j^{(<=t)}."""
        return self.trace_per_step().cumsum(0)

    def info_curve(self) -> torch.Tensor:
        """(T, L) I_t = tr F_j^{(<=t)} / tr F_j^{(<=T)} (0 where the total trace is 0)."""
        c = self.trace_curve()
        tot = c[-1:] if len(c) else c
        return torch.where(tot > 0, c / torch.where(tot > 0, tot, torch.ones_like(tot)), torch.zeros_like(c))

    def trace(self) -> torch.Tensor:
        """(L,) tr F_j^{(<=T)}."""
        return self.trace_per_step().sum(0)

    # matrices
    def factor(self) -> torch.Tensor | None:
        """Stacked factor (L, R, d) if still in factor storage, else None."""
        if self._F is not None:
            return None
        if not self._rows:
            return torch.zeros(self.L, 0, self.d)
        return torch.cat(self._rows, 0).transpose(0, 1)

    def dense(self) -> torch.Tensor:
        """Accumulated F (L, d, d), float64 on CPU."""
        if self._F is not None:
            return self._F.detach().cpu().double()
        M = self.factor().cpu().double()
        return M.transpose(1, 2) @ M

    def spectrum(self, r_max: int | None = None, eigvals_only: bool = False) -> Spectrum:
        """Per-position eigendecomposition on CPU: ``lam`` (L, R') descending, ``V`` (L, r, d)."""
        M = self.factor()
        if M is not None and M.shape[1] > 0:
            return spectrum(M, r_max=r_max, eigvals_only=eigvals_only)
        return spectrum_dense(self.dense(), r_max=r_max, eigvals_only=eigvals_only)

    def summaries(self, thresholds: Sequence[float] = (0.90, 0.95, 0.99)) -> dict:
        """Per-position trace, participation ratio, entropy rank and visible ranks (CPU tensors)."""
        lam = self.spectrum(eigvals_only=True).lam
        out = {"trace": trace(lam), "participation_ratio": participation_ratio(lam),
               "entropy_rank": entropy_rank(lam)}
        for th in thresholds:
            out[f"visible_rank_{int(round(th * 100))}"] = visible_rank(lam, th)
        return out

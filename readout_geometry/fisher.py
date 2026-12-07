"""Fisher metric of the MLM readout, batched over N positions (spec sections 2.2, 2.3, 2.6).

Conventions
-----------
* Everything is float32 unless stated; tensors stay on the device they come in on, except
  :func:`spectrum`, which runs the SVD on CPU and returns CPU tensors.
* A "factor" ``M`` is a (N, K, d) tensor with F = M^T M per position: ``M = A`` (head space, F_g)
  or ``M = A J`` (hidden space, F_h). Rows are indexed by the K retained tokens.
* Degenerate Fisher (tr F == 0, e.g. exactly one-hot p): the spectral summaries never produce
  NaN; by convention ``visible_rank = 0``, ``participation_ratio = 0`` and ``entropy_rank = 0``
  (the effective rank of the zero matrix), and :func:`valid_mask` is False there. Near one-hot p
  with tr F tiny but > 0 is handled scale-free (all summaries use lam / tr F) and stays finite.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import torch

# --------------------------------------------------------------------------------------------
# top-K truncation


class TopK(NamedTuple):
    p_top: torch.Tensor     # (N, K) float32, renormalised to sum 1
    idx: torch.Tensor       # (N, K) int64 token ids, descending probability
    dropped: torch.Tensor   # (N,) float32, full-distribution mass outside the top K
    entropy: torch.Tensor   # (N,) float32, H(p) in nats of the FULL distribution


def entropy_from_logprobs(logp: torch.Tensor) -> torch.Tensor:
    """H(p) in nats from full log-probabilities ``logp`` (..., V) -> (...,). 0 log 0 := 0."""
    p = logp.exp()
    return -(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum(-1)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """H(softmax(logits)) in nats; (..., V) -> (...,) float32."""
    return entropy_from_logprobs(torch.log_softmax(logits.float(), dim=-1))


def topk_from_logprobs(logp: torch.Tensor, K: int) -> TopK:
    """Top-K truncation from full log-probabilities ``logp`` (N, V) (any float dtype, any device).

    Returns :class:`TopK` ``(p_top, idx, dropped, entropy)``: ``p_top`` (N, K) is the top-K
    probabilities renormalised to sum to 1 (computed as a softmax over the K log-probs),
    ``idx`` (N, K) int64 the token ids in descending order, ``dropped`` (N,) the mass outside the
    top K (computed as exp(logsumexp of the excluded log-probs), accurate even when tiny; 0 if
    K == V) and ``entropy`` (N,) the entropy of the full distribution in nats.
    """
    logp = logp.float()
    V = logp.shape[-1]
    K = min(K, V)
    top_lp, idx = logp.topk(K, dim=-1, sorted=True)
    p_top = torch.softmax(top_lp, dim=-1)
    if K < V:
        rest = logp.scatter(-1, idx, float("-inf"))
        dropped = torch.logsumexp(rest, dim=-1).exp()
    else:
        dropped = torch.zeros(logp.shape[:-1], dtype=logp.dtype, device=logp.device)
    return TopK(p_top, idx, dropped, entropy_from_logprobs(logp))


def topk_probs(logits: torch.Tensor, K: int) -> TopK:
    """Top-K truncation from full logits (N, V). See :func:`topk_from_logprobs`.

    Returns a NamedTuple ``(p_top, idx, dropped, entropy)``; ``p_top, idx, dropped = r[:3]``.
    The entropy is that of the full (untruncated) softmax.
    """
    return topk_from_logprobs(torch.log_softmax(logits.float(), dim=-1), K)


# --------------------------------------------------------------------------------------------
# factors


def a_tilde(p_top: torch.Tensor, W_top: torch.Tensor) -> torch.Tensor:
    """A~ = diag(sqrt(p)) (W_top - 1 w_bar^T), w_bar = sum_k p_k w_k.

    ``p_top`` (N, K) (should sum to 1 per row), ``W_top`` (N, K, d) -> A (N, K, d), same dtype/device.
    A^T A is exactly the covariance of the K embeddings under ``p_top`` (= F_g on the truncated p).
    """
    w_bar = torch.einsum("nk,nkd->nd", p_top, W_top)
    return p_top.clamp_min(0).sqrt().unsqueeze(-1) * (W_top - w_bar.unsqueeze(1))


def pullback_from_u(A: torch.Tensor, u: torch.Tensor, head) -> torch.Tensor:
    """A J with J = dg/dh, given the pre-activation ``u`` (N, d) = W_t h + b_t.

    ``head`` is anything with ``gamma`` (d,), ``ln_eps`` (float), ``W_t`` (d, d), ``act`` and
    ``gelu_grad`` (e.g. :class:`readout_geometry.models.HeadParams` or a ReadoutModel).

    Exact Jacobian of g = gamma * (x - mu)/s + beta, x = act(u), s = sqrt(var_biased(x) + eps):
        J = diag(gamma) (1/s) (I - 11^T/d - xhat xhat^T/d) diag(act'(u)) W_t,  xhat = (x - mu)/s,
    where xhat uses the same s (including eps); this is exact for eps > 0, because
    d s/d x = (x - mu)/(d s). J is never formed: it is applied to A from the right, cost O(N K d^2).
    Returns (N, K, d) in the dtype/device of ``A``.
    """
    d = u.shape[-1]
    x = head.act(u)
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdim=True)
    s = torch.sqrt(var + head.ln_eps)                       # (N, 1)
    xhat = xc / s                                           # (N, d)
    B = A * (head.gamma / s).unsqueeze(1)                   # A diag(gamma)/s        (N, K, d)
    Bx = torch.einsum("nkd,nd->nk", B, xhat) / d            # (B xhat)/d             (N, K)
    B = B - B.mean(-1, keepdim=True) - Bx.unsqueeze(-1) * xhat.unsqueeze(1)
    B = B * head.gelu_grad(u).unsqueeze(1)                  # diag(act'(u))
    return B @ head.W_t                                     # W_t (out, in): J = ... @ W_t


def pullback(A: torch.Tensor, rm, h: torch.Tensor) -> torch.Tensor:
    """Pull the head-space factor back to hidden space: returns A J (N, K, d).

    ``A`` (N, K, d), ``h`` (N, d) hidden states, ``rm`` a ReadoutModel or HeadParams. Computed in
    the dtype/device of ``A`` (h is cast to match). See :func:`pullback_from_u` for the formula.
    """
    head = getattr(rm, "head", rm)
    h = h.to(device=A.device, dtype=A.dtype)
    if head.W_t.dtype != A.dtype or head.W_t.device != A.device:
        head = head.to(device=A.device, dtype=A.dtype)
    return pullback_from_u(A, head.head_u(h), head)


def jacobian_dense(head, h: torch.Tensor) -> torch.Tensor:
    """Dense closed-form J (N, d, d) for tests/debugging only (memory N d^2)."""
    N, d = h.shape
    eye = torch.eye(d, dtype=h.dtype, device=h.device).expand(N, d, d)
    return pullback_from_u(eye, head.head_u(h), head)


# --------------------------------------------------------------------------------------------
# spectra


class Spectrum(NamedTuple):
    lam: torch.Tensor        # (N, R) descending eigenvalues of M^T M, R = min(K, d), CPU float32
    V: torch.Tensor | None   # (N, r, d) right singular vectors (rows orthonormal), or None


_POOL: dict[int, ThreadPoolExecutor] = {}


def _pool(n: int) -> ThreadPoolExecutor:
    if n not in _POOL:
        _POOL[n] = ThreadPoolExecutor(max_workers=n)
    return _POOL[n]


def _spectrum_chunk(M: torch.Tensor, r: int, eigvals_only: bool, method: str):
    N, K, d = M.shape
    if method == "svd":
        if eigvals_only:
            return torch.linalg.svdvals(M).square(), None
        _, S, Vh = torch.linalg.svd(M, full_matrices=False)
        return S.square(), Vh[:, :r].contiguous()
    M64 = M.double()
    if K <= d:
        G = M64 @ M64.transpose(1, 2)                      # (N, K, K)
        if eigvals_only:
            return torch.linalg.eigvalsh(G).flip(-1).clamp_min(0).float(), None
        evals, U = torch.linalg.eigh(G)
        evals, U = evals.flip(-1).clamp_min(0), U.flip(-1)
        er = evals[:, :r]
        ok = er > 1e-12 * evals[:, :1]
        scale = torch.where(ok, er.clamp_min(1e-300).rsqrt(), torch.zeros_like(er))
        V = (U[:, :, :r].transpose(1, 2) @ M64) * scale.unsqueeze(-1)
        return evals.float(), V.float()
    G = M64.transpose(1, 2) @ M64                          # (N, d, d)
    if eigvals_only:
        return torch.linalg.eigvalsh(G).flip(-1).clamp_min(0).float(), None
    evals, Q = torch.linalg.eigh(G)
    evals, Q = evals.flip(-1).clamp_min(0), Q.flip(-1)
    ok = evals[:, :r] > 1e-12 * evals[:, :1]
    V = Q[:, :, :r].transpose(1, 2) * ok.unsqueeze(-1)
    return evals.float(), V.float().contiguous()


def spectrum(M: torch.Tensor, r_max: int | None = None, eigvals_only: bool = False,
             method: str = "gram", n_workers: int = 8) -> Spectrum:
    """Eigen-decomposition of F = M^T M for a batch of factors ``M`` (N, K, d).

    Runs on CPU (MPS has no eigh/SVD); ``M`` is copied to CPU and the output tensors are CPU
    float32. Returns :class:`Spectrum` ``(lam, V)``: ``lam`` (N, min(K, d)) descending, clamped
    at >= 0; ``V`` (N, r, d) the top-r eigenvectors of F (orthonormal rows), r = min(K, d) or
    ``r_max`` if given; ``V`` is ``None`` if ``eigvals_only``.

    ``method="gram"`` (default): float64 eigh of the smaller Gram matrix (M M^T if K <= d, else
    M^T M); for K <= d the vectors are V = Lambda^{-1/2} U^T M. In both cases vectors whose
    eigenvalue is <= 1e-12 * lam_max are returned as zero rows (they span nothing measurable; this includes
    every vector when F == 0). Eigenvalues agree with the SVD route to ~1e-7 relative to lam_max.
    ``method="svd"``: batched float32 thin SVD (slower; zero-eigenvalue vectors are arbitrary
    orthonormal completions).
    The batch is split over ``n_workers`` threads (LAPACK releases the GIL); about 0.2 s for
    N = K = 256, d = 768 on an M4 with 8 workers.
    """
    if method not in ("gram", "svd"):
        raise ValueError(f"unknown method {method!r}")
    M = M.detach().to("cpu", torch.float32)
    N, K, d = M.shape
    R = min(K, d)
    r = R if r_max is None else min(r_max, R)
    n_chunks = max(1, min(N, 2 * n_workers))
    chunks = M.chunk(n_chunks) if N else [M]
    if n_workers > 1 and len(chunks) > 1:
        res = list(_pool(n_workers).map(lambda c: _spectrum_chunk(c, r, eigvals_only, method), chunks))
    else:
        res = [_spectrum_chunk(c, r, eigvals_only, method) for c in chunks]
    lam = torch.cat([x[0] for x in res]).float()
    V = None if eigvals_only else torch.cat([x[1] for x in res])
    return Spectrum(lam, V)


# --------------------------------------------------------------------------------------------
# spectral summaries (lam: (N, R) descending, non-negative; any device)


def trace(lam: torch.Tensor) -> torch.Tensor:
    """tr F = sum of eigenvalues; (N, R) -> (N,)."""
    return lam.clamp_min(0).sum(-1)


def trace_from_factor(M: torch.Tensor) -> torch.Tensor:
    """tr F = ||M||_F^2 per position without an SVD; (N, K, d) -> (N,)."""
    return M.square().sum((-2, -1))


def valid_mask(lam: torch.Tensor) -> torch.Tensor:
    """(N,) bool: True where tr F > 0 and finite, i.e. where the spectral summaries are meaningful."""
    t = trace(lam)
    return torch.isfinite(t) & (t > 0)


def _shares(lam: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lam = lam.clamp_min(0)
    t = lam.sum(-1, keepdim=True)
    ok = torch.isfinite(t) & (t > 0)
    q = torch.where(ok, lam / torch.where(ok, t, torch.ones_like(t)), torch.zeros_like(lam))
    return q, ok.squeeze(-1)


def visible_rank(lam: torch.Tensor, threshold: float = 0.95) -> torch.Tensor:
    """Smallest r with sum_{i<=r} lam_i >= threshold * tr F; (N, R) -> (N,) int64.

    ``lam`` must be sorted descending. Returns 0 where tr F == 0 (see module docstring); at most R.
    A relative slack of 1e-6 absorbs fp32 round-off in the cumulative sum.
    """
    q, ok = _shares(lam)
    cum = q.cumsum(-1)
    r = (cum < threshold - 1e-6).sum(-1) + 1
    r = r.clamp(max=lam.shape[-1])
    return torch.where(ok, r, torch.zeros_like(r))


def participation_ratio(lam: torch.Tensor) -> torch.Tensor:
    """PR = (tr F)^2 / tr(F^2) = 1 / sum q_i^2, q = lam / tr F; (N, R) -> (N,). 0 where tr F == 0."""
    q, ok = _shares(lam)
    s2 = q.square().sum(-1)
    return torch.where(ok, 1.0 / torch.where(ok, s2, torch.ones_like(s2)), torch.zeros_like(s2))


def entropy_rank(lam: torch.Tensor) -> torch.Tensor:
    """exp(H(q)), q = lam / tr F, 0 log 0 := 0; (N, R) -> (N,). 0 where tr F == 0."""
    q, ok = _shares(lam)
    H = -(q * torch.where(q > 0, q.log(), torch.zeros_like(q))).sum(-1)
    return torch.where(ok, H.exp(), torch.zeros_like(H))


# --------------------------------------------------------------------------------------------
# permuted-codebook control, dense reference


def permute_codebook(idx: torch.Tensor, vocab_size: int, generator: torch.Generator | None = None,
                     exclude_special=None, chunk: int = 64) -> torch.Tensor:
    """Permuted-codebook control (spec 2.6): replace each row of ``idx`` (N, K) by K distinct
    token ids drawn uniformly without replacement from {0..vocab_size-1} minus ``exclude_special``
    (iterable of ids, e.g. ``tokenizer.all_special_ids``). Slot k keeps its probability, so pass
    the result as ``idx_override`` with the original ``p_top``. Draws are independent across rows
    and independent of the original ids (an original id may be redrawn). ``generator`` is a CPU
    ``torch.Generator``; the result is int64 on ``idx.device``.
    """
    N, K = idx.shape
    allowed = torch.ones(vocab_size, dtype=torch.bool)
    if exclude_special is not None:
        ex = torch.as_tensor(list(exclude_special), dtype=torch.long)
        if ex.numel():
            allowed[ex] = False
    pool = allowed.nonzero().squeeze(-1)
    if pool.numel() < K:
        raise ValueError(f"only {pool.numel()} allowed ids for K={K}")
    out = torch.empty(N, K, dtype=torch.long)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        keys = torch.rand(e - s, pool.numel(), generator=generator)
        out[s:e] = pool[keys.topk(K, dim=-1).indices]   # random K-subset in random order
    return out.to(idx.device)


def fisher_dense(p_full: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Reference F = W^T (diag(p) - p p^T) W. ``p_full`` (V,) or (N, V), ``W`` (V, d) -> (d, d) or (N, d, d).

    Memory N d^2 and compute N V d^2: tests and small vocabularies only.
    """
    single = p_full.dim() == 1
    p = p_full.unsqueeze(0) if single else p_full
    WpW = torch.einsum("nv,vd,ve->nde", p, W, W)
    wbar = p @ W
    F = WpW - wbar.unsqueeze(-1) * wbar.unsqueeze(-2)
    return F[0] if single else F


# --------------------------------------------------------------------------------------------
# convenience


def fisher_factors_from_topk(rm, h: torch.Tensor, p_top: torch.Tensor, idx: torch.Tensor,
                             space: str = "h") -> torch.Tensor:
    """Factor M from a precomputed top-K (e.g. from a cache).

    ``rm`` ReadoutModel (or HeadParams), ``h`` (N, d), ``p_top`` (N, K), ``idx`` (N, K) token ids
    whose embeddings are used (original or permuted). Returns M (N, K, d) float32 on ``rm``'s
    device: A for ``space="g"``, A J for ``space="h"``.
    """
    head = getattr(rm, "head", rm)
    dev = head.W.device
    W_top = head.W[idx.to(dev)]
    A = a_tilde(p_top.to(dev, W_top.dtype), W_top)
    if space == "g":
        return A
    if space != "h":
        raise ValueError(f"space must be 'h' or 'g', got {space!r}")
    return pullback(A, head, h.to(dev))


@torch.no_grad()
def fisher_factors(rm, h: torch.Tensor, K: int = 256, space: str = "h",
                   idx_override: torch.Tensor | None = None) -> dict:
    """One-call Fisher factor for N positions.

    ``rm`` ReadoutModel, ``h`` (N, d) last-layer hidden states (any device; moved to rm.device).
    p = softmax(rm.logits(h)) is truncated to the top K. If ``idx_override`` (N, K) is given
    (e.g. from :func:`permute_codebook`), the slot probabilities ``p_top`` are kept but the
    embeddings of ``idx_override`` are used (permuted-codebook control).

    Returns a dict (tensors on rm.device, float32 unless noted):
      ``M`` (N, K, d) factor, F = M^T M (A for space "g", A J for space "h");
      ``p_top`` (N, K); ``idx`` (N, K) int64 original top-K ids; ``idx_used`` (N, K) ids whose
      embeddings built M; ``dropped`` (N,) mass outside top K; ``entropy`` (N,) full H(p) in nats;
      ``trace`` (N,) tr F = ||M||_F^2.
    Peak memory is about 3 * N K d * 4 bytes (+ N V * 4 for logits): ~0.6 GB at N = K = 256.
    """
    h = h.to(rm.device, torch.float32)
    tk = topk_probs(rm.logits(h), K)
    idx_used = tk.idx if idx_override is None else idx_override.to(rm.device)
    M = fisher_factors_from_topk(rm, h, tk.p_top, idx_used, space=space)
    return {"M": M, "p_top": tk.p_top, "idx": tk.idx, "idx_used": idx_used,
            "dropped": tk.dropped, "entropy": tk.entropy, "trace": trace_from_factor(M)}


# --------------------------------------------------------------------------------------------
# exact (full-vocabulary) Fisher, as (N, d, d) matrices


def _sym_unpack(packed: torch.Tensor, iu: torch.Tensor, ju: torch.Tensor, d: int) -> torch.Tensor:
    """(N, d(d+1)/2) upper-triangle entries -> (N, d, d) symmetric."""
    N = packed.shape[0]
    out = packed.new_zeros(N, d, d)
    out[:, iu, ju] = packed
    out[:, ju, iu] = packed
    return out


class ExactFisher:
    """Full-vocabulary head-space Fisher F_g = W^T (diag(p) - p p^T) W (no top-K truncation).

    For p (N, V) it returns F_g (N, d, d). Computation (exact up to fp32 round-off, all on W's device):

    * w_bar = W^T p; every token contributes p_v (w_v - w_bar)(w_v - w_bar)^T;
    * the ``k_head`` most probable tokens of each row are summed as a centred factor
      A = diag(sqrt(p_top)) (W_top - w_bar) (as in :func:`a_tilde`, but with the raw, not renormalised,
      probabilities), which keeps near-one-hot rows accurate;
    * the remaining tokens ("tail", mass m) are summed with one dense GEMM over the vocabulary,
      p_tail @ [w'_v w'_v^T]_{upper triangle}, in coordinates w' = w - c shifted by the mean row c of W,
      and re-centred with T2 - t1 w_bar'^T - w_bar' t1^T + m w_bar' w_bar'^T (t1 = W'^T p_tail).
      The outer-product table is built in vocabulary chunks of ``v_chunk`` rows and shared by all rows
      of all distributions passed in one call, so pass large batches (about 1000 rows).

    ``fg(p)`` accepts one (N, V) tensor or a list of them (e.g. the original and two permuted-codebook
    distributions), which share the chunk table; it returns a tensor or a list accordingly.
    Rows of p are renormalised to sum 1 first (removes the fp32 normalisation error of a softmax; at
    near one-hot rows that error would otherwise dominate tr F). Memory: about N_total * d^2 * 2 + v_chunk * d^2 * 2
    floats.
    """

    def __init__(self, W: torch.Tensor, k_head: int = 256, v_chunk: int = 2048):
        self.W = W
        self.V, self.d = W.shape
        self.c = W.mean(0)
        self.Wc = W - self.c
        self.k_head = min(k_head, self.V)
        self.v_chunk = v_chunk
        self.iu, self.ju = torch.triu_indices(self.d, self.d, device=W.device)

    @torch.no_grad()
    def fg(self, p):
        single = isinstance(p, torch.Tensor)
        ps = [p] if single else list(p)
        ps = [x.to(self.W.device, self.W.dtype) for x in ps]
        sizes = [len(x) for x in ps]
        P = torch.cat(ps, 0)                                      # (Ntot, V)
        P = P / P.sum(-1, keepdim=True)
        wb = P @ self.Wc                                          # w_bar - c (sum p = 1)
        top_p, top_i = P.topk(self.k_head, dim=-1)
        A = top_p.clamp_min(0).sqrt().unsqueeze(-1) * (self.Wc[top_i] - wb.unsqueeze(1))
        F = A.mT @ A                                              # head part, centred
        del A
        if self.k_head < self.V:
            tail = P.scatter(1, top_i, 0.0)
            del P
            m = tail.sum(-1)
            t1 = tail @ self.Wc
            acc = tail.new_zeros(len(tail), len(self.iu))
            for s in range(0, self.V, self.v_chunk):
                Wk = self.Wc[s:s + self.v_chunk]
                acc += tail[:, s:s + self.v_chunk] @ (Wk[:, self.iu] * Wk[:, self.ju])
            del tail
            F += _sym_unpack(acc, self.iu, self.ju, self.d)
            del acc
            # F += -t1 wb^T - wb t1^T + m wb wb^T
            F.baddbmm_(t1.unsqueeze(-1), wb.unsqueeze(-2), alpha=-1.0)
            F.baddbmm_(wb.unsqueeze(-1), t1.unsqueeze(-2), alpha=-1.0)
            x = m.clamp_min(0).sqrt().unsqueeze(-1) * wb
            F.baddbmm_(x.unsqueeze(-1), x.unsqueeze(-2))
        F = 0.5 * (F + F.mT)
        out = list(F.split(sizes))
        return out[0] if single else out


def pullback_matrix(Fg: torch.Tensor, u: torch.Tensor, head) -> torch.Tensor:
    """F_h = J^T F_g J for symmetric ``Fg`` (N, d, d), given u (N, d) = W_t h + b_t (see
    :func:`pullback_from_u`). Returns (N, d, d) symmetric, dtype/device of ``Fg``."""
    FJ = pullback_from_u(Fg, u, head)                 # F_g J
    Fh = pullback_from_u(FJ.mT.contiguous(), u, head)  # (F_g J)^T J = J^T F_g J
    return 0.5 * (Fh + Fh.mT)


def eigvals_from_matrix(F: torch.Tensor, n_workers: int = 8) -> torch.Tensor:
    """Descending, clamped (>= 0) eigenvalues of symmetric (N, d, d) matrices; float64 eigvalsh on
    CPU (threaded), returned as CPU float32 (N, d)."""
    F = F.detach().cpu().to(torch.float64)
    N = F.shape[0]
    chunks = F.chunk(max(1, min(N, 2 * n_workers))) if N else [F]
    f = lambda c: torch.linalg.eigvalsh(c).flip(-1).clamp_min(0)  # noqa: E731
    res = list(_pool(n_workers).map(f, chunks)) if n_workers > 1 and len(chunks) > 1 else [f(c) for c in chunks]
    return torch.cat(res).float()


def pr_from_matrix(F: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(tr F, PR) for symmetric (N, d, d) F without eigendecomposition (PR = tr(F)^2 / ||F||_F^2;
    0 where tr F == 0, as in :func:`participation_ratio`)."""
    tr = torch.diagonal(F, dim1=-2, dim2=-1).sum(-1)
    s2 = F.square().sum((-2, -1))
    ok = (tr > 0) & (s2 > 0) & torch.isfinite(tr)
    pr = torch.where(ok, tr.square() / torch.where(ok, s2, torch.ones_like(s2)), torch.zeros_like(tr))
    return tr, pr


def permute_within_groups(p: torch.Tensor, groups, generator: torch.Generator | None = None) -> torch.Tensor:
    """Full-vocabulary permuted codebook: for every row of ``p`` (N, V) and every group label g >= 0
    of ``groups`` (V,) (numpy or torch ints), the probabilities of the ids in group g are reassigned
    to a uniformly random permutation of those ids, independently per row; ids with label < 0 keep
    their probability. With one group of all non-special ids this is the K = V case of
    :func:`permute_codebook`; with log-frequency bins it is the K = V frequency-matched control.
    Random keys are drawn on CPU from ``generator``. Returns a new (N, V) tensor on p's device."""
    g = torch.as_tensor(groups, dtype=torch.long)
    N = p.shape[0]
    out = p.clone()
    for lab in torch.unique(g).tolist():
        if lab < 0:
            continue
        ids = (g == lab).nonzero().squeeze(-1)
        if ids.numel() < 2:
            continue
        keys = torch.rand(N, ids.numel(), generator=generator)
        src = ids[keys.argsort(-1)].to(p.device)               # (N, n_g): source id for each slot
        out[:, ids.to(p.device)] = p.gather(1, src)
    return out

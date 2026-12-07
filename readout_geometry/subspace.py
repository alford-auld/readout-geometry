"""Subspace statistics and controls (spec sections 2.3, 2.4, 2.6, E2, E4).

Conventions: a subspace of dimension r in R^d is given by ``V`` (r, d) with orthonormal rows;
the projector is P = V^T V. Inputs may be torch tensors (any device) or numpy arrays; scalar
statistics are returned as Python floats, batched ones as torch tensors on the input device.
Computations are done in the input dtype unless stated (pass float64 for tight checks).
"""
from __future__ import annotations

from typing import Iterable

import torch


def _t(x, dtype=None) -> torch.Tensor:
    x = torch.as_tensor(x)
    return x if dtype is None else x.to(dtype)


def _c64(x) -> torch.Tensor:
    """CPU float64 copy (MPS has no float64)."""
    return torch.as_tensor(x).detach().cpu().to(torch.float64)


# --------------------------------------------------------------------------------------------
# basic subspaces


def projector(V) -> torch.Tensor:
    """P = V^T V, (d, d), for orthonormal rows ``V`` (r, d)."""
    V = _t(V)
    return V.T @ V


def keep(X, V) -> torch.Tensor:
    """Component of rows of ``X`` (n, d) in span(V): X V^T V, (n, d)."""
    X, V = _t(X), _t(V).to(_t(X).dtype)
    return (X @ V.T) @ V


def remove(X, V) -> torch.Tensor:
    """Component of rows of ``X`` (n, d) orthogonal to span(V): X - X V^T V, (n, d)."""
    X = _t(X)
    return X - keep(X, V)


def random_subspace(r: int, d: int, generator: torch.Generator | None = None,
                    dtype=torch.float32) -> torch.Tensor:
    """Haar-uniform random r-dimensional subspace: (r, d) orthonormal rows, CPU."""
    G = torch.randn(d, r, generator=generator, dtype=torch.float64)
    Q, R = torch.linalg.qr(G)
    Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)    # make the distribution exactly Haar
    return Q.T.to(dtype).contiguous()


def orthonormalize(V, tol: float = 1e-6) -> torch.Tensor:
    """Orthonormal basis (rows) of the row span of ``V`` (m, d); drops directions with singular
    value <= tol * max singular value. Returns (r, d), r <= min(m, d), in float64-accurate form
    cast back to the input dtype."""
    V = _t(V)
    dt, dev = V.dtype, V.device
    _, S, Vh = torch.linalg.svd(_c64(V), full_matrices=False)
    if S.numel() == 0 or S[0] == 0:
        return V.new_zeros((0, V.shape[-1]))
    return Vh[S > tol * S[0]].to(device=dev, dtype=dt).contiguous()


def sum_subspace(V1, V2, tol: float = 1e-6) -> torch.Tensor:
    """Orthonormal basis (rows) of span(V1) + span(V2); dimension = rank of the stacked rows."""
    V1, V2 = _t(V1), _t(V2)
    return orthonormalize(torch.cat([V1, V2.to(V1.dtype)], 0), tol)


def _is_cov(A: torch.Tensor) -> bool:
    return A.dim() == 2 and A.shape[0] == A.shape[1] and torch.allclose(A, A.T, rtol=1e-5, atol=1e-8)


def pca_subspace(X_or_C, r: int, kind: str = "auto", return_eigvals: bool = False):
    """Top-r principal subspace, (r, d) orthonormal rows (float64 computation, input dtype out).

    ``X_or_C`` is either data rows X (n, d) (centred internally) or a PSD matrix C (d, d).
    ``kind``: "data", "cov" or "auto" (square and symmetric -> cov). With ``return_eigvals``,
    also returns the descending eigenvalues (d,) of the (biased, 1/n) covariance.
    """
    A = _t(X_or_C)
    dt = A.dtype if A.is_floating_point() else torch.float32
    if kind == "auto":
        kind = "cov" if _is_cov(A) else "data"
    if kind == "cov":
        C = _c64(A)
    elif kind == "data":
        X = _c64(A)
        Xc = X - X.mean(0, keepdim=True)
        C = Xc.T @ Xc / X.shape[0]
    else:
        raise ValueError(kind)
    ev, Q = torch.linalg.eigh(C)
    ev, Q = ev.flip(0), Q.flip(1)
    V = Q[:, :r].T.to(dt).contiguous()
    return (V, ev.to(dt)) if return_eigvals else V  # CPU tensors


def covariance(X, center: bool = True) -> torch.Tensor:
    """Biased (1/n) covariance of rows ``X`` (n, d) -> (d, d), float64 on CPU."""
    X = _c64(X)
    if center:
        X = X - X.mean(0, keepdim=True)
    return X.T @ X / X.shape[0]


def mismatched_indices(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random j(i) != i for i in 0..n-1 (n >= 2), for the mismatched-subspace control: (n,) int64."""
    if n < 2:
        raise ValueError("need n >= 2")
    off = torch.randint(1, n, (n,), generator=generator)
    return (torch.arange(n) + off) % n


# --------------------------------------------------------------------------------------------
# captured fraction, enrichment, ratios


def captured_fraction(V, C) -> float:
    """rho(U; C) = tr(P_U C) / tr C for orthonormal rows ``V`` (r, d) and PSD ``C`` (d, d)."""
    V, C = _c64(V), _c64(C)
    return float(torch.einsum("rd,de,re->", V, C, V) / torch.trace(C))


def captured_fraction_data(V, X, center: bool = True) -> float:
    """rho(U; Cov(X)) from data rows ``X`` (n, d) without forming C: sum ||P x_c||^2 / sum ||x_c||^2."""
    X, V = _c64(X), _c64(V)
    if center:
        X = X - X.mean(0, keepdim=True)
    return float((X @ V.T).square().sum() / X.square().sum())


def enrichment(rho, r: int, d: int):
    """eta = rho / (r / d); 1 for a random subspace in expectation. Works on floats or arrays."""
    return rho / (r / d)


def contextual_visibility_ratio(V, cov_S, cov_all) -> float:
    """phi_S = rho(U; Cov_S) / rho(U; Cov_all) (spec E2)."""
    return captured_fraction(V, cov_S) / captured_fraction(V, cov_all)


def fisher_weighted_variation(F, cov) -> float:
    """kappa_S = 1/2 tr(F Cov) (spec 2.4)."""
    F, cov = _c64(F), _c64(cov)
    return float(0.5 * (F * cov.T).sum())


def variance_reduction(V, cov_within, cov_total) -> float:
    """VR(U) = 1 - tr(P Cov_within) / tr(P Cov_total) (spec E4)."""
    V, cw, ct = _c64(V), _c64(cov_within), _c64(cov_total)
    return float(1.0 - torch.einsum("rd,de,re->", V, cw, V) / torch.einsum("rd,de,re->", V, ct, V))


def visible_fraction(delta, V) -> torch.Tensor | float:
    """||P delta||^2 / ||delta||^2.

    ``delta`` (d,) with ``V`` (r, d) -> float; or ``delta`` (n, d) with ``V`` (r, d) (shared) or
    (n, r, d) (per row; zero rows allowed) -> (n,) tensor. Returns 0 where delta == 0.
    """
    delta = _t(delta)
    V = _t(V).to(delta.dtype).to(delta.device)
    single = delta.dim() == 1
    D = delta.unsqueeze(0) if single else delta
    if V.dim() == 2:
        num = (D @ V.T).square().sum(-1)
    else:
        num = torch.einsum("nrd,nd->nr", V, D).square().sum(-1)
    den = D.square().sum(-1)
    out = torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(den))
    return float(out[0]) if single else out


# --------------------------------------------------------------------------------------------
# mean Fisher


class FisherAccumulator:
    """Streaming sum of F_i = M_i^T M_i over positions, as a float64 (d, d) Gram on CPU.

    ``add(M)`` with M (n, K, d) on any device (the n K x d product is formed on M's device in
    float32 if it is not CPU, else in float64, then accumulated in float64 on CPU).
    ``mean()`` returns the (d, d) float64 mean Fisher; ``count`` the number of positions.
    """

    def __init__(self, d: int):
        self.d = d
        self.G = torch.zeros(d, d, dtype=torch.float64)
        self.count = 0

    def add(self, M: torch.Tensor) -> None:
        n = M.shape[0]
        Mf = M.reshape(-1, self.d)
        if Mf.device.type == "cpu":
            Mf = Mf.double()
            self.G += Mf.T @ Mf
        else:
            self.G += (Mf.T @ Mf).cpu().to(torch.float64)
        self.count += n

    def mean(self) -> torch.Tensor:
        return self.G / max(self.count, 1)


def visible_from_matrix(F, threshold: float = 0.95, r: int | None = None) -> dict:
    """Eigendecompose a PSD (d, d) matrix and return its visible subspace (spec 2.3).

    Returns dict: ``lam`` (d,) descending (float64, clamped >= 0), ``r`` (int; ``r`` if given,
    else the smallest r with cumulative share >= threshold), ``V`` (r, d) float32 orthonormal rows,
    ``V_all`` (d, d) float64 all eigenvectors as rows, ``trace`` (float).
    """
    from .fisher import visible_rank

    F = _c64(F)
    F = 0.5 * (F + F.T)
    ev, Q = torch.linalg.eigh(F)
    lam, Q = ev.flip(0).clamp_min(0), Q.flip(1)
    if r is None:
        r = int(visible_rank(lam.unsqueeze(0), threshold)[0])
    return {"lam": lam, "r": r, "V": Q[:, :r].T.float().contiguous(), "V_all": Q.T.contiguous(),
            "trace": float(lam.sum())}


def subspace_from_mean_fisher(Ms, threshold: float = 0.95, r: int | None = None) -> dict:
    """Visible subspace of the mean Fisher (1/n) sum_i M_i^T M_i.

    ``Ms`` is a tensor (n, K, d) or an iterable of such chunks (any device). Accumulates a d x d
    float64 Gram on CPU (:class:`FisherAccumulator`), never storing per-position Fishers.
    Returns the dict of :func:`visible_from_matrix` plus ``F`` (d, d) float64 mean Fisher and ``n``.
    """
    if isinstance(Ms, torch.Tensor):
        Ms = [Ms]
    acc = None
    for M in Ms:
        if acc is None:
            acc = FisherAccumulator(M.shape[-1])
        acc.add(M)
    if acc is None:
        raise ValueError("no factors given")
    F = acc.mean()
    out = visible_from_matrix(F, threshold, r)
    out.update(F=F, n=acc.count)
    return out

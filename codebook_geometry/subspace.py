"""Local subspaces, enrichment, split-half and principal angles (spec sections 2.3, 5 S3/S5, 7).

Re-exports the reusable pieces of :mod:`readout_geometry.subspace` (torch based) and adds what
the FLAN-T5 study needs.

Conventions (same as ``readout_geometry``): a subspace of dimension r in R^d is given by ``V``
(r, d) with **orthonormal rows**; the projector is P = V^T V. The functions defined here accept
torch tensors (any device) or numpy arrays, compute in float64 on CPU (numpy) and return numpy
arrays / Python floats.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats as _sps

from readout_geometry.subspace import (  # noqa: F401  (re-exports)
    FisherAccumulator,
    captured_fraction,
    captured_fraction_data,
    covariance,
    enrichment,
    keep,
    mismatched_indices,
    orthonormalize,
    pca_subspace,
    projector,
    random_subspace,
    remove,
    subspace_from_mean_fisher,
    sum_subspace,
    visible_fraction,
    visible_from_matrix,
)

THRESHOLDS = (0.90, 0.95, 0.99)


def as_np64(x) -> np.ndarray:
    """float64 numpy copy of a torch tensor (any device) or array-like."""
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        if x.dtype.is_floating_point:
            x = x.double()
        x = x.numpy()
    return np.asarray(x, dtype=np.float64)


def orthonormal_rows(V, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis (rows, (r, d)) of the row span of ``V`` (m, d) via SVD, float64.

    Directions with singular value <= tol * s_max are dropped (r = numerical rank)."""
    V = as_np64(V)
    if V.ndim == 1:
        V = V[None]
    if V.shape[0] == 0:
        return V.reshape(0, V.shape[-1])
    _, s, Vh = np.linalg.svd(V, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return np.zeros((0, V.shape[1]))
    return Vh[s > tol * s[0]]


def random_orthonormal_rows(r: int, d: int, rng: np.random.Generator | int | None = None,
                            within=None) -> np.ndarray:
    """Haar-random r-dimensional subspace as (r, d) orthonormal rows (float64 numpy).

    With ``within`` (k, d) orthonormal rows (k >= r), the subspace is Haar-random inside span(within).
    """
    rng = np.random.default_rng(rng)
    if within is None:
        G = rng.standard_normal((d, r))
        Q, R = np.linalg.qr(G)
        return (Q * np.sign(np.diag(R))).T
    W = as_np64(within)
    k = W.shape[0]
    if r > k:
        raise ValueError(f"r={r} > dim(within)={k}")
    return random_orthonormal_rows(r, k, rng) @ W


# --------------------------------------------------------------------------------------------
# principal angles


def principal_angles(V1, V2, orthonormalize_inputs: bool = False) -> dict:
    """Principal angles between span(V1) (r1, d) and span(V2) (r2, d).

    Rows must be orthonormal unless ``orthonormalize_inputs`` (then raw bases are fine).
    Returns dict: ``cos`` (k,) descending cosines in [0, 1] with k = min(r1, r2); ``angles`` (k,)
    radians ascending; ``mean_cos2`` = sum cos^2 / k; ``sum_cos2`` = tr(P1 P2);
    ``min_angle``, ``max_angle`` (radians); ``r1``, ``r2``.
    """
    A, B = as_np64(V1), as_np64(V2)
    if orthonormalize_inputs:
        A, B = orthonormal_rows(A), orthonormal_rows(B)
    r1, r2 = A.shape[0], B.shape[0]
    k = min(r1, r2)
    if k == 0:
        return {"cos": np.zeros(0), "angles": np.zeros(0), "mean_cos2": float("nan"),
                "sum_cos2": 0.0, "min_angle": float("nan"), "max_angle": float("nan"), "r1": r1, "r2": r2}
    c = np.clip(np.linalg.svd(A @ B.T, compute_uv=False)[:k], 0.0, 1.0)   # descending
    # arccos is ill-conditioned near 1: for small angles use sines = singular values of the
    # smaller basis' component orthogonal to the larger subspace (Bjorck & Golub).
    small_b, big_a = (B, A) if r2 <= r1 else (A, B)
    s = np.clip(np.linalg.svd(small_b - (small_b @ big_a.T) @ big_a, compute_uv=False), 0.0, 1.0)
    s = np.sort(s)[:k]                                                   # ascending, pairs with c
    ang = np.where(c > np.sqrt(0.5), np.arcsin(s), np.arccos(c))
    return {"cos": c, "angles": ang, "mean_cos2": float((c ** 2).sum() / k),
            "sum_cos2": float((c ** 2).sum()), "min_angle": float(ang[0]), "max_angle": float(ang[-1]),
            "r1": r1, "r2": r2}


def principal_angles_random_baseline(r1: int, r2: int, d: int, n_mc: int = 0,
                                     rng: np.random.Generator | int | None = None) -> dict:
    """Random-subspace baseline for :func:`principal_angles` (two independent Haar subspaces).

    Analytic: E tr(P1 P2) = r1 r2 / d, hence E[mean_cos2] = max(r1, r2) / d.
    With ``n_mc > 0`` also Monte-Carlo means of ``mean_cos2``, ``min_angle``, ``max_angle``
    (the extreme angles have no simple closed form).
    """
    out = {"sum_cos2": r1 * r2 / d, "mean_cos2": max(r1, r2) / d}
    if n_mc > 0:
        rng = np.random.default_rng(rng)
        draws = [principal_angles(random_orthonormal_rows(r1, d, rng), random_orthonormal_rows(r2, d, rng))
                 for _ in range(n_mc)]
        for key in ("mean_cos2", "min_angle", "max_angle"):
            vals = np.array([dr[key] for dr in draws])
            out[f"mc_{key}"] = float(vals.mean())
            out[f"mc_{key}_sd"] = float(vals.std(ddof=1)) if n_mc > 1 else 0.0
    return out


# --------------------------------------------------------------------------------------------
# local visible subspace from Fisher factors


def rank_at_threshold(lam, threshold: float = 0.95) -> int:
    """Smallest r with sum_{i<=r} lam_i >= threshold * sum lam (lam descending, >= 0); 0 if tr == 0."""
    lam = as_np64(lam)
    tot = lam.sum()
    if tot <= 0:
        return 0
    cum = np.cumsum(lam) / tot
    return int(min(lam.size, np.sum(cum < threshold - 1e-12) + 1))


def participation_ratio(lam) -> float:
    """(tr F)^2 / tr F^2; 0 for the zero matrix."""
    lam = as_np64(lam)
    s2 = float((lam ** 2).sum())
    return float(lam.sum() ** 2 / s2) if s2 > 0 else 0.0


def fisher_spectrum_from_factors(G) -> tuple[np.ndarray, np.ndarray]:
    """Nonzero-capable spectrum of F = G^T G for a factor G (n, d).

    Returns (lam, Vall): ``lam`` (k,) descending (clamped >= 0), k = min(n, d); ``Vall`` (k, d)
    orthonormal eigenvectors as rows. Uses the n x n Gram G G^T when n < d (v_i = G^T w_i / sqrt(lam_i);
    eigenvectors with lam_i ~ 0 are completed to an orthonormal set), else the d x d matrix.
    """
    G = as_np64(G)
    n, d = G.shape
    if n < d:
        K = G @ G.T
        ev, W = np.linalg.eigh(0.5 * (K + K.T))
        ev, W = ev[::-1].clip(min=0), W[:, ::-1]
        V = G.T @ W                                    # (d, n), columns have norm sqrt(lam)
        tol = max(ev[0], 0) * n * np.finfo(float).eps * 10 if ev.size else 0.0
        good = ev > tol
        V[:, good] /= np.sqrt(ev[good])
        if (~good).any():                              # complete the null directions orthonormally
            Vg = V[:, good]
            R = np.random.default_rng(0).standard_normal((d, int((~good).sum())))
            R -= Vg @ (Vg.T @ R)
            Qr, _ = np.linalg.qr(R)
            V[:, ~good] = Qr
            ev[~good] = 0.0
        return ev, V.T
    F = G.T @ G
    ev, Q = np.linalg.eigh(0.5 * (F + F.T))
    return ev[::-1].clip(min=0), Q[:, ::-1].T


def local_visible(G, threshold: float = 0.95, r: int | None = None,
                  thresholds: Sequence[float] = THRESHOLDS) -> dict:
    """Local visible subspace (spec 2.3) of F = G^T G from a factor G (n, d) (e.g. K x d top-K rows).

    Returns dict: ``lam`` (min(n, d),) descending; ``V_all`` matching eigenvectors (rows);
    ``r`` (given, else rank at ``threshold``); ``V`` (r, d) visible basis (orthonormal rows);
    ``ranks`` {t: rank at t} for the sweep ``thresholds``; ``trace``; ``pr`` participation ratio.
    The invisible subspace U_perp is the orthogonal complement of ``V`` (use :func:`remove`).
    """
    lam, Vall = fisher_spectrum_from_factors(G)
    if r is None:
        r = rank_at_threshold(lam, threshold)
    return {"lam": lam, "V_all": Vall, "r": int(r), "V": Vall[:r],
            "ranks": {float(t): rank_at_threshold(lam, t) for t in thresholds},
            "trace": float(lam.sum()), "pr": participation_ratio(lam)}


# --------------------------------------------------------------------------------------------
# local decomposition for pairs (spec S3)


def visible_fraction_np(delta, V) -> float:
    """||V delta||^2 / ||delta||^2 for orthonormal rows V (r, d); 0 if delta == 0."""
    x, V = as_np64(delta).ravel(), as_np64(V)
    den = float(x @ x)
    return float(np.sum((V @ x) ** 2) / den) if den > 0 else 0.0


def pair_decomposition(delta, V1, V2, n_mc: int = 0, rng: np.random.Generator | int | None = None,
                       tol: float = 1e-10) -> dict:
    """Decompose Delta h against the local sum subspace U(h1) + U(h2) (spec S3).

    ``V1`` (r1, d), ``V2`` (r2, d): local visible bases (orthonormal rows). The sum basis W has
    r = rank([V1; V2]) dims. Returns dict: ``frac`` = ||P_W delta||^2/||delta||^2; ``r``; ``d``;
    ``expected`` = r/d (exact mean for a Haar-random r-dim subspace, equivalently a random
    direction); ``enrichment`` = frac / (r/d); ``p_greater`` / ``p_less``: exact one-sided tail
    probabilities under the random-subspace null, where frac ~ Beta(r/2, (d-r)/2).
    With ``n_mc > 0``: ``mc_mean`` (Monte-Carlo mean over random r-dim subspaces) and
    ``enrichment_mc`` = frac / mc_mean.
    """
    W = orthonormal_rows(np.vstack([as_np64(V1), as_np64(V2)]), tol)
    x = as_np64(delta).ravel()
    d, r = x.size, W.shape[0]
    frac = visible_fraction_np(x, W)
    out = {"frac": frac, "r": r, "d": d, "expected": r / d,
           "enrichment": frac / (r / d) if r > 0 else float("nan")}
    if 0 < r < d:
        beta = _sps.beta(r / 2, (d - r) / 2)
        out["p_greater"] = float(beta.sf(frac))
        out["p_less"] = float(beta.cdf(frac))
    if n_mc > 0 and r > 0:
        rng = np.random.default_rng(rng)
        mc = np.array([visible_fraction_np(x, random_orthonormal_rows(r, d, rng)) for _ in range(n_mc)])
        out["mc_mean"] = float(mc.mean())
        out["enrichment_mc"] = frac / out["mc_mean"] if out["mc_mean"] > 0 else float("nan")
    return out


# --------------------------------------------------------------------------------------------
# split-half


def split_half(n_or_items, seed: int = 0, groups=None) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic seeded split of indices 0..n-1 into two halves (sorted index arrays).

    ``n_or_items``: an int n or a sequence/array (n = its length). Half A gets ceil(n/2) items.
    With ``groups`` (n,) labels, whole groups (e.g. sentences) go to one half, assigned in a
    seeded random order, alternating (so halves have ~equal numbers of groups).
    Typical use: half A defines the subspace, half B supplies the variation, and vice versa.
    """
    n = int(n_or_items) if np.isscalar(n_or_items) else len(n_or_items)
    rng = np.random.default_rng(seed)
    if groups is None:
        perm = rng.permutation(n)
        h = (n + 1) // 2
        return np.sort(perm[:h]), np.sort(perm[h:])
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError("groups must have length n")
    uniq = np.unique(groups)
    order = uniq[rng.permutation(len(uniq))]
    in_a = np.isin(groups, order[0::2])
    idx = np.arange(n)
    return idx[in_a], idx[~in_a]


def split_half_rows(X, seed: int = 0, groups=None):
    """Rows of ``X`` (n, ...) split by :func:`split_half`; returns (X[A], X[B])."""
    a, b = split_half(len(X), seed, groups)
    return X[a], X[b]

"""Bootstrap confidence intervals, bootstrap p-values and Holm correction (spec section 7).

All functions take numpy-compatible 1-D arrays and return Python floats / numpy arrays.
CIs are percentile intervals. ``groups`` switches to a cluster bootstrap: whole groups (e.g.
sentences or token types) are resampled with replacement and all their members are kept.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np


class CI(NamedTuple):
    estimate: float   # statistic on the original sample
    lo: float
    hi: float


def _resample_indices(n: int, n_boot: int, rng: np.random.Generator, groups=None):
    """Yield index arrays, one per bootstrap replicate."""
    if groups is None:
        for _ in range(n_boot):
            yield rng.integers(0, n, n)
        return
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError("groups must have the same length as the data")
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    G = len(counts)
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        yield np.concatenate([order[starts[g]:starts[g] + counts[g]] for g in pick])


def bootstrap_distribution(fn: Callable[[np.ndarray], float], n: int, n_boot: int = 2000,
                           seed: int = 0, groups=None) -> np.ndarray:
    """Bootstrap replicates of an arbitrary statistic.

    ``fn(idx)`` computes the statistic on the rows ``idx`` (int array, with repeats) of the
    caller's data (so it can involve several aligned arrays, e.g. labels and scores for an AUC).
    Returns (n_boot,) float64. Replicates where ``fn`` returns NaN are kept as NaN.
    """
    rng = np.random.default_rng(seed)
    return np.array([fn(idx) for idx in _resample_indices(n, n_boot, rng, groups)], dtype=np.float64)


def _ci_from(boot: np.ndarray, est: float, alpha: float) -> CI:
    b = boot[np.isfinite(boot)]
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    return CI(float(est), float(lo), float(hi))


def bootstrap_ci(values, stat: Callable = np.median, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0, groups=None) -> CI:
    """Percentile bootstrap (1 - alpha) CI of ``stat(values)``; cluster bootstrap if ``groups``.

    ``values`` (n,), ``groups`` (n,) labels or None. Returns ``CI(estimate, lo, hi)``.
    """
    v = np.asarray(values, dtype=np.float64)
    boot = bootstrap_distribution(lambda i: stat(v[i]), len(v), n_boot, seed, groups)
    return _ci_from(boot, stat(v), alpha)


def paired_bootstrap_ci(a, b, stat: Callable = np.median, n_boot: int = 2000, alpha: float = 0.05,
                        seed: int = 0, groups=None) -> CI:
    """CI of ``stat(a) - stat(b)`` for aligned (paired) samples ``a``, ``b`` (n,), resampling
    pairs jointly (cluster-wise if ``groups``). For the statistic of the differences use
    ``bootstrap_ci(a - b)``; for AUC-type statistics use :func:`bootstrap_distribution`."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("a and b must be aligned")
    boot = bootstrap_distribution(lambda i: stat(a[i]) - stat(b[i]), len(a), n_boot, seed, groups)
    return _ci_from(boot, stat(a) - stat(b), alpha)


def bootstrap_pvalue_from_replicates(boot: np.ndarray, ref: float) -> float:
    """Two-sided percentile-bootstrap p-value for H0: statistic == ``ref``.

    p = min(1, 2 min(#(boot <= ref) + 1, #(boot >= ref) + 1) / (B + 1)). Consistent with the
    percentile CI: p < alpha roughly iff ``ref`` lies outside the (1 - alpha) interval.
    """
    b = np.asarray(boot, dtype=np.float64)
    b = b[np.isfinite(b)]
    B = len(b)
    lo = (np.sum(b <= ref) + 1) / (B + 1)
    hi = (np.sum(b >= ref) + 1) / (B + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def bootstrap_pvalue(values, ref: float, stat: Callable = np.median, n_boot: int = 2000,
                     seed: int = 0, groups=None) -> float:
    """Two-sided bootstrap p-value for H0: ``stat`` of the population equals ``ref``."""
    v = np.asarray(values, dtype=np.float64)
    boot = bootstrap_distribution(lambda i: stat(v[i]), len(v), n_boot, seed, groups)
    return bootstrap_pvalue_from_replicates(boot, ref)


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values (same order as input), monotone and capped at 1.
    Reject H_i at level alpha iff ``holm(p)[i] <= alpha``."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj_sorted
    return out

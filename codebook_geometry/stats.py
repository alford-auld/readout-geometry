"""Statistics for spec section 7: re-exports :mod:`readout_geometry.stats`.

The re-exported functions already cover percentile bootstrap CIs, paired bootstrap, cluster
(grouped) bootstrap over sentences/pairs via ``groups=``, bootstrap p-values and Holm.
Added here: an empirical p-value of an observed statistic against Monte-Carlo null draws
(e.g. the straddle fraction against random-pair baselines, H6).
"""
from __future__ import annotations

import numpy as np

from readout_geometry.stats import (  # noqa: F401  (re-exports)
    CI,
    bootstrap_ci,
    bootstrap_distribution,
    bootstrap_pvalue,
    bootstrap_pvalue_from_replicates,
    holm,
    paired_bootstrap_ci,
)


def empirical_pvalue(observed: float, null_draws, alternative: str = "greater") -> float:
    """Monte-Carlo p-value of ``observed`` against ``null_draws`` (B,), with the +1 correction:
    greater: (#(null >= obs) + 1) / (B + 1); less: (#(null <= obs) + 1) / (B + 1);
    two-sided: min(1, 2 min(greater, less)). NaN draws are dropped."""
    b = np.asarray(null_draws, dtype=np.float64)
    b = b[np.isfinite(b)]
    B = len(b)
    g = (np.sum(b >= observed) + 1) / (B + 1)
    l = (np.sum(b <= observed) + 1) / (B + 1)
    if alternative == "greater":
        return float(g)
    if alternative == "less":
        return float(l)
    if alternative == "two-sided":
        return float(min(1.0, 2 * min(g, l)))
    raise ValueError(alternative)

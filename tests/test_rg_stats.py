"""Bootstrap CIs, p-values, Holm (spec section 7)."""
import numpy as np
import pytest

from readout_geometry import stats as st


def test_bootstrap_ci_coverage_of_known_mean():
    rng = np.random.default_rng(0)
    hits, n_sim = 0, 150
    for s in range(n_sim):
        x = rng.normal(2.0, 1.0, 60)
        ci = st.bootstrap_ci(x, stat=np.mean, n_boot=400, seed=s)
        assert ci.lo <= ci.estimate <= ci.hi
        hits += ci.lo <= 2.0 <= ci.hi
    cov = hits / n_sim
    assert 0.88 <= cov <= 0.99, cov


def test_cluster_bootstrap_is_wider_for_clustered_data():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(30), 20)
    x = rng.normal(0, 1, 30)[groups] + 0.1 * rng.normal(size=600)   # strong within-group correlation
    naive = st.bootstrap_ci(x, np.mean, n_boot=500)
    clus = st.bootstrap_ci(x, np.mean, n_boot=500, groups=groups)
    assert (clus.hi - clus.lo) > 2.5 * (naive.hi - naive.lo)
    # cluster coverage of the true mean 0 in simulation
    hits = 0
    for s in range(60):
        r = np.random.default_rng(100 + s)
        y = r.normal(0, 1, 30)[groups] + 0.1 * r.normal(size=600)
        ci = st.bootstrap_ci(y, np.mean, n_boot=300, seed=s, groups=groups)
        hits += ci.lo <= 0 <= ci.hi
    assert hits / 60 >= 0.85
    with pytest.raises(ValueError):
        st.bootstrap_ci(x, groups=groups[:10])


def test_reproducible_by_seed():
    x = np.random.default_rng(2).normal(size=100)
    assert st.bootstrap_ci(x, seed=3) == st.bootstrap_ci(x, seed=3)
    assert st.bootstrap_ci(x, seed=3) != st.bootstrap_ci(x, seed=4)


def test_paired_and_pvalue():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 200)
    b = a - 0.5 + 0.1 * rng.normal(size=200)
    ci = st.paired_bootstrap_ci(a, b, stat=np.mean, n_boot=1000)
    assert ci.lo > 0.4 and ci.hi < 0.6
    assert st.bootstrap_pvalue(a - b, 0.0, stat=np.mean, n_boot=1000) < 0.01
    p_null = st.bootstrap_pvalue(a - b, 0.5, stat=np.mean, n_boot=1000)
    assert p_null > 0.05
    # consistency with the CI
    c2 = st.bootstrap_ci(a - b, np.median, n_boot=1000)
    p_lo = st.bootstrap_pvalue(a - b, c2.lo - 0.05, n_boot=1000)
    assert p_lo < 0.05
    # generic statistic over several aligned arrays (e.g. a mean difference)
    boot = st.bootstrap_distribution(lambda i: a[i].mean() - b[i].mean(), len(a), n_boot=200)
    assert boot.shape == (200,)
    assert 0 <= st.bootstrap_pvalue_from_replicates(boot, 0.5) <= 1


def test_holm_textbook():
    # m = 4: sorted p 0.005, 0.01, 0.03, 0.04 -> 4*0.005=0.02, 3*0.01=0.03, 2*0.03=0.06, max(0.06, 1*0.04)=0.06
    p = [0.01, 0.04, 0.03, 0.005]
    adj = st.holm(p)
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert list(adj <= 0.05) == [True, False, False, True]
    np.testing.assert_allclose(st.holm([0.5, 0.9]), [1.0, 1.0])
    np.testing.assert_allclose(st.holm([0.02]), [0.02])

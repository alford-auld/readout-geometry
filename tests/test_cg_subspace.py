import numpy as np
import pytest
import torch

from codebook_geometry import subspace as cs


def test_projector_properties():
    V = cs.random_subspace(5, 20, torch.Generator().manual_seed(0), dtype=torch.float64)
    P = cs.projector(V)
    assert torch.allclose(P @ P, P, atol=1e-12)
    assert torch.allclose(P, P.T, atol=1e-12)
    assert abs(float(torch.trace(P)) - 5) < 1e-10
    X = torch.randn(7, 20, dtype=torch.float64)
    assert torch.allclose(cs.keep(X, V) + cs.remove(X, V), X)
    assert torch.allclose(cs.keep(X, V) @ cs.remove(X, V).T, torch.zeros(7, 7, dtype=torch.float64), atol=1e-12)


def test_random_orthonormal_rows_and_within():
    rng = np.random.default_rng(0)
    V = cs.random_orthonormal_rows(6, 30, rng)
    assert np.allclose(V @ V.T, np.eye(6), atol=1e-12)
    W = cs.random_orthonormal_rows(10, 30, rng)
    S = cs.random_orthonormal_rows(4, 30, rng, within=W)
    assert np.allclose(S @ S.T, np.eye(4), atol=1e-12)
    assert np.allclose(S @ W.T @ W, S, atol=1e-12)          # inside span(W)


def test_enrichment_random_subspace_is_one():
    rng = np.random.default_rng(1)
    d, r = 64, 8
    fr = [cs.visible_fraction_np(rng.standard_normal(d), cs.random_orthonormal_rows(r, d, rng))
          for _ in range(3000)]
    assert abs(cs.enrichment(np.mean(fr), r, d) - 1) < 0.05


def test_principal_angles_identical_orthogonal_known():
    rng = np.random.default_rng(2)
    d = 12
    A = cs.random_orthonormal_rows(4, d, rng)
    pa = cs.principal_angles(A, A)
    assert np.allclose(pa["angles"], 0, atol=1e-7) and abs(pa["mean_cos2"] - 1) < 1e-12
    # same span, different raw basis
    pa = cs.principal_angles(A, rng.standard_normal((4, 4)) @ A, orthonormalize_inputs=True)
    assert np.allclose(pa["angles"], 0, atol=1e-7)
    E = np.eye(d)
    pa = cs.principal_angles(E[:3], E[3:6])
    assert np.allclose(pa["angles"], np.pi / 2) and pa["mean_cos2"] < 1e-24
    # known angles: span(e0, e1) vs span(cos t0 e0 + sin t0 e2, cos t1 e1 + sin t1 e3)
    t = np.array([0.3, 1.1])
    B = np.zeros((2, d))
    B[0, 0], B[0, 2] = np.cos(t[0]), np.sin(t[0])
    B[1, 1], B[1, 3] = np.cos(t[1]), np.sin(t[1])
    pa = cs.principal_angles(E[:2], B)
    assert np.allclose(pa["angles"], np.sort(t), atol=1e-12)
    assert abs(pa["mean_cos2"] - np.mean(np.cos(t) ** 2)) < 1e-12
    # tiny angle is resolved accurately (arccos would lose it)
    s = 1e-9
    B2 = np.zeros((1, d))
    B2[0, 0], B2[0, 2] = np.cos(s), np.sin(s)
    assert abs(cs.principal_angles(E[:1], B2)["angles"][0] - s) < 1e-15
    # unequal dimensions
    pa = cs.principal_angles(E[:5], E[3:6])
    assert pa["cos"].shape == (3,) and np.allclose(np.sort(pa["cos"]), [0, 1, 1])


def test_principal_angles_random_baseline():
    rng = np.random.default_rng(3)
    base = cs.principal_angles_random_baseline(6, 10, 50, n_mc=400, rng=rng)
    assert abs(base["mean_cos2"] - 10 / 50) < 1e-15
    assert abs(base["mc_mean_cos2"] - base["mean_cos2"]) < 0.01


@pytest.mark.parametrize("n,d", [(8, 40), (60, 20)])
def test_gram_trick_matches_dense(n, d):
    rng = np.random.default_rng(4)
    G = rng.standard_normal((n, d)) * np.linspace(3, 0.1, d)
    lam, Vall = cs.fisher_spectrum_from_factors(G)
    dense = np.sort(np.linalg.eigvalsh(G.T @ G))[::-1][: min(n, d)]
    assert np.allclose(lam, dense, rtol=1e-10, atol=1e-10)
    assert np.allclose(Vall @ Vall.T, np.eye(min(n, d)), atol=1e-10)
    F = G.T @ G
    assert np.allclose((Vall @ F @ Vall.T), np.diag(lam), atol=1e-8 * lam[0])
    out = cs.local_visible(G, 0.95)
    r = out["r"]
    assert out["V"].shape == (r, d)
    share = np.cumsum(lam) / lam.sum()
    assert share[r - 1] >= 0.95 - 1e-12 and (r == 1 or share[r - 2] < 0.95)
    assert set(out["ranks"]) == {0.9, 0.95, 0.99}
    assert out["ranks"][0.9] <= out["ranks"][0.95] <= out["ranks"][0.99]
    assert abs(out["pr"] - lam.sum() ** 2 / (lam ** 2).sum()) < 1e-9
    assert abs(out["trace"] - np.trace(F)) < 1e-8 * np.trace(F)


def test_gram_trick_rank_deficient_and_torch_input():
    rng = np.random.default_rng(5)
    G = rng.standard_normal((3, 30))
    G = np.vstack([G, G[0] + G[1]])                          # n = 4, rank 3
    lam, Vall = cs.fisher_spectrum_from_factors(torch.tensor(G, dtype=torch.float32))
    assert lam[-1] < 1e-4 * lam[0]
    assert np.allclose(Vall @ Vall.T, np.eye(4), atol=1e-6)


def test_pair_decomposition():
    rng = np.random.default_rng(6)
    d = 50
    E = np.eye(d)
    out = cs.pair_decomposition(E[0] + E[10], E[:3], E[2:5])
    assert out["r"] == 5 and abs(out["frac"] - 0.5) < 1e-12
    assert abs(out["enrichment"] - 0.5 / (5 / 50)) < 1e-12
    assert out["p_greater"] < 1e-3
    # random delta -> enrichment ~ 1 on average; MC mean ~ r/d
    en = [cs.pair_decomposition(rng.standard_normal(d), E[:3], E[2:5])["enrichment"] for _ in range(3000)]
    assert abs(np.mean(en) - 1) < 0.05
    o = cs.pair_decomposition(rng.standard_normal(d), E[:3], E[2:5], n_mc=2000, rng=0)
    assert abs(o["mc_mean"] - 0.1) < 0.01


def test_split_half_determinism():
    a1, b1 = cs.split_half(101, seed=7)
    a2, b2 = cs.split_half(list(range(101)), seed=7)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
    assert len(a1) == 51 and len(b1) == 50
    assert np.array_equal(np.sort(np.concatenate([a1, b1])), np.arange(101))
    a3, _ = cs.split_half(101, seed=8)
    assert not np.array_equal(a1, a3)
    groups = np.repeat(np.arange(10), 3)
    ga, gb = cs.split_half(30, seed=1, groups=groups)
    assert not set(groups[ga]) & set(groups[gb])
    assert len(set(groups[ga])) == 5
    ga2, _ = cs.split_half(30, seed=1, groups=groups)
    assert np.array_equal(ga, ga2)
    X = np.arange(20).reshape(10, 2)
    XA, XB = cs.split_half_rows(X, seed=3)
    assert len(XA) == 5 and len(XB) == 5

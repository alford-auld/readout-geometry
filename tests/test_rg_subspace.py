"""Subspace statistics and controls (spec 2.3, 2.4, 2.6, 8)."""
import numpy as np
import pytest
import torch

from readout_geometry import fisher as fz
from readout_geometry import subspace as ss


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def aniso_data(n=2000, d=20, seed=0):
    g = gen(seed)
    scales = torch.logspace(1, -1, d, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    X = (torch.randn(n, d, generator=g, dtype=torch.float64) * scales) @ Q.T + 3.0
    return X


def test_projector_properties():
    V = ss.random_subspace(5, 12, gen(), dtype=torch.float64)
    torch.testing.assert_close(V @ V.T, torch.eye(5, dtype=torch.float64))
    P = ss.projector(V)
    torch.testing.assert_close(P @ P, P)
    torch.testing.assert_close(P, P.T)
    assert abs(torch.trace(P).item() - 5) < 1e-10
    X = torch.randn(7, 12, generator=gen(1), dtype=torch.float64)
    torch.testing.assert_close(ss.keep(X, V) + ss.remove(X, V), X)
    torch.testing.assert_close(ss.keep(X, V), X @ P)
    assert ss.remove(X, V).matmul(V.T).abs().max() < 1e-12


def test_random_subspace_enrichment_averages_one():
    X = aniso_data()
    C = ss.covariance(X)
    d, r = 20, 4
    etas = [ss.enrichment(ss.captured_fraction(ss.random_subspace(r, d, gen(s)), C), r, d)
            for s in range(400)]
    assert abs(np.mean(etas) - 1) < 0.05


def test_captured_fraction_monotone_and_pca_max():
    X = aniso_data()
    C = ss.covariance(X)
    Vall = ss.random_subspace(20, 20, gen(3), dtype=torch.float64)
    rhos = [ss.captured_fraction(Vall[:r], C) for r in range(1, 21)]
    assert all(b >= a - 1e-12 for a, b in zip(rhos, rhos[1:]))
    assert abs(rhos[-1] - 1) < 1e-10
    for r in (1, 3, 8):
        Vp = ss.pca_subspace(X, r)
        Vc = ss.pca_subspace(C, r)                   # auto-detects covariance input
        rho_p = ss.captured_fraction(Vp, C)
        assert abs(rho_p - ss.captured_fraction(Vc, C)) < 1e-10
        # data-row form agrees with the covariance form
        assert abs(ss.captured_fraction_data(Vp, X) - rho_p) < 1e-10
        for s in range(30):
            assert rho_p >= ss.captured_fraction(ss.random_subspace(r, 20, gen(100 + s)), C) - 1e-12
    _, ev = ss.pca_subspace(X, 3, return_eigvals=True)
    assert abs(ev.sum().item() - torch.trace(C).item()) < 1e-8


def test_visible_rank_threshold_monotone():
    lam = torch.sort(torch.rand(50, 30, generator=gen()) ** 4, descending=True).values
    prev = None
    for t in (0.5, 0.8, 0.9, 0.95, 0.99, 1.0):
        r = fz.visible_rank(lam, t)
        assert (r >= 1).all() and (r <= 30).all()
        if prev is not None:
            assert (r >= prev).all()
        prev = r
    # cumulative share at r reaches the threshold, at r - 1 it does not
    r = fz.visible_rank(lam, 0.9)
    cum = lam.cumsum(-1) / lam.sum(-1, keepdim=True)
    ar = torch.arange(50)
    assert (cum[ar, r - 1] >= 0.9 - 1e-6).all()
    assert (cum[ar[r > 1], r[r > 1] - 2] < 0.9).all()


def test_permuted_codebook_pr_grows_with_entropy():
    """With isotropic random W and random token ids, PR tracks the entropy of p (spec E1)."""
    g = gen(7)
    V, d, K, N = 3000, 128, 64, 40
    W = torch.randn(V, d, generator=g) / d ** 0.5
    base = torch.randn(N, K, generator=g).sort(-1, descending=True).values
    Hs, PRs = [], []
    for temp in (0.15, 0.3, 0.6, 1.2, 3.0):
        p = torch.softmax(base / temp, -1)
        idx = fz.permute_codebook(torch.zeros(N, K, dtype=torch.long), V, g)
        lam = fz.spectrum(fz.a_tilde(p, W[idx])).lam
        H = -(p * p.log()).sum(-1)
        Hs.append(H.mean().item())
        PRs.append(fz.participation_ratio(lam).mean().item())
        assert (fz.participation_ratio(lam) <= H.exp() * 1.5 + 1).all()
    assert all(b > a for a, b in zip(Hs, Hs[1:]))
    assert all(b > a for a, b in zip(PRs, PRs[1:])), PRs


def test_sum_subspace_dimension_and_containment():
    d = 15
    A = ss.random_subspace(4, d, gen(1), dtype=torch.float64)
    B = ss.random_subspace(5, d, gen(2), dtype=torch.float64)
    S = ss.sum_subspace(A, B)
    assert S.shape == (9, d)
    torch.testing.assert_close(S @ S.T, torch.eye(9, dtype=torch.float64))
    P = ss.projector(S)
    torch.testing.assert_close(A @ P, A)
    torch.testing.assert_close(B @ P, B)
    # overlapping: B2 shares 2 directions with A
    B2 = ss.orthonormalize(torch.cat([A[:2], ss.random_subspace(3, d, gen(5), dtype=torch.float64)]))
    assert ss.sum_subspace(A, B2).shape[0] == 7
    assert ss.sum_subspace(A, A).shape[0] == 4


def test_variance_reduction_and_visible_fraction():
    X = aniso_data()
    C = ss.covariance(X)
    V = ss.pca_subspace(C, 3)
    assert abs(ss.variance_reduction(V, C, C)) < 1e-12
    assert abs(ss.variance_reduction(V, 0.25 * C, C) - 0.75) < 1e-12
    delta_in = V[0] * 2 + V[2]
    assert abs(ss.visible_fraction(delta_in, V) - 1) < 1e-12
    delta_out = ss.remove(torch.randn(1, 20, generator=gen(), dtype=torch.float64), V)[0]
    assert abs(ss.visible_fraction(delta_out, V)) < 1e-12
    D = torch.stack([delta_in, delta_out, torch.zeros(20, dtype=torch.float64)])
    torch.testing.assert_close(ss.visible_fraction(D, V), torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    Vb = torch.stack([V, V, V])
    torch.testing.assert_close(ss.visible_fraction(D, Vb), ss.visible_fraction(D, V))
    # phi and kappa
    assert abs(ss.contextual_visibility_ratio(V, C, C) - 1) < 1e-12
    F = torch.eye(20, dtype=torch.float64)
    assert abs(ss.fisher_weighted_variation(F, C) - 0.5 * torch.trace(C).item()) < 1e-10


def test_subspace_from_mean_fisher_matches_dense():
    g = gen(4)
    Ms = torch.randn(30, 6, 12, generator=g)
    out = ss.subspace_from_mean_fisher(Ms, threshold=0.9)
    Fbar = (Ms.double().transpose(1, 2) @ Ms.double()).mean(0)
    torch.testing.assert_close(out["F"], Fbar)
    ev = torch.linalg.eigvalsh(Fbar).flip(0)
    torch.testing.assert_close(out["lam"], ev)
    assert out["r"] == int(fz.visible_rank(ev.unsqueeze(0), 0.9)[0]) and out["n"] == 30
    assert out["V"].shape == (out["r"], 12)
    # V spans the top eigenvectors
    P = ss.projector(out["V"].double())
    top = torch.linalg.eigh(Fbar).eigenvectors.flip(1)[:, : out["r"]].T
    torch.testing.assert_close(top @ P, top, atol=1e-5, rtol=0)
    # chunked iterable gives the same
    out2 = ss.subspace_from_mean_fisher(iter(Ms.split(7)), threshold=0.9)
    torch.testing.assert_close(out2["F"], out["F"])
    assert ss.subspace_from_mean_fisher(Ms, r=3)["V"].shape == (3, 12)


def test_mismatched_indices_and_mps_inputs():
    j = ss.mismatched_indices(100, gen())
    assert (j != torch.arange(100)).all() and j.min() >= 0 and j.max() < 100
    if torch.backends.mps.is_available():
        X = aniso_data().float().to("mps")
        V = ss.pca_subspace(X, 3)
        assert isinstance(ss.captured_fraction_data(V.to("mps"), X), float)
        acc = ss.FisherAccumulator(8)
        acc.add(torch.randn(4, 3, 8).to("mps"))
        assert acc.count == 4 and acc.mean().dtype == torch.float64


def test_numpy_inputs():
    X = aniso_data().numpy()
    V = ss.pca_subspace(X, 2)
    assert 0 < ss.captured_fraction_data(V, X) <= 1
    with pytest.raises(ValueError):
        ss.mismatched_indices(1)

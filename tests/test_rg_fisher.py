"""Fisher factor A~ against the dense formula; truncation; spectra; degenerate p (spec 2.2, 2.3, 8)."""
import math

import pytest
import torch

from readout_geometry import fisher as fz
from readout_geometry.models import HeadParams

V_, D_ = 60, 8


def synth(seed=0, N=4, temp=1.0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(V_, D_, generator=g, dtype=dtype)
    logits = torch.randn(N, V_, generator=g, dtype=dtype) * 3.0 / temp
    return W, logits


def factor_full(W, logits, K):
    p = torch.softmax(logits, -1)
    top_p, idx = p.topk(K, -1)
    top_p = top_p / top_p.sum(-1, keepdim=True)
    return fz.a_tilde(top_p, W[idx]), p


def test_ata_equals_dense_full_vocab():
    W, logits = synth()
    A, p = factor_full(W, logits, K=V_)
    F = A.transpose(1, 2) @ A
    Fd = fz.fisher_dense(p, W)
    torch.testing.assert_close(F, Fd, rtol=1e-12, atol=1e-12)
    # single-vector form of the reference
    torch.testing.assert_close(fz.fisher_dense(p[0], W), Fd[0])


def test_psd_and_trace_identity():
    W, logits = synth(seed=1)
    A, p = factor_full(W, logits, K=V_)
    F = A.transpose(1, 2) @ A
    ev = torch.linalg.eigvalsh(F)
    assert ev.min() > -1e-12 * ev.max()
    wbar = p @ W
    tr_ref = (p * (W.unsqueeze(0) - wbar.unsqueeze(1)).square().sum(-1)).sum(-1)
    torch.testing.assert_close(torch.diagonal(F, dim1=1, dim2=2).sum(-1), tr_ref)
    torch.testing.assert_close(fz.trace_from_factor(A), tr_ref)


def test_rank_at_most_K_minus_1():
    W, logits = synth(seed=2)
    for K in (2, 3, 5):
        A, _ = factor_full(W, logits, K)
        ranks = torch.linalg.matrix_rank(A.transpose(1, 2) @ A, rtol=1e-10)
        assert (ranks <= K - 1).all() and (ranks == K - 1).all()


def test_topk_truncation_close_to_dense():
    W, logits = synth(seed=3, temp=0.15)            # peaked: little mass outside the top 20
    tk = fz.topk_probs(logits, 20)
    assert tk.dropped.max() < 1e-4
    A = fz.a_tilde(tk.p_top.double(), W[tk.idx])
    F = A.transpose(1, 2) @ A
    Fd = fz.fisher_dense(torch.softmax(logits, -1), W)
    rel = (F - Fd).flatten(1).norm(dim=1) / Fd.flatten(1).norm(dim=1)
    assert rel.max() < 50 * tk.dropped.max().item() + 1e-5


def test_topk_outputs():
    _, logits = synth(seed=4, dtype=torch.float32)
    tk = fz.topk_probs(logits, 10)
    p = torch.softmax(logits, -1)
    torch.testing.assert_close(tk.p_top.sum(-1), torch.ones(len(logits)))
    torch.testing.assert_close(tk.dropped, 1 - p.topk(10, -1).values.sum(-1), atol=1e-6, rtol=1e-5)
    H = -(p * p.log()).sum(-1)
    torch.testing.assert_close(tk.entropy, H)
    tk2 = fz.topk_from_logprobs(torch.log_softmax(logits, -1), 10)
    torch.testing.assert_close(tk2.p_top, tk.p_top)
    assert torch.equal(tk2.idx, tk.idx)
    assert tk.idx.dtype == torch.int64
    assert (fz.topk_probs(logits, V_).dropped == 0).all()
    # tiny dropped mass is resolved accurately (no 1 - sum cancellation)
    lg = torch.zeros(1, 100)
    lg[0, :5] = 40.0
    tk = fz.topk_probs(lg, 5)
    expected = 95 * math.exp(-40) / (5 + 95 * math.exp(-40))
    assert abs(tk.dropped.item() / expected - 1) < 1e-4


def test_one_hot_gives_zero_fisher_without_nan():
    W, _ = synth(dtype=torch.float32)
    # exactly one-hot (huge logit gap underflows the rest to 0 in fp32)
    lg = torch.zeros(3, V_)
    lg[:, 7] = 1000.0
    tk = fz.topk_probs(lg, 16)
    A = fz.a_tilde(tk.p_top, W[tk.idx])
    assert A.abs().max() == 0
    s = fz.spectrum(A)
    lam = s.lam
    for f in (fz.participation_ratio, fz.entropy_rank, fz.visible_rank, fz.trace):
        out = f(lam)
        assert torch.isfinite(out.float()).all() and (out == 0).all()
    assert not fz.valid_mask(lam).any()
    assert torch.isfinite(s.V).all() and (s.V == 0).all()       # gram: zero rows by convention
    assert torch.isfinite(fz.entropy_from_logits(lg)).all()
    # near one-hot: tiny but positive trace, summaries finite and scale-free
    lg2 = torch.zeros(3, V_)
    lg2[:, 7] = 30.0
    tk = fz.topk_probs(lg2, 16)
    A = fz.a_tilde(tk.p_top, W[tk.idx])
    lam = fz.spectrum(A).lam
    assert fz.valid_mask(lam).all()
    assert (fz.trace(lam) < 1e-9).all()
    for f in (fz.participation_ratio, fz.entropy_rank):
        out = f(lam)
        assert torch.isfinite(out).all() and (out >= 1 - 1e-4).all()
    torch.testing.assert_close(fz.participation_ratio(lam), fz.participation_ratio(lam * 1e20))


def test_spectrum_methods_agree_and_vectors_are_eigenvectors():
    g = torch.Generator().manual_seed(0)
    M = torch.randn(10, 12, 20, generator=g)
    s1 = fz.spectrum(M, method="svd")
    s2 = fz.spectrum(M, method="gram")
    assert s1.lam.shape == (10, 12) and s2.V.shape == (10, 12, 20)
    torch.testing.assert_close(s1.lam, s2.lam, rtol=1e-4, atol=1e-4)
    assert (s2.lam[:, :-1] >= s2.lam[:, 1:]).all()
    F = M.transpose(1, 2) @ M
    for s in (s1, s2):
        eye = s.V @ s.V.transpose(1, 2)
        torch.testing.assert_close(eye, torch.eye(12).expand(10, 12, 12), atol=1e-4, rtol=0)
        FV = F @ s.V.transpose(1, 2)
        torch.testing.assert_close(FV, s.V.transpose(1, 2) * s.lam.unsqueeze(1), atol=2e-3, rtol=1e-4)
    # r_max, eigvals only, single-thread path
    s3 = fz.spectrum(M, r_max=3, n_workers=1)
    assert s3.V.shape == (10, 3, 20)
    torch.testing.assert_close(s3.V.abs(), s2.V[:, :3].abs(), atol=1e-4, rtol=0)
    assert fz.spectrum(M, eigvals_only=True).V is None
    torch.testing.assert_close(fz.spectrum(M, eigvals_only=True, method="svd").lam, s1.lam)
    # K > d branch
    M2 = torch.randn(5, 30, 7, generator=g)
    s4 = fz.spectrum(M2)
    s5 = fz.spectrum(M2, method="svd")
    assert s4.lam.shape == (5, 7) and s4.V.shape == (5, 7, 7)
    torch.testing.assert_close(s4.lam, s5.lam, rtol=1e-4, atol=1e-4)


def test_spectral_summaries():
    lam = torch.tensor([[4.0, 0.0, 0.0], [1.0, 1.0, 1.0], [3.0, 1.0, 0.0]])
    torch.testing.assert_close(fz.participation_ratio(lam), torch.tensor([1.0, 3.0, 16 / 10]))
    torch.testing.assert_close(fz.entropy_rank(lam)[:2], torch.tensor([1.0, 3.0]))
    assert fz.visible_rank(lam, 0.95).tolist() == [1, 3, 2]
    assert fz.visible_rank(lam, 0.75).tolist() == [1, 3, 1]
    assert fz.visible_rank(lam, 1.0).tolist() == [1, 3, 2]
    torch.testing.assert_close(fz.trace(lam), torch.tensor([4.0, 3.0, 4.0]))


def test_permute_codebook():
    idx = torch.arange(32).repeat(50, 1)
    special = [0, 1, 2, 3, 100]
    g = torch.Generator().manual_seed(0)
    out = fz.permute_codebook(idx, 200, g, exclude_special=special)
    assert out.shape == idx.shape and out.dtype == torch.int64
    for row in out:
        assert len(set(row.tolist())) == 32
    assert not torch.isin(out, torch.tensor(special)).any()
    assert out.min() >= 0 and out.max() < 200
    out2 = fz.permute_codebook(idx, 200, torch.Generator().manual_seed(0), exclude_special=special, chunk=7)
    out3 = fz.permute_codebook(idx, 200, torch.Generator().manual_seed(0), exclude_special=special)
    assert torch.equal(out, out3)
    assert out2.shape == out.shape
    # roughly uniform over allowed ids
    big = fz.permute_codebook(torch.zeros(4000, 10, dtype=torch.long), 50, torch.Generator().manual_seed(1))
    counts = torch.bincount(big.flatten(), minlength=50).float()
    assert (counts / counts.mean() - 1).abs().max() < 0.1


def tiny_head(d=6, V=40, eps=1e-5, seed=0, dtype=torch.float32, activation="gelu"):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=dtype)  # noqa: E731
    return HeadParams(W_t=r(d, d), b_t=r(d), gamma=1 + 0.3 * r(d), beta=0.1 * r(d), ln_eps=eps,
                      W=r(V, d), b=r(V), activation=activation)


def test_fisher_factors_from_topk_and_override():
    head = tiny_head(dtype=torch.float64)
    g = torch.Generator().manual_seed(3)
    h = torch.randn(5, 6, generator=g, dtype=torch.float64)
    tk = fz.topk_probs(head.logits(h), 10)
    Mg = fz.fisher_factors_from_topk(head, h, tk.p_top.double(), tk.idx, space="g")
    Mh = fz.fisher_factors_from_topk(head, h, tk.p_top.double(), tk.idx, space="h")
    J = fz.jacobian_dense(head, h)
    Fg = Mg.transpose(1, 2) @ Mg
    torch.testing.assert_close(Mh.transpose(1, 2) @ Mh, J.transpose(1, 2) @ Fg @ J)
    perm = fz.permute_codebook(tk.idx, 40, torch.Generator().manual_seed(0))
    Mp = fz.fisher_factors_from_topk(head, h, tk.p_top.double(), perm, space="g")
    torch.testing.assert_close(Mp, fz.a_tilde(tk.p_top.double(), head.W[perm]))
    with pytest.raises(ValueError):
        fz.fisher_factors_from_topk(head, h, tk.p_top, tk.idx, space="x")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu():
    head = tiny_head(d=32, V=300, seed=5)
    h = torch.randn(16, 32, generator=torch.Generator().manual_seed(0))
    hm = head.to(device="mps")
    tk_c = fz.topk_probs(head.logits(h), 64)
    tk_m = fz.topk_probs(hm.logits(h.to("mps")), 64)
    assert torch.equal(tk_c.idx, tk_m.idx.cpu())
    Mc = fz.fisher_factors_from_topk(head, h, tk_c.p_top, tk_c.idx)
    Mm = fz.fisher_factors_from_topk(hm, h.to("mps"), tk_m.p_top, tk_m.idx)
    assert Mm.device.type == "mps"
    torch.testing.assert_close(Mm.cpu(), Mc, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(fz.spectrum(Mm).lam, fz.spectrum(Mc).lam, rtol=1e-3, atol=1e-5)

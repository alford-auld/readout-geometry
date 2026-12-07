"""Unit tests for the M1 experiment helpers (synthetic data, no model load)."""
import numpy as np
import pytest
import torch

from readout_geometry import data as D
from readout_geometry import fisher as fz
from readout_geometry import stats as S
from readout_geometry import subspace as ss
from readout_geometry.experiments import common as C
from readout_geometry.experiments import e2_context as E2
from readout_geometry.experiments import extract as X
from readout_geometry.experiments.e2_wic import FEATURES

MASK, PAD, CLS, SEP = 3, 0, 1, 2


def synth_encoded(n_sent=40, V=50, seed=0, min_len=5, max_len=14):
    """Sentences [CLS] t... [SEP] with Zipf-like token ids in 4..V-1; every 3rd token a continuation."""
    rng = np.random.default_rng(seed)
    sents = []
    p = 1.0 / np.arange(1, V - 3) ** 1.1
    p /= p.sum()
    for _ in range(n_sent):
        L = rng.integers(min_len, max_len)
        toks = 4 + rng.choice(V - 4, size=L, p=p)
        ids = np.r_[CLS, toks, SEP].astype(np.int32)
        special = np.r_[True, np.zeros(L, bool), True]
        wi = np.r_[False, (np.arange(L) % 3) != 2, False]
        widx = np.r_[-1, np.cumsum(wi[1:-1]) - 1, -1].astype(np.int32)
        sents.append(D.EncodedSentence(ids, special, wi, widx, [""] * len(ids), np.zeros((len(ids), 2), np.int32)))
    return D.Encoded(sents, mask_id=MASK, pad_id=PAD, vocab_size=V)


# --------------------------------------------------------------------------------------------
# frequency-matched permutation


def test_frequency_bins_zero_bin_and_monotone():
    counts = np.array([0, 0, 1, 1, 2, 5, 9, 20, 50, 100, 400, 1000, 0, 3])
    b = C.frequency_bins(counts, n_bins=4)
    assert (b[counts == 0] == 0).all() and (b[counts > 0] >= 1).all()
    nz = np.flatnonzero(counts > 0)
    o = nz[np.argsort(counts[nz], kind="stable")]
    assert (np.diff(b[o]) >= 0).all()                     # monotone in count
    assert (b[counts == 1] == b[2]).all()                 # ties share a bin


def test_permute_codebook_freq_respects_bins_and_specials():
    V, N, K = 400, 32, 40
    rng = np.random.default_rng(0)
    counts = np.where(rng.random(V) < 0.3, 0, rng.zipf(1.5, V).clip(max=10 ** 6))
    special = [0, 1, 2, 3]
    bins = C.frequency_bins(counts)
    idx = torch.stack([torch.randperm(V, generator=torch.Generator().manual_seed(i))[:K] for i in range(N)])
    out = C.permute_codebook_freq(idx, bins, torch.Generator().manual_seed(1), exclude_special=special)
    assert out.shape == idx.shape and out.dtype == torch.long
    assert np.array_equal(bins[out.numpy()], bins[idx.numpy()])          # same bin, slot by slot
    assert not np.isin(out.numpy(), special).any()                         # no specials
    assert all(len(set(r)) == K for r in out.tolist())                     # distinct within a row
    out2 = C.permute_codebook_freq(idx, bins, torch.Generator().manual_seed(1), exclude_special=special)
    assert torch.equal(out, out2)                                          # deterministic
    # specials in the input are replaced by non-special ids of their bin
    idx2 = idx.clone()
    idx2[:, 0] = 0
    out3 = C.permute_codebook_freq(idx2, bins, torch.Generator().manual_seed(2), exclude_special=special)
    assert not np.isin(out3.numpy(), special).any()


# --------------------------------------------------------------------------------------------
# effective rank via Gram


@pytest.mark.parametrize("K,d", [(12, 20), (30, 20)])
def test_pr_from_factor_matches_spectrum(K, d):
    M = torch.randn(5, K, d, generator=torch.Generator().manual_seed(0))
    M[0] = 0.0
    tr, pr = C.pr_from_factor(M)
    lam = fz.spectrum(M, eigvals_only=True).lam
    torch.testing.assert_close(pr, fz.participation_ratio(lam), rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(tr, fz.trace(lam), rtol=1e-4, atol=1e-5)
    assert pr[0] == 0


# --------------------------------------------------------------------------------------------
# phi and controls


def _cov_from_spectrum(d, ev, seed):
    g = torch.Generator().manual_seed(seed)
    Q = ss.random_subspace(d, d, generator=g, dtype=torch.float64)
    return Q.T @ torch.diag(torch.as_tensor(ev, dtype=torch.float64)) @ Q


@pytest.mark.parametrize("aniso", [False, True])
def test_random_subspace_phi_is_one_in_expectation(aniso):
    d, r = 60, 15
    ev_all = (np.arange(1, d + 1) ** -1.5) if aniso else np.ones(d)
    ev_S = (np.arange(1, d + 1) ** -0.7) if aniso else np.ones(d)
    C_all = _cov_from_spectrum(d, ev_all * 100, 1)
    C_S = _cov_from_spectrum(d, ev_S, 2)
    # data with covariance C_S exactly (biased): X = Z C_S^{1/2} with whitened Z
    n = 200
    Z = torch.randn(n, d, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    Z = Z - Z.mean(0)
    Lz = torch.linalg.cholesky(Z.T @ Z / n)
    Z = Z @ torch.linalg.inv(Lz).T
    ev, Q = torch.linalg.eigh(C_S)
    Xc = Z @ (Q @ torch.diag(ev.clamp_min(0).sqrt()) @ Q.T)
    torch.testing.assert_close(ss.covariance(Xc), C_S, rtol=1e-8, atol=1e-10)
    phi, rom = E2.random_phi(Xc, C_all, [r, 2 * r], 400, torch.Generator().manual_seed(4))
    assert abs(rom[0] - 1) < 0.05 and abs(rom[1] - 1) < 0.05           # ratio of mean rhos
    assert abs(phi[0] - 1) < 0.08 and abs(phi[1] - 1) < 0.05            # mean of ratios (Jensen gap small)
    # profiles agree with subspace.captured_fraction
    V = ss.random_subspace(r, d, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    assert abs(E2.profile_data(V, Xc)[-1] - ss.captured_fraction(V, C_S)) < 1e-10
    assert abs(E2.profile_cov(V, C_all)[-1] - ss.captured_fraction(V, C_all)) < 1e-10


def test_anisotropy_removal_equivalent_to_projection():
    """phi in the basis B of the complement of the top-k PCs equals phi computed in R^d with
    projected matrices P C P and the visible subspace of P F P."""
    d, k = 30, 3
    g = torch.Generator().manual_seed(0)
    X_all = torch.randn(500, d, generator=g, dtype=torch.float64) * torch.linspace(5, 0.5, d, dtype=torch.float64)
    C_all = ss.covariance(X_all)
    ev, Q = torch.linalg.eigh(C_all)
    Q = Q.flip(1).T
    B = Q[k:]
    P = B.T @ B
    top = Q[:k]
    torch.testing.assert_close(P, torch.eye(d, dtype=torch.float64) - top.T @ top)
    Xs = torch.randn(80, d, generator=g, dtype=torch.float64) @ torch.randn(d, d, generator=g, dtype=torch.float64) * 0.3
    Xc = Xs - Xs.mean(0)
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    F = A @ A.T
    vb = ss.visible_from_matrix(B @ F @ B.T, 0.95)
    Xb, C_all_b = Xc @ B.T, B @ C_all @ B.T
    r = vb["r"]
    phi_b = E2.profile_data(vb["V_all"], Xb)[r - 1] / E2.profile_cov(vb["V_all"], C_all_b)[r - 1]
    # in R^d
    vd = ss.visible_from_matrix(P @ F @ P, 0.95)
    assert vd["r"] == r
    Ud = vd["V"].double()
    torch.testing.assert_close(Ud @ top.T, torch.zeros(r, k, dtype=torch.float64), atol=1e-8, rtol=0)
    phi_d = ss.contextual_visibility_ratio(Ud, P @ ss.covariance(Xc) @ P, P @ C_all @ P)
    assert abs(phi_b - phi_d) < 1e-8
    # removed directions carry no variance in the reduced coordinates; total variance drops by the top-k share
    assert abs(torch.trace(C_all_b) - (torch.trace(C_all) - ev.flip(0)[:k].sum())) < 1e-8


def test_cyclic_derangement():
    for n in (2, 3, 17):
        s = E2.cyclic_derangement(n, np.random.default_rng(n))
        assert sorted(s.tolist()) == list(range(n)) and (s != np.arange(n)).all()


def test_sumspace_sqnorm_matches_sum_subspace():
    d = 40
    g = torch.Generator().manual_seed(0)
    V1s, V2s, Ds, ref, rr = [], [], [], [], []
    R = 12
    for i, (r1, r2) in enumerate([(5, 7), (12, 3), (4, 4), (1, 9)]):
        V1 = ss.random_subspace(r1, d, generator=g, dtype=torch.float64)
        V2 = ss.random_subspace(r2, d, generator=g, dtype=torch.float64)
        if i == 2:  # a shared direction
            V2 = ss.orthonormalize(torch.cat([V1[:1], V2[1:]]))
        Dv = torch.randn(2, d, generator=g, dtype=torch.float64)
        U = ss.sum_subspace(V1, V2)
        ref.append(((Dv @ U.T) ** 2).sum(-1))
        rr.append(U.shape[0])
        V1s.append(torch.cat([V1, torch.zeros(R - r1, d, dtype=torch.float64)]))
        V2s.append(torch.cat([V2, torch.zeros(R - V2.shape[0], d, dtype=torch.float64)]))
        Ds.append(Dv)
    sq, r12 = C.sumspace_sqnorm(torch.stack(V1s), torch.stack(V2s), torch.stack(Ds))
    torch.testing.assert_close(sq, torch.stack(ref), rtol=1e-9, atol=1e-10)
    assert r12.tolist() == rr and rr[2] == 4 + 3


# --------------------------------------------------------------------------------------------
# AUC orientation and the (grouped) bootstrap wiring


def test_weighted_auc_matches_sklearn_and_orientation():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 300)                  # WiC: 1 = same sense, 0 = different
    different = label == 0
    vis = rng.random(300) + 0.4 * different          # different-sense pairs more visible
    cos = rng.random(300) - 0.4 * different          # different-sense pairs less similar
    vis = np.round(vis, 2)                           # ties
    a_vis = C.WeightedAUC(FEATURES["vis_frac_95"] * vis, different)(None)
    a_cos = C.WeightedAUC(FEATURES["cosine"] * cos, different)(None)
    assert a_vis > 0.6 and a_cos > 0.6               # "more different" is the positive direction
    assert abs(a_vis - roc_auc_score(different, vis)) < 1e-12
    assert abs(a_cos - roc_auc_score(different, -cos)) < 1e-12
    w = rng.integers(0, 3, 300)                      # weights == replicated rows
    rep = np.repeat(np.arange(300), w)
    assert abs(C.WeightedAUC(vis, different)(w) - roc_auc_score(different[rep], vis[rep])) < 1e-12


def test_grouped_bootstrap_matches_stats():
    rng = np.random.default_rng(1)
    n = 120
    v = rng.normal(size=n)
    groups = rng.integers(0, 30, n)
    for g in (None, groups):
        ref = S.bootstrap_ci(v, np.median, n_boot=200, seed=7, groups=g)
        got = C.median_ci(v, 200, seed=7, groups=g)
        assert abs(got["estimate"] - ref.estimate) < 1e-12
        assert abs(got["lo"] - ref.lo) < 1e-12 and abs(got["hi"] - ref.hi) < 1e-12
    # AUC replicates == stats.bootstrap_distribution with an index-based AUC
    from sklearn.metrics import roc_auc_score
    y = rng.integers(0, 2, n).astype(bool)
    s = rng.normal(size=n) + y

    def fn(i):
        return roc_auc_score(y[i], s[i]) if 0 < y[i].sum() < len(i) else np.nan
    ref = S.bootstrap_distribution(fn, n, n_boot=100, seed=3, groups=groups)
    got = C.boot_replicates(C.WeightedAUC(s, y), n, 100, seed=3, groups=groups)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
    out = C.auc_ci(s, y, 100, seed=3, groups=groups)
    assert out["lo"] <= out["estimate"] <= out["hi"] and out["n_groups"] == len(np.unique(groups))


def test_h9_check():
    assert C.h9_check(-0.2, -0.15)["fails"]
    assert not C.h9_check(-0.2, -0.05)["fails"]
    assert not C.h9_check(-0.2, 0.3)["fails"]


def test_partial_spearman_removes_confounder():
    rng = np.random.default_rng(0)
    z = rng.normal(size=2000)
    x = z + 0.3 * rng.normal(size=2000)
    y = z + 0.3 * rng.normal(size=2000)
    assert C.spearman(x, y) > 0.8
    assert abs(C.partial_spearman(x, y, z)) < 0.1


# --------------------------------------------------------------------------------------------
# position sets


def test_sample_types_counts_and_thresholds():
    enc = synth_encoded(n_sent=60)
    counts = D.token_counts(enc)
    pos, types, n_s = X.sample_types(enc, counts, min_count=15, per_type=20, seed=0, exclude_ids=[4])
    assert set(types.tolist()) == set(np.flatnonzero(counts >= 15).tolist()) - {4}
    assert np.array_equal(n_s, np.minimum(counts[types], 20))
    assert np.array_equal(np.bincount(pos.orig_id, minlength=len(counts))[types], n_s)
    assert set(np.unique(pos.orig_id).tolist()) == set(types.tolist())
    # sentence-major, distinct, non-special, consistent with the corpus
    key = pos.sent_id.astype(np.int64) * 1000 + pos.pos
    assert (np.diff(key) > 0).all()
    for s, p, t, w in zip(pos.sent_id, pos.pos, pos.orig_id, pos.word_initial):
        es = enc.sentences[s]
        assert not es.special[p] and es.input_ids[p] == t and es.word_initial[p] == w
    pos2, *_ = X.sample_types(enc, counts, 15, 20, seed=0, exclude_ids=[4])
    assert np.array_equal(pos.pos, pos2.pos)                     # seeded
    _, t3, _ = X.sample_types(enc, counts, 15, 20, seed=0, max_types=3)
    assert len(t3) == 3
    with pytest.raises(ValueError):
        X.sample_types(enc, counts + 1, 15, 20, seed=0)


def test_sample_uniform_cap_and_size():
    enc = synth_encoded(n_sent=50)
    pos = X.sample_uniform(enc, n=120, cap=3, seed=0)
    assert len(pos) == 120 and np.bincount(pos.sent_id).max() <= 3
    key = pos.sent_id.astype(np.int64) * 1000 + pos.pos
    assert (np.diff(key) > 0).all()
    assert all(not enc.sentences[s].special[p] for s, p in zip(pos.sent_id, pos.pos))
    with pytest.raises(ValueError):
        X.sample_uniform(enc, n=10 ** 6, cap=1, seed=0)


@pytest.mark.parametrize("mode", ["masked", "visible", "shuffled"])
def test_jobs_match_data_iterators(mode):
    enc = synth_encoded(n_sent=12)
    pos = D.sample_positions(enc, per_sentence=3, seed=0)
    host = D.shuffled_context_plan(enc, pos, seed=0) if mode == "shuffled" else None
    jobs = X.Jobs(enc, pos, mode, host)
    got = {}
    for jb in jobs.batches(5):
        ids, am, bidx, rows, gpos = jobs.make(jb)
        for b, r, p in zip(bidx, rows, gpos):
            L = int(am[b].sum())
            got[int(r)] = (ids[b, :L].numpy(), int(p))
    assert sorted(got) == list(range(len(pos)))
    it = {"masked": D.masked_batches, "visible": D.visible_batches,
          "shuffled": lambda e, p, batch_size: D.shuffled_context_batches(e, p, batch_size=batch_size, seed=0)}[mode]
    for batch in it(enc, pos, batch_size=4):
        for i, r in enumerate(batch["row"].tolist()):
            L = int(batch["attention_mask"][i].sum())
            assert np.array_equal(got[r][0], batch["input_ids"][i, :L].numpy())
            assert got[r][1] == int(batch["pos"][i])

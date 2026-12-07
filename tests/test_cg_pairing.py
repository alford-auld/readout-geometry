import numpy as np
import pytest
import torch
from scipy.stats import ortho_group

from codebook_geometry import pairing as pg
from codebook_geometry.stats import empirical_pvalue
from codebook_geometry.subspace import random_orthonormal_rows


# --------------------------------------------------------------------------------------------
# S1.1 correspondence


def _synthetic(Vn=3000, d=24, kind="orthogonal", noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((Vn, d)) + 0.5                   # nonzero mean, to exercise centring
    if kind == "orthogonal":
        M = ortho_group.rvs(d, random_state=seed)
    elif kind == "scaled":
        M = 2.5 * ortho_group.rvs(d, random_state=seed)
    else:
        M = rng.standard_normal((d, d)) / np.sqrt(d) + np.diag(np.linspace(0.5, 2, d))
    mu_E = rng.standard_normal(d)
    E = W @ M + mu_E + noise * rng.standard_normal((Vn, d))
    return E, W, M


@pytest.mark.parametrize("method,kind", [("orthogonal", "orthogonal"), ("scaled_orthogonal", "scaled"),
                                         ("lstsq", "general"), ("lstsq", "orthogonal")])
def test_correspondence_recovers_M(method, kind):
    E, W, M = _synthetic(kind=kind)
    fit = pg.fit_correspondence(E, W, method=method, center=True, test_frac=0.2, seed=1)
    assert np.linalg.norm(fit.M - M) / np.linalg.norm(M) < 0.02
    assert fit.metrics["r2_test"] > 0.99 and fit.metrics["r2_train"] > 0.99
    assert fit.metrics["n_test"] == 600 and fit.metrics["n_train"] == 2400
    assert not set(fit.train_idx) & set(fit.test_idx)
    if method == "scaled_orthogonal":
        assert abs(fit.scale - 2.5) < 0.05


def test_correspondence_rows_subset_and_torch_input():
    E, W, M = _synthetic(kind="general")
    rows = np.zeros(len(E), bool)
    rows[:1000] = True
    fit = pg.fit_correspondence(torch.tensor(E), torch.tensor(W), rows=rows, test_frac=0.1)
    assert fit.metrics["n_train"] + fit.metrics["n_test"] == 1000
    assert fit.train_idx.max() < 1000 and fit.test_idx.max() < 1000
    assert np.linalg.norm(fit.M - M) / np.linalg.norm(M) < 0.03


def test_procrustes_on_non_orthogonal_truth_is_worse_than_lstsq():
    E, W, M = _synthetic(kind="general", noise=0.01)
    r_o = pg.fit_correspondence(E, W, method="orthogonal").metrics["r2_test"]
    r_l = pg.fit_correspondence(E, W, method="lstsq").metrics["r2_test"]
    assert r_l > 0.999 and r_o < r_l


def test_permuted_baseline_is_null():
    E, W, _ = _synthetic(kind="general")
    base = pg.permuted_baseline(E, W, n_perm=3, method="lstsq", test_frac=0.2)
    assert abs(base["r2_test_mean"]) < 0.05
    # in-sample lstsq R^2 under the null ~ d / n_train
    assert base["r2_train_mean"] < 3 * 24 / 2400
    base_o = pg.permuted_baseline(E, W, n_perm=2, method="scaled_orthogonal", test_frac=0.2)
    assert abs(base_o["r2_test_mean"]) < 0.05


def test_map_report():
    d = 10
    R = ortho_group.rvs(d, random_state=0)
    rep = pg.map_report(3.0 * np.eye(d))
    assert rep["dist_scaled_identity"] < 1e-12 and abs(rep["identity_scale"] - 3) < 1e-12
    assert rep["antisym_norm"] < 1e-12 and abs(rep["cond"] - 1) < 1e-12
    rep = pg.map_report(2.0 * R)
    assert rep["dist_scaled_orthogonal"] < 1e-12 and rep["dist_scaled_identity"] > 0.3
    assert abs(rep["dist_orthogonal"] - 0.5) < 1e-12      # ||2R - R|| / ||2R||
    A = np.random.default_rng(0).standard_normal((d, d))
    rep = pg.map_report(A - A.T)
    assert rep["sym_norm"] < 1e-12
    D = np.diag(np.arange(1.0, d + 1))
    rep = pg.map_report(D)
    assert rep["dist_diagonal"] < 1e-15 and abs(rep["cond"] - d) < 1e-9


def test_eta_to_input_matches_mixture():
    E, W, M = _synthetic(kind="general", noise=0.0)
    fit = pg.fit_correspondence(E, W, method="lstsq", test_frac=0.0)
    p = np.random.default_rng(0).dirichlet(np.ones(len(E)) * 0.1, size=4)
    eta = p @ W                                             # W_U^T p, row form
    assert np.allclose(pg.eta_to_input(eta, fit), pg.mixture_input(p, E), atol=1e-8)
    # M^{-1} would be wrong for a non-orthogonal M
    wrong = (eta - fit.mu_x) @ np.linalg.inv(fit.M).T + fit.mu_y
    assert not np.allclose(wrong, pg.mixture_input(p, E), atol=1e-3)


# --------------------------------------------------------------------------------------------
# S5 Darboux pairs


def _check_darboux(res, Omega, tol=1e-10):
    scale = max(np.linalg.norm(Omega), 1.0)
    assert np.linalg.norm(res.reconstruct() - Omega) < tol * scale
    F = np.vstack([res.U, res.V])
    assert np.allclose(F @ F.T, np.eye(F.shape[0]), atol=1e-10)
    assert np.all(res.omega >= 0) and np.all(np.diff(res.omega) <= 1e-12)


@pytest.mark.parametrize("d,k,seed", [(40, 4, 0), (64, 8, 1), (12, 8, 2)])   # last: 2k > d
def test_darboux_reconstruction_lowrank(d, k, seed):
    rng = np.random.default_rng(seed)
    Wq, Wk = rng.standard_normal((k, d)), rng.standard_normal((k, d))
    S, Omega = pg.sym_antisym(pg.bilinear_form(Wq, Wk))
    res = pg.darboux_pairs(Wq, Wk)
    _check_darboux(res, Omega)
    assert len(res.omega) <= min(k, d // 2)
    assert abs(res.norm_S - np.linalg.norm(S)) < 1e-10 * np.linalg.norm(S)
    assert abs(res.norm_Omega - np.linalg.norm(Omega)) < 1e-10 * np.linalg.norm(Omega)
    fn = pg.form_norms(Wq, Wk)
    assert abs(fn["ratio"] - np.linalg.norm(Omega) / np.linalg.norm(S)) < 1e-10
    assert abs(fn["ratio"] - res.ratio) < 1e-10
    assert abs(fn["norm_B"] - np.linalg.norm(S + Omega)) < 1e-9


def test_darboux_lowrank_agrees_with_dense_schur():
    rng = np.random.default_rng(3)
    d, k = 30, 5
    Wq, Wk = rng.standard_normal((k, d)), rng.standard_normal((k, d))
    _, Omega = pg.sym_antisym(pg.bilinear_form(Wq, Wk))
    om_d, U_d, V_d = pg.darboux_dense(Omega)
    res = pg.darboux_pairs(Wq, Wk)
    big_d = om_d[om_d > 1e-8 * om_d[0]]
    assert len(big_d) == len(res.omega) == k
    assert np.allclose(res.omega, big_d, rtol=1e-10)
    assert np.linalg.norm(pg.reconstruct_skew(om_d, U_d, V_d) - Omega) < 1e-10 * np.linalg.norm(Omega)
    # planes (not individual vectors) are identifiable for distinct omegas
    for i in range(k):
        P_lr = np.outer(res.U[i], res.U[i]) + np.outer(res.V[i], res.V[i])
        P_d = np.outer(U_d[i], U_d[i]) + np.outer(V_d[i], V_d[i])
        assert np.linalg.norm(P_lr - P_d) < 1e-8
        # orientation: u^T Omega v = +omega in both
        assert abs(res.U[i] @ Omega @ res.V[i] - res.omega[i]) < 1e-10


def test_symmetric_B_has_no_pairs():
    rng = np.random.default_rng(4)
    W = rng.standard_normal((6, 25))
    res = pg.darboux_pairs(W, W)                              # B = W^T W symmetric
    assert res.norm_Omega < 1e-12 * res.norm_S
    assert res.omega.size == 0 or res.omega.max() < 1e-12 * res.norm_S
    assert pg.form_norms(W, W)["ratio"] < 1e-7


def test_planted_pairs_recovered():
    rng = np.random.default_rng(5)
    d, m = 50, 3
    F = random_orthonormal_rows(2 * m, d, rng)
    a, b = F[:m], F[m:]
    c = np.array([5.0, 3.0, 1.0])
    # W_Q^T W_K = sum_i c_i a_i b_i^T  ->  Omega = sum (c_i/2)(a_i b_i^T - b_i a_i^T)
    Wq, Wk = c[:, None] * a, b.copy()
    Wq += 1e-6 * rng.standard_normal(Wq.shape)
    res = pg.darboux_pairs(Wq, Wk)
    assert np.allclose(res.omega, c / 2, atol=1e-4)
    _, Omega = pg.sym_antisym(pg.bilinear_form(Wq, Wk))
    for i in range(m):
        # the plane span(a_i, b_i) is recovered (u_i, v_i themselves only up to in-plane rotation)
        P_true = np.outer(a[i], a[i]) + np.outer(b[i], b[i])
        P_hat = np.outer(res.U[i], res.U[i]) + np.outer(res.V[i], res.V[i])
        assert np.linalg.norm(P_hat - P_true) < 1e-5
        # orientation: (u, v) is positively oriented like (a, b)
        assert abs(res.U[i] @ Omega @ res.V[i] - c[i] / 2) < 1e-5
        det = (res.U[i] @ a[i]) * (res.V[i] @ b[i]) - (res.U[i] @ b[i]) * (res.V[i] @ a[i])
        assert det > 1 - 1e-5


def test_split_heads_and_cross_head_angles():
    rng = np.random.default_rng(6)
    H, dkv, d = 3, 4, 32
    q = rng.standard_normal((H * dkv, d))
    kk = rng.standard_normal((H * dkv, d))
    q[dkv:2 * dkv], kk[dkv:2 * dkv] = q[:dkv], kk[:dkv]       # head 1 == head 0
    res = pg.per_head_darboux(torch.tensor(q), torch.tensor(kk), H)
    assert len(res) == H
    for h in range(H):
        _, Om = pg.sym_antisym(pg.bilinear_form(q[h * dkv:(h + 1) * dkv], kk[h * dkv:(h + 1) * dkv]))
        _check_darboux(res[h], Om)
    same = pg.head_pair_angles(res[0], res[1], m=2)
    assert np.allclose(same["angles"], 0, atol=1e-6) and abs(same["mean_cos2"] - 1) < 1e-10
    diff = pg.head_pair_angles(res[0], res[2], m=2)
    assert diff["mean_cos2"] < 0.6 and abs(diff["random_mean_cos2"] - 4 / 32) < 1e-15
    C = pg.head_consistency_matrix(res, m=2)
    assert C.shape == (3, 3) and abs(C[0, 1] - 1) < 1e-10 and np.allclose(C, C.T)
    with pytest.raises(ValueError):
        pg.split_heads(q, 5)


# --------------------------------------------------------------------------------------------
# straddle


def test_straddle_planted_and_rotation_invariance():
    d, r = 40, 6
    E = np.eye(d)
    vis = E[:r]
    u, v = E[0], E[r + 3]                                     # fully visible / fully invisible
    sc = pg.straddle_scores(u, v, vis)
    assert sc["score"][0] == pytest.approx(1) and sc["raw_score"][0] == pytest.approx(1)
    assert sc["straddle"][0] and sc["raw_straddle"][0]
    # rotate within the plane: raw (per-vector) statistic collapses, plane statistic does not
    u2, v2 = (u + v) / np.sqrt(2), (v - u) / np.sqrt(2)
    sc2 = pg.straddle_scores(u2, v2, vis)
    assert sc2["raw_score"][0] == pytest.approx(0, abs=1e-12) and not sc2["raw_straddle"][0]
    assert sc2["score"][0] == pytest.approx(1) and sc2["straddle"][0]
    # both visible / both invisible: no straddle
    assert not pg.straddle_scores(E[0], E[1], vis)["straddle"][0]
    assert not pg.straddle_scores(E[r], E[r + 1], vis)["straddle"][0]
    assert pg.straddle_scores(E[0], E[1], vis)["score"][0] == pytest.approx(0)


def test_straddle_random_baseline_means():
    rng = np.random.default_rng(7)
    d, r, m = 60, 12, 4
    vis = random_orthonormal_rows(r, d, rng)
    base = pg.straddle_baseline(vis, m, n_draws=3000, rng=rng)
    U, V = pg.random_orthonormal_pairs(m, d, rng)
    assert np.allclose(np.vstack([U, V]) @ np.vstack([U, V]).T, np.eye(2 * m), atol=1e-12)
    # E a = r/d and E(lam1 + lam2) = 2 r/d
    assert abs(base["mean_lam1"].mean() + base["mean_lam2"].mean() - 2 * r / d) < 0.01
    assert base["frac_straddle"].mean() < 0.1
    # planted straddling pairs beat the baseline
    E = np.eye(d)
    vis_e = E[:r]
    U_p, V_p = E[:m], E[r:r + m]
    obs = pg.straddle_summary(pg.straddle_scores(U_p, V_p, vis_e), weights=np.arange(m, 0, -1))
    assert obs["frac_straddle"] == 1.0
    base_e = pg.straddle_baseline(vis_e, m, n_draws=500, rng=1, weights=np.arange(m, 0, -1))
    assert empirical_pvalue(obs["mean_score"], base_e["mean_score"]) < 0.01


def test_straddle_in_span_baseline():
    rng = np.random.default_rng(8)
    d, k = 40, 4
    Wq, Wk = rng.standard_normal((k, d)), rng.standard_normal((k, d))
    res = pg.darboux_pairs(Wq, Wk)
    vis = res.basis[:3]                                       # visible subspace inside the head span
    base = pg.straddle_baseline(vis, 2, n_draws=500, rng=2, within=res.basis)
    # pairs inside the 2k-dim span see the 3-dim subspace with E a = 3 / (2k)
    assert abs((base["mean_lam1"] + base["mean_lam2"]).mean() / 2 - 3 / (2 * k)) < 0.03
    U, V = pg.random_orthonormal_pairs(2, d, rng, within=res.basis)
    assert np.allclose(np.vstack([U, V]) @ res.basis.T @ res.basis, np.vstack([U, V]), atol=1e-12)

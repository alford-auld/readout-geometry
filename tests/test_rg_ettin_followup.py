"""Tests for the Ettin follow-up analyses: local paired H3 (e2_pairs), binned tables, trace H2,
the shuffled-context diagnostics and the M1 recheck comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from readout_geometry import fisher as fz
from readout_geometry import subspace as ss
from readout_geometry.experiments import e2_pairs as P
from readout_geometry.experiments import followup as F
from readout_geometry.experiments import followup_tables as T
from readout_geometry.run_followup import compare_e2_summaries


def _rand_psd(n, d, rank, gen):
    M = torch.randn(n, rank, d, generator=gen, dtype=torch.float64)
    return M.mT @ M


def test_eigh_desc_reconstructs():
    g = torch.Generator().manual_seed(0)
    F_ = _rand_psd(5, 12, 7, g)
    lam, V = P.eigh_desc(F_, n_workers=2)
    assert (lam[:, :-1] >= lam[:, 1:] - 1e-12).all()
    rec = V.double().mT @ torch.diag_embed(lam) @ V.double()
    assert torch.allclose(rec, F_, atol=1e-4 * F_.abs().max())


def test_sum_span_fraction_matches_explicit_projector():
    g = torch.Generator().manual_seed(1)
    d = 10
    V1 = torch.stack([ss.random_subspace(4, d, generator=g) for _ in range(3)])
    V2 = torch.stack([ss.random_subspace(4, d, generator=g) for _ in range(3)])
    r1, r2 = torch.tensor([4, 2, 3]), torch.tensor([3, 4, 1])
    A, B = P.padded_subspaces(V1, r1, 4), P.padded_subspaces(V2, r2, 4)
    D = torch.randn(3, d, generator=g)
    v, k = P.sum_span_fraction(A, B, D)
    for n in range(3):
        U = ss.orthonormalize(torch.cat([V1[n, :r1[n]], V2[n, :r2[n]]]).double())
        assert k[n] == U.shape[0] == min(d, int(r1[n] + r2[n]))
        x = D[n].double()
        assert v[n] == pytest.approx(float((U @ x).square().sum() / x.square().sum()), rel=1e-8)


def test_sum_span_shared_direction_counts_once():
    d = 6
    e = torch.eye(d)
    V1 = e[[0, 1]].unsqueeze(0)
    V2 = e[[1, 2]].unsqueeze(0)
    D = torch.ones(1, d)
    v, k = P.sum_span_fraction(V1, V2, D)
    assert k[0] == 3 and v[0] == pytest.approx(3 / 6)


def test_quad_ratio_matches_dense():
    g = torch.Generator().manual_seed(2)
    F_ = _rand_psd(4, 8, 5, g)
    lam, V = P.eigh_desc(F_, n_workers=1)
    D = torch.randn(4, 8, generator=g, dtype=torch.float64)
    q, tr = P.quad_ratio(lam, V, D.float())
    ref = torch.einsum("nd,nde,ne->n", D, F_, D) / D.square().sum(-1)
    assert np.allclose(q, ref.numpy(), rtol=1e-4)
    assert np.allclose(tr, torch.diagonal(F_, dim1=-2, dim2=-1).sum(-1).numpy(), rtol=1e-8)


def test_random_subspace_expectation_is_k_over_d():
    g = torch.Generator().manual_seed(3)
    d, k = 20, 5
    x = torch.randn(d, generator=g, dtype=torch.float64)
    vals = [float((ss.random_subspace(k, d, generator=g, dtype=torch.float64) @ x).square().sum() / x.square().sum())
            for _ in range(4000)]
    assert np.mean(vals) == pytest.approx(k / d, rel=0.03)


def test_pair_layout_partners():
    nt, m = 5, 8
    L = P.pair_layout(nt, m)
    P_ = m // 2
    assert len(L["i"]) == nt * P_
    rows_type = lambda r: r // m  # noqa: E731
    rows_half = lambda r: (r % m) // (m // 2)  # noqa: E731
    # own pairs: same type and half, disjoint
    assert (rows_type(L["i"]) == rows_type(L["j"])).all() and (rows_half(L["i"]) == rows_half(L["j"])).all()
    assert len(np.unique(np.r_[L["i"], L["j"]])) == 2 * len(L["i"])
    # other-half partner: same type, other half
    oi = L["i"][L["oh"]]
    assert (rows_type(oi) == rows_type(L["i"])).all() and (rows_half(oi) != rows_half(L["i"])).all()
    # mismatched partner: another type, same half; reference partner: a third type
    mi = L["i"][L["mis"]]
    assert (rows_type(mi) != rows_type(L["i"])).all() and (rows_half(mi) == rows_half(L["i"])).all()
    assert (rows_type(L["rj"]) != rows_type(L["ri"])).all() and (rows_type(L["rj"]) != rows_type(mi)).all()
    with pytest.raises(ValueError):
        P.pair_layout(2, 8)
    with pytest.raises(ValueError):
        P.pair_layout(3, 6)


def test_choose_rows_and_blocks_deterministic():
    groups = [np.arange(0, 100), np.arange(100, 180), np.arange(180, 400)]
    tids = np.array([7, 11, 13])
    a = P.choose_rows(groups, tids, 16, seed=0)
    b = P.choose_rows(groups[::-1], tids[::-1], 16, seed=0)[::-1]
    assert np.array_equal(a, b)                      # depends on the type id only, not on the order
    for k, g in enumerate(groups):
        assert np.isin(a[k], g).all() and len(np.unique(a[k])) == 16
    bl = P.blocks_of(50, 24, seed=0)
    assert sorted(np.concatenate(bl).tolist()) == list(range(50)) and min(len(x) for x in bl) >= 3


def test_ratio_of_medians_ci():
    a = np.array([2.0, 4.0, 6.0])
    b = np.array([1.0, 2.0, 3.0])
    r = P.ratio_of_medians_ci(a, b, 200, seed=0)
    assert r["estimate"] == pytest.approx(2.0) and r["lo"] == pytest.approx(2.0) and r["hi"] == pytest.approx(2.0)


def test_summarise_one_on_synthetic_pairs():
    rng = np.random.default_rng(0)
    n, d = 40, 10
    pairs = pd.DataFrame({"type_idx": np.repeat(np.arange(4), 10), "H_i": rng.random(n), "H_j": rng.random(n),
                          "skl": rng.random(n), "tf_own": 2.0, "tf_oh": 1.0, "tf_mis": 1.0})
    ref = pd.DataFrame({"type_idx": np.repeat(np.arange(4), 10), "H_i": rng.random(n), "H_j": rng.random(n),
                        "skl": rng.random(n), "tf": 1.0})
    for s in ("90", "95", "99"):
        for nm in ("own", "oh", "mis"):
            pairs[f"k_{nm}_{s}"] = 5
            pairs[f"v_{nm}_{s}"] = 1.0 if nm == "own" else 0.5
        ref[f"k_{s}"], ref[f"v_{s}"] = 5, 0.5
    pos = pd.DataFrame({"type_idx": 0, "H": rng.random(8), "trF": 1.0, "r_90": 3, "r_95": 4, "r_99": 5})
    out = P.summarise_one(pairs, ref, pos, d, 100, 0, ("t", "c"))
    t = out["thresholds"]["95"]
    assert t["e_own"]["estimate"] == pytest.approx(2.0) and t["e_oh"]["estimate"] == pytest.approx(1.0)
    assert t["local_phi"]["estimate"] == pytest.approx(2.0)
    assert out["threshold_free"]["local_phi_tf"]["estimate"] == pytest.approx(2.0)


def test_bin_index_fixed_edges():
    x = np.array([0.0, 0.05, 0.1, 0.99, 5.5, 100.0, np.nan, -1.0])
    b = F.bin_index(x, F.H_EDGES)
    assert b.tolist() == [0, 0, 1, 2, 7, 8, -1, -1]
    assert F.bin_labels(F.H_EDGES)[0] == "[0, 0.1)" and F.bin_labels(F.H_EDGES)[-1] == "[6, inf)"


def test_trace_h2_and_closed_form_trace():
    # tr F_g = sum_v p_v |w_v|^2 - |sum_v p_v w_v|^2, the quantity whose ratio to a control is D's statistic
    g = torch.Generator().manual_seed(4)
    W = torch.randn(30, 6, generator=g)
    p = torch.softmax(torch.randn(3, 30, generator=g), -1)
    Fg = fz.ExactFisher(W, k_head=8, v_chunk=7).fg(p)
    closed = (p * W.square().sum(-1)).sum(-1) - (p @ W).square().sum(-1)
    assert torch.allclose(torch.diagonal(Fg, dim1=-2, dim2=-1).sum(-1), closed, rtol=1e-4)
    df = pd.DataFrame({"sent_id": [0, 0, 1, 2], "tr_h": [1.0, 2.0, 3.0, 0.0], "tr_g": 1.0,
                       "tr_perm_h": [2.0, 2.0, 3.0, 1.0], "tr_pf_h": 1.0, "tr_perm_g": 1.0, "tr_pf_g": 1.0})
    r = T.trace_h2(df, 50, 0, ("x",))
    assert r["h/perm"]["n"] == 3 and r["h/perm"]["n_excluded_invalid"] == 1
    assert r["h/perm"]["estimate"] == pytest.approx(0.0)
    assert r["g/pf"]["estimate"] == 0.0


def test_e1_and_pairs_binned_shapes():
    df = pd.DataFrame({"entropy": [0.05, 0.3, 2.5, 7.0], "tr_h": [1, 1, 1, 0], "pr_h": [2.0, 3.0, 4.0, 0.0],
                       "pr_perm_h": [1.0, 3.0, 2.0, 1.0], "pr_pf_h": 2.0, "r95_h": [5, 6, 7, 0]})
    rows = T.e1_binned(df)
    assert [r["n"] for r in rows] == [1, 1, 0, 0, 1, 0, 0, 0, 0]
    assert rows[0]["log_pr_perm"] == pytest.approx(np.log(2.0))
    pairs = pd.DataFrame({"H_i": [0.0, 3.0], "H_j": [0.0, 3.0], "tf_own": 2.0, "tf_oh": 1.0, "tf_mis": 1.0,
                          **{f"{a}_{n}_95": [1.0, 1.0] if a == "v" else [5, 5] for a in ("v", "k") for n in ("own", "oh", "mis")}})
    ref = pd.DataFrame({"H_i": [0.0], "H_j": [0.0], "v_95": [0.5], "k_95": [5], "tf": [1.0]})
    rb = T.pairs_binned(pairs, ref, 10)
    assert rb[0]["n_pairs"] == 1 and rb[0]["local_phi"] == pytest.approx(2.0) and rb[0]["local_phi_tf"] == pytest.approx(2.0)


def test_within_sentence_plan_same_flag_other_slot():
    from readout_geometry import data as D
    sents = []
    for L in (6, 5):
        wi = np.array([False] + [True, False, True, False, True][: L - 2] + [False])
        sp = np.zeros(L, dtype=bool)
        sp[0] = sp[-1] = True
        sents.append(D.EncodedSentence(np.arange(L, dtype=np.int32), sp, wi, np.arange(L, dtype=np.int32),
                                       [""] * L, np.zeros((L, 2), dtype=np.int32)))
    enc = D.Encoded(sents, 99, 0, 100)
    pos = D.Positions(np.array([0, 0, 1]), np.array([1, 2, 1]), np.array([1, 2, 1]), np.array([True, False, True]))
    out = F.within_sentence_plan(enc, pos, seed=0, min_pos=1)
    for r in range(3):
        s = enc.sentences[pos.sent_id[r]]
        assert out[r] != pos.pos[r] and not s.special[out[r]]
        assert s.word_initial[out[r]] == pos.word_initial[r]


def test_compare_e2_summaries():
    a = {"per": {"trained/masked": {"thresholds": {"95": {"phi": {"estimate": 1.1, "lo": 1.0}}}}, "init/masked": {"x": 1}}}
    b = {"per": {"trained/masked": {"thresholds": {"95": {"phi": {"estimate": 1.1, "lo": 1.05}}}}}}
    r = compare_e2_summaries(a, b)
    assert r["n_compared"] == 2 and r["max_abs_dev"] == pytest.approx(0.05)
    assert r["key"]["masked/95/phi"] == {"m1": 1.1, "recheck": 1.1}

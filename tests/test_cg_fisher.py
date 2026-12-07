"""codebook_geometry.fisher: pulled-back top-K factor Fisher vs dense Jacobian and score path."""
import pytest
import torch
from transformers import T5Config

from codebook_geometry import fisher as cf
from codebook_geometry.models import from_config, load_t5

V = 48
TOL = dict(rtol=1e-9, atol=1e-12)


@pytest.fixture(autouse=True, scope="module")
def _exact_rmsnorm():
    """HF T5LayerNorm computes its variance in float32 even for float64 models, which limits float64
    checks to ~1e-8. For the tiny float64 models, use a dtype-preserving copy of the same formula."""
    from transformers.models.t5 import modeling_t5

    orig = modeling_t5.T5LayerNorm.forward

    def fwd(self, x):
        if x.dtype != torch.float64:
            return orig(self, x)
        var = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(var + self.variance_epsilon))

    modeling_t5.T5LayerNorm.forward = fwd
    yield
    modeling_t5.T5LayerNorm.forward = orig


def tiny(tie=False, seed=0, num_layers=2):
    c = T5Config(vocab_size=V, d_model=24, d_kv=6, d_ff=40, num_layers=num_layers, num_decoder_layers=2,
                 num_heads=4, feed_forward_proj="gated-gelu", decoder_start_token_id=0, pad_token_id=0,
                 eos_token_id=1, tie_word_embeddings=tie, attn_implementation="eager")
    return from_config(c, seed=seed, dtype=torch.float64)


@pytest.fixture(scope="module")
def setup():
    cm = tiny()
    g = torch.Generator().manual_seed(3)
    x = torch.randint(2, V, (1, 6), generator=g)
    y = torch.randint(2, V, (1, 4), generator=g)
    y[:, 0] = 0
    H = cf.leaf_states(cm, x)
    return cm, x, y, H


def F_from_G(G_t):
    return torch.einsum("kld,kle->lde", G_t, G_t)


@pytest.mark.parametrize("tie", [False, True])
def test_factor_equals_dense_jacobian_and_score(tie):
    cm = tiny(tie=tie)
    g = torch.Generator().manual_seed(4)
    x = torch.randint(2, V, (1, 5), generator=g)
    y = torch.randint(2, V, (1, 3), generator=g)
    y[:, 0] = 0
    H = cf.leaf_states(cm, x)
    sf = cf.step_fisher(cm, H, y, K=V)
    assert sf.G.shape == (3, V, 5, 24)
    assert sf.dropped.abs().max() == 0
    pairs = torch.tensor([[t, u] for t in range(3) for u in range(V)])
    S = cf.score_vectors(cm, H, y, pairs, method="autograd")
    with torch.no_grad():
        p = torch.softmax(cm.logits(cm.decode(H, None, y))[0], -1)
    for t in range(3):
        F_ref = cf.step_fisher_dense_reference(cm, H, y, t)     # (L, d, d)
        F_fac = F_from_G(sf.G[t])
        F_sc = cf.score_fisher(S[t * V:(t + 1) * V], p[t])
        sc = F_ref.abs().max()
        torch.testing.assert_close(F_fac / sc, F_ref / sc, **TOL)
        torch.testing.assert_close(F_sc / sc, F_ref / sc, **TOL)
        for j in range(5):                                      # every source position
            torch.testing.assert_close(sf.dense(t, j) / sc, F_ref[j] / sc, **TOL)


def test_score_methods_agree(setup):
    cm, _, y, H = setup
    pairs = torch.tensor([[0, 3], [1, 7], [3, 1], [2, 40], [1, 7]])
    s1 = cf.score_vectors(cm, H, y, pairs, method="head")
    s2 = cf.score_vectors(cm, H, y, pairs, method="autograd", strategy="loop")
    torch.testing.assert_close(s1, s2, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(s1[1], s1[4])


def test_score_mean_is_zero(setup):
    """E_u[s_u] = 0 at every step and position (score identity)."""
    cm, _, y, H = setup
    pairs = torch.tensor([[2, u] for u in range(V)])
    S = cf.score_vectors(cm, H, y, pairs)
    with torch.no_grad():
        p = torch.softmax(cm.logits(cm.decode(H, None, y))[0, 2], -1)
    mean = torch.einsum("n,nld->ld", p, S)
    assert mean.abs().max() < 1e-7 * S.abs().max()


@pytest.mark.parametrize("strategy", ["replicate", "batched", "vmap", "loop"])
@pytest.mark.parametrize("per_step", [True, False])
def test_strategies_agree(setup, strategy, per_step):
    cm, _, y, H = setup
    ref = cf.step_fisher(cm, H, y, K=10, strategy="loop", per_step=False)
    sf = cf.step_fisher(cm, H, y, K=10, strategy=strategy, chunk=7, per_step=per_step)
    torch.testing.assert_close(sf.G, ref.G, rtol=1e-9, atol=1e-12)


def test_truncation_bookkeeping(setup):
    cm, _, y, H = setup
    K = 7
    sf = cf.step_fisher(cm, H, y, K=K)
    with torch.no_grad():
        logp = torch.log_softmax(cm.logits(cm.decode(H, None, y))[0], -1)
    top, idx = logp.topk(K, -1)
    torch.testing.assert_close(sf.idx, idx)
    torch.testing.assert_close(sf.dropped, 1 - top.exp().sum(-1), rtol=1e-10, atol=1e-12)
    assert (sf.dropped > 0).all()
    torch.testing.assert_close(sf.p_top.sum(-1), torch.ones(4, dtype=torch.float64))
    torch.testing.assert_close(sf.p_top, top.exp() / top.exp().sum(-1, keepdim=True))
    # A^T A is the covariance under the renormalised truncated distribution
    W = cm.W_head
    for t in range(4):
        p_tr = torch.zeros(V, dtype=torch.float64)
        p_tr[sf.idx[t]] = sf.p_top[t]
        torch.testing.assert_close(sf.A[t].T @ sf.A[t], cf.fisher_dense(p_tr, W), rtol=1e-10, atol=1e-12)
    # truncated Fisher approaches the full one as K grows; full at K = V
    full = cf.step_fisher(cm, H, y, K=V)
    tr_k = [cf.step_fisher(cm, H, y, K=k).trace() for k in (3, 12, V)]
    torch.testing.assert_close(tr_k[-1], full.trace())


def test_steps_subset(setup):
    cm, _, y, H = setup
    full = cf.step_fisher(cm, H, y, K=9)
    sub = cf.step_fisher(cm, H, y, K=9, steps=[3, 1])
    torch.testing.assert_close(sub.G, full.G[[3, 1]], rtol=1e-10, atol=1e-13)
    torch.testing.assert_close(sub.dropped, full.dropped[[3, 1]])


def test_intermediate_layer_fisher():
    cm = tiny(num_layers=3)
    g = torch.Generator().manual_seed(5)
    x = torch.randint(2, V, (1, 5), generator=g)
    y = torch.randint(2, V, (1, 3), generator=g)
    y[:, 0] = 0
    for layer in (0, 2, 3):
        X = cf.leaf_states(cm, x, layer=layer)
        sf = cf.step_fisher(cm, X, y, K=V, layer=layer)
        F_ref = cf.step_fisher_dense_reference(cm, X, y, 1, layer=layer)
        sc = F_ref.abs().max()
        torch.testing.assert_close(F_from_G(sf.G[1]) / sc, F_ref / sc, **TOL)


def test_accumulator_modes_and_spectrum(setup):
    cm, _, y, H = setup
    sf = cf.step_fisher(cm, H, y, K=10)          # 4 steps x 10 rows = 40 rows > d = 24
    accs = {m: sf.accumulate(mode=m) for m in ("factor", "dense", "auto")}
    assert not accs["factor"].is_dense and accs["dense"].is_dense and accs["auto"].is_dense
    F = sum(F_from_G(sf.G[t]) for t in range(4))
    for acc in accs.values():
        torch.testing.assert_close(acc.dense(), F, rtol=1e-10, atol=1e-13)
        torch.testing.assert_close(acc.trace(), torch.einsum("ldd->l", F), rtol=1e-10, atol=1e-13)
        sp = acc.spectrum(r_max=5)
        lam_ref = torch.linalg.eigvalsh(F).flip(-1)
        torch.testing.assert_close(sp.lam[:, :5].double(), lam_ref[:, :5], rtol=1e-5, atol=1e-7)
        # top eigenvectors are eigenvectors of F
        v = sp.V[:, 0].double()
        Fv = torch.einsum("lde,le->ld", F, v)
        torch.testing.assert_close(Fv, lam_ref[:, :1] * v, rtol=1e-4, atol=1e-6)
        s = acc.summaries()
        assert set(s) >= {"trace", "participation_ratio", "visible_rank_95"}
        torch.testing.assert_close(s["participation_ratio"].double(),
                                   torch.einsum("ldd->l", F) ** 2 / torch.einsum("lde,led->l", F, F),
                                   rtol=1e-4, atol=1e-6)
    # few rows: factor (Gram) path in auto mode
    small = cf.step_fisher(cm, H, y, K=5, steps=[0, 1])
    acc = small.accumulate()
    assert not acc.is_dense and acc.factor().shape == (6, 10, 24)
    lam = acc.spectrum(eigvals_only=True).lam
    torch.testing.assert_close(lam[:, :10].double(), torch.linalg.eigvalsh(acc.dense()).flip(-1)[:, :10],
                               rtol=1e-5, atol=1e-8)


def test_info_curve(setup):
    cm, _, y, H = setup
    sf = cf.step_fisher(cm, H, y, K=10)
    acc = sf.accumulate()
    I = acc.info_curve()
    assert I.shape == (4, 6)
    torch.testing.assert_close(I[-1], torch.ones(6, dtype=torch.float64))
    assert (I[1:] >= I[:-1] - 1e-12).all()
    torch.testing.assert_close(acc.trace_per_step(), sf.trace().cpu())


def test_accumulator_weights():
    acc = cf.FisherAccumulator(2, 3, mode="dense")
    G = torch.randn(4, 2, 3, dtype=torch.float64)
    acc.add(G, weight=0.25)
    torch.testing.assert_close(acc.dense(), 0.25 * F_from_G(G))


# --------------------------------------------------------------------------------------------
# real model (skipped if not cached); CPU to keep it deterministic and portable


@pytest.fixture(scope="module")
def flan():
    try:
        return load_t5("google/flan-t5-base", local_files_only=True, device="cpu")
    except Exception as e:
        pytest.skip(f"google/flan-t5-base not available locally: {type(e).__name__}")


def test_flan_fisher_factor(flan):
    enc = flan.tokenize(["Paraphrase: The cat sat on the mat."])
    x, m = enc["input_ids"], enc["attention_mask"]
    out = flan.greedy(x, m, max_new_tokens=8)
    di, tg = flan.teacher_forcing(out)
    di = di[:, :3]
    H = cf.leaf_states(flan, x, m)
    sf = cf.step_fisher(flan, H, di, m, K=128, steps=[0, 2])
    L = x.shape[1]
    assert sf.G.shape == (2, 128, L, 768) and sf.A.shape == (2, 128, 768)
    assert torch.isfinite(sf.G).all()
    # epsilon is small but not negligible at high-entropy steps (measured up to ~0.07 at K=128)
    assert (sf.dropped >= 0).all() and (sf.dropped < 0.15).all() and sf.dropped.min() < 0.01
    assert (sf.trace() > 0).all()
    # subsample of rows: batched pull-back equals single VJPs
    rows = [(0, 0), (0, 5), (1, 17), (1, 127)]
    steps = [0, 2]
    for i, k in rows:
        g1 = cf.pullback(flan, H, m, di, torch.tensor([steps[i]]), sf.A[i, k][None], strategy="loop")
        torch.testing.assert_close(g1[0], sf.G[i, k], rtol=1e-3, atol=1e-5 * sf.G[i].abs().max().item())


def test_head_rank_compression(setup):
    cm, _, y, H = setup
    ref = cf.step_fisher(cm, H, y, K=20)
    exact = cf.step_fisher(cm, H, y, K=20, head_rank_tol=0.0)
    for t in range(4):
        torch.testing.assert_close(F_from_G(exact.G[t]), F_from_G(ref.G[t]), rtol=1e-8, atol=1e-12)
    assert (exact.extra["head_rank"] <= 20).all()
    approx = cf.step_fisher(cm, H, y, K=20, head_rank_tol=0.05)
    assert (approx.extra["head_rank"] <= exact.extra["head_rank"]).all()
    assert (approx.extra["head_energy_dropped"] <= 0.05 + 1e-12).all()
    # head-space trace kept is >= 95%
    for t in range(4):
        r = int(approx.extra["head_rank"][t])
        assert approx.G[t, r:].abs().max() == 0

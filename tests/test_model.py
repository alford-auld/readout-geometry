"""Model-level tests on tiny configs: identity init of B, constraint at init and far from init,
padding invariance, attention window, mask context, v1 separability, gradients, frozen hbar,
determinism."""
import numpy as np
import pytest
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from phase_encoder.config import MASK_ID, PAD_ID, ModelConfig
from phase_encoder.model import (BlockB, PhaseSpaceEncoder, score_v1, score_v1_direct)
from phase_encoder.state import State

V, N, L = 100, 16, 12
SHEARS = ["wide", "mode", "ancilla"]
COV = ["exact", "hutchinson", "diag"]


def tiny(**kw):
    base = dict(vocab_size=V, n_modes=N, n_blocks=2, n_heads=4, head_dim=8, hidden_mult=4,
                film_rank=4, max_len=32, n_ancilla=8, n_probes=2)
    base.update(kw)
    return ModelConfig(**base)


def make_model(seed=0, **kw):
    mx.random.seed(seed)
    m = PhaseSpaceEncoder(tiny(**kw))
    mx.eval(m.parameters())
    return m


def perturb(model, scale=0.5, seed=1):
    """Add N(0, scale^2) to every trainable parameter (B blocks become far from identity)."""
    rng = np.random.default_rng(seed)
    flat = tree_flatten(model.trainable_parameters())
    new = [(k, v + mx.array(rng.normal(size=v.shape).astype(np.float32) * scale)) for k, v in flat]
    model.update(tree_unflatten(new))
    mx.eval(model.parameters())
    return model


def batch(seed=0, B=3, L=L, mask_frac=0.3, pad_tail=(0, 2, 5)):
    rng = np.random.default_rng(seed)
    ids = rng.integers(5, V, size=(B, L))
    ids[rng.uniform(size=(B, L)) < mask_frac] = MASK_ID
    pm = np.ones((B, L), dtype=bool)
    for b, p in enumerate(pad_tail[:B]):
        if p:
            pm[b, -p:] = False
    ids[~pm] = PAD_ID
    return mx.array(ids.astype(np.int32)), mx.array(pm)


def random_state(rng, shape, hbar=1.0):
    sb = np.exp(rng.normal(size=shape)) * hbar / 2
    c = rng.normal(size=shape) * 0.3 * hbar
    sa = (hbar ** 2 / 4 * (1 + np.exp(rng.normal(size=shape))) + c * c) / sb
    a, b = rng.normal(size=shape), rng.normal(size=shape)
    return State(*(mx.array(x.astype(np.float32)) for x in (a, b, sa, c, sb)))


def to_np(state):
    return [np.array(x) for x in state]


# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shear", SHEARS)
@pytest.mark.parametrize("cov_mode", COV)
def test_block_b_identity_at_init(shear, cov_mode):
    mx.random.seed(0)
    blk = BlockB(tiny(shear=shear))
    rng = np.random.default_rng(0)
    st = random_state(rng, (2, 5, N))
    ctx = mx.array(rng.normal(size=(2, 5, 2 * N)).astype(np.float32))
    out, r = blk(st, ctx, mx.array(1.0), cov_mode, 2)
    assert float(mx.max(mx.abs(r))) == 0.0
    for x, y in zip(to_np(out), to_np(st)):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shear", SHEARS)
@pytest.mark.parametrize("cov_mode", COV)
@pytest.mark.parametrize("zero_c", [False, True])
def test_no_violations_init_and_perturbed(shear, cov_mode, zero_c):
    model = make_model(shear=shear, zero_c=zero_c, cov_mode=cov_mode)
    ids, pm = batch()
    key = mx.random.key(3)
    for stage in ("init", "perturbed"):
        st, aux = model.forward(ids, pm, key=key)
        assert int(aux["violations_embed"]) == 0
        assert int(mx.sum(aux["violations"])) == 0, (stage, np.array(aux["violations"]))
        for x in st:
            assert np.all(np.isfinite(np.array(x)))
        if zero_c:
            assert float(mx.max(mx.abs(st.c))) == 0.0
        if stage == "init":
            assert float(mx.max(aux["abs_r"])) == 0.0
            model = perturb(model, 0.5)
    # B is far from identity after the perturbation
    assert float(mx.min(aux["abs_r"])) > 0.1
    if not zero_c:
        assert float(mx.min(aux["abs_c"])) > 1e-2


@pytest.mark.parametrize("shear", SHEARS)
@pytest.mark.parametrize("cov_mode", COV)
@pytest.mark.parametrize("score", ["v0", "v1", "v2"])
def test_padding_invariance(shear, cov_mode, score):
    model = perturb(make_model(shear=shear, score=score, cov_mode=cov_mode), 0.3)
    ids, pm = batch(pad_tail=(0, 2, 5))
    extra = 7
    ids2 = mx.concatenate([ids, mx.full((ids.shape[0], extra), PAD_ID, dtype=ids.dtype)], 1)
    pm2 = mx.concatenate([pm, mx.zeros((pm.shape[0], extra), dtype=mx.bool_)], 1)
    key = mx.random.key(7)
    s1, s2 = model.encode(ids, pm, key=key), model.encode(ids2, pm2, key=key)
    m = np.array(pm)
    for x, y in zip(to_np(s1), to_np(s2)):
        np.testing.assert_allclose(x[m], y[:, :L][m], rtol=1e-4, atol=1e-4)
    k1 = model.sentence_from_state(s1, pm)
    k2 = model.sentence_from_state(s2, pm2)
    for x, y in zip(k1, k2):
        np.testing.assert_allclose(np.array(x), np.array(y), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("score", ["v0", "v1", "v2"])
def test_window_zero_isolates_positions(score):
    model = perturb(make_model(score=score, cov_mode="exact"), 0.3)
    ids, pm = batch(pad_tail=(0, 0, 0))
    j = 4
    ids2 = np.array(ids)
    ids2[:, j] = np.where(ids2[:, j] == MASK_ID, 7, MASK_ID)
    s1 = model.encode(ids, pm, attn_window=0)
    s2 = model.encode(mx.array(ids2), pm, attn_window=0)
    others = np.arange(L) != j
    for x, y in zip(to_np(s1), to_np(s2)):
        np.testing.assert_array_equal(x[:, others], y[:, others])
        assert np.abs(x[:, j] - y[:, j]).max() > 0
    # with a window of 1 the neighbors do change
    s3 = model.encode(ids, pm, attn_window=1)
    s4 = model.encode(mx.array(ids2), pm, attn_window=1)
    assert np.abs(np.array(s3.b)[:, j + 1] - np.array(s4.b)[:, j + 1]).max() > 1e-6


@pytest.mark.parametrize("perturbed", [False, True])
def test_mask_reads_context(perturbed):
    model = make_model(cov_mode="exact")
    if perturbed:
        perturb(model, 0.3)
    ids, pm = batch(mask_frac=0.0, pad_tail=(0, 0, 0))
    ids = np.array(ids)
    ids[:, 5] = MASK_ID
    ids2 = ids.copy()
    ids2[:, 4] = (ids2[:, 4] + 13 - 5) % (V - 5) + 5
    ids2[:, 6] = (ids2[:, 6] + 29 - 5) % (V - 5) + 5
    s1 = model.encode(mx.array(ids), pm)
    s2 = model.encode(mx.array(ids2), pm)
    lp1 = np.array(model.log_probs(s1))[:, 5]
    lp2 = np.array(model.log_probs(s2))[:, 5]
    assert np.abs(np.array(s1.b)[:, 5] - np.array(s2.b)[:, 5]).max() > 1e-4
    if perturbed:
        # At init c = 0 and B = identity, so context reaches the form (and the readout) only
        # through the back-action on sa; once B creates correlations, a and p(v) move too.
        assert np.abs(np.array(s1.a)[:, 5] - np.array(s2.a)[:, 5]).max() > 1e-4
        assert np.abs(lp1 - lp2).max() > 1e-4


def test_v1_separable_matches_direct():
    rng = np.random.default_rng(0)
    q = mx.array(rng.normal(size=(2, 3, 9, 8)).astype(np.float32))
    k = mx.array(rng.normal(size=(2, 3, 9, 8)).astype(np.float32))
    sk = mx.array(np.exp(rng.normal(size=(2, 3, 9, 8))).astype(np.float32))
    np.testing.assert_allclose(np.array(score_v1(q, k, sk)), np.array(score_v1_direct(q, k, sk)),
                               rtol=1e-4, atol=1e-4)


def dummy_loss(model, ids, pm, targets, key):
    st = model.encode(ids, pm, key=key)
    lp = model.log_probs(st)
    nll = -mx.take_along_axis(lp, targets[..., None], -1)[..., 0]
    tok = mx.sum(nll * pm) / mx.sum(pm)
    mu, S = model.sentence_from_state(st, pm)
    st2 = model.encode(ids, pm, key=key)
    mu2, S2 = model.sentence_from_state(st2, pm)
    kern = model.log_kernel(mu, S, mu2 + 0.1, S2)
    sent = -mx.mean(mx.diag(kern) - mx.logsumexp(kern, axis=1))
    rec = -mx.take_along_axis(model.rec_log_probs(mu, ids.shape[1]), targets[..., None], -1)
    return tok + 0.1 * sent + 0.1 * mx.sum(rec[..., 0] * pm) / mx.sum(pm)


# Parameters whose gradient is exactly zero at init, by construction: with gamma0 = 0 and
# U = 0 the potentials vanish, so K and beta0 do not enter the output, and FiLM's W only enters
# through U = 0 (as in LoRA). In the ancilla block Q_anc ... Q_anc^T cancels while the shears
# in between are the identity, so A_anc is also flat at init. All move once gamma/U do.
ZERO_AT_INIT = ("A_anc", "K_kick", "K_drift", "k_kick", "k_drift", "beta0", ".W.weight", ".W.bias")


@pytest.mark.parametrize("shear", SHEARS)
def test_gradients(shear):
    model = make_model(shear=shear, cov_mode="hutchinson")
    ids, pm = batch()
    targets = mx.array(np.random.default_rng(5).integers(5, V, size=ids.shape).astype(np.int32))
    vg = nn.value_and_grad(model, dummy_loss)
    key = mx.random.key(0)
    for stage in ("init", "perturbed"):
        loss, g = vg(model, ids, pm, targets, key)
        assert np.isfinite(float(loss))
        zero = []
        for k, v in tree_flatten(g):
            v = np.array(v)
            assert np.all(np.isfinite(v)), k
            if np.abs(v).max() == 0:
                zero.append(k)
        if stage == "init":
            unexpected = [k for k in zero if not any(s in k for s in ZERO_AT_INIT)]
            assert not unexpected, unexpected
            assert any("K_kick" in k or "k_kick" in k for k in zero)
        else:
            assert not zero, zero
        perturb(model, 0.3)


def test_frozen_hbar():
    model = make_model(learn_hbar=False, log_hbar_init=float(np.log(1e-3)))
    names = [k for k, _ in tree_flatten(model.trainable_parameters())]
    assert not any("log_hbar" in k for k in names)
    assert abs(float(model.hbar) - 1e-3) < 1e-9
    ids, pm = batch()
    targets = mx.array(np.random.default_rng(5).integers(5, V, size=ids.shape).astype(np.int32))
    loss, g = nn.value_and_grad(model, dummy_loss)(model, ids, pm, targets, mx.random.key(0))
    assert not any("log_hbar" in k for k, _ in tree_flatten(g))
    opt = optim.AdamW(learning_rate=1e-1, weight_decay=0.1)
    before = float(model.encoder.embedding.log_hbar)
    opt.update(model, g)
    mx.eval(model.parameters())
    assert float(model.encoder.embedding.log_hbar) == before
    # and a learnable hbar does move
    m2 = make_model()
    loss, g = nn.value_and_grad(m2, dummy_loss)(m2, ids, pm, targets, mx.random.key(0))
    assert float(mx.abs(g["encoder"]["embedding"]["log_hbar"])) > 0


def test_frozen_hbar_tiny_still_valid():
    model = perturb(make_model(learn_hbar=False, log_hbar_init=float(np.log(1e-3)),
                               cov_mode="exact"), 0.3)
    _, aux = model.forward(*batch())
    assert int(mx.sum(aux["violations"])) == 0


def test_determinism_fixed_key():
    model = perturb(make_model(cov_mode="hutchinson"), 0.3)
    ids, pm = batch()
    s1 = model.encode(ids, pm, key=mx.random.key(11))
    mx.random.seed(123)                                        # global RNG must not matter
    s2 = model.encode(ids, pm, key=mx.random.key(11))
    s3 = model.encode(ids, pm, key=mx.random.key(12))
    for x, y in zip(to_np(s1), to_np(s2)):
        np.testing.assert_array_equal(x, y)
    assert np.abs(np.array(s1.sb) - np.array(s3.sb)).max() > 0   # probes do matter


def test_aux_contents():
    model = make_model()
    _, aux = model.forward(*batch(), key=mx.random.key(0))
    for k in ("violations", "viol_A", "viol_B", "lam", "abs_r", "sa", "sb", "abs_c"):
        assert aux[k].shape == (2,), k


def test_checkpoint_matches():
    ids, pm = batch()
    targets = mx.array(np.random.default_rng(5).integers(5, V, size=ids.shape).astype(np.int32))
    res = []
    for ckpt in (False, True):
        mx.random.seed(0)
        model = PhaseSpaceEncoder(tiny(cov_mode="hutchinson"), checkpoint=ckpt)
        perturb(model, 0.3)
        loss, g = nn.value_and_grad(model, dummy_loss)(model, ids, pm, targets, mx.random.key(0))
        _, aux = model.forward(ids, pm, key=mx.random.key(0))
        res.append((float(loss), dict(tree_flatten(g)), aux))
    assert abs(res[0][0] - res[1][0]) < 1e-5
    for k, v in res[0][1].items():
        np.testing.assert_allclose(np.array(v), np.array(res[1][1][k]), rtol=1e-4, atol=1e-5)
    for k in res[0][2]:
        np.testing.assert_allclose(np.array(res[0][2][k]), np.array(res[1][2][k]), rtol=1e-5)


def test_log_probs_at():
    model = make_model()
    ids, pm = batch()
    st = model.encode(ids, pm, key=mx.random.key(0))
    full = np.array(model.log_probs(st)).reshape(-1, V)
    idx = mx.array([0, 5, 17, 30])
    np.testing.assert_allclose(np.array(model.log_probs_at(st, idx)), full[np.array(idx)],
                               rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Phase rotation (cfg.phase_rot)
# ---------------------------------------------------------------------------

ROTS = ["mode", "ctx"]


def test_phase_rot_none_unchanged():
    """phase_rot="none" adds no parameters, consumes no RNG and adds no aux entries."""
    m0 = make_model()
    m1 = make_model(phase_rot="none")
    p0, p1 = dict(tree_flatten(m0.parameters())), dict(tree_flatten(m1.parameters()))
    assert p0.keys() == p1.keys()
    assert not any("theta" in k for k in p0)
    for k in p0:
        np.testing.assert_array_equal(np.array(p0[k]), np.array(p1[k]))
    _, aux = m1.forward(*batch(), key=mx.random.key(0))
    assert "abs_theta" not in aux
    with pytest.raises(ValueError):
        BlockB(tiny(phase_rot="nope"))


@pytest.mark.parametrize("rot", ROTS)
def test_phase_rot_params(rot):
    m = make_model(phase_rot=rot)
    keys = [k for k, _ in tree_flatten(m.trainable_parameters()) if "theta" in k]
    want = {f"encoder.blocks_b.{i}.theta0" for i in range(2)}
    if rot == "ctx":
        want |= {f"encoder.blocks_b.{i}.W_theta.{p}" for i in range(2) for p in ("weight", "bias")}
    assert set(keys) == want
    # apart from the rotation, the parameter tree is that of the "none" model
    p0 = {k for k, _ in tree_flatten(make_model().parameters())}
    p1 = {k for k, _ in tree_flatten(m.parameters())}
    assert p1 - p0 == want and p0 <= p1


@pytest.mark.parametrize("shear", SHEARS)
@pytest.mark.parametrize("rot", ROTS)
@pytest.mark.parametrize("zero_c", [False, True])
def test_block_b_rot_identity_at_init(shear, rot, zero_c):
    rng = np.random.default_rng(0)
    st = random_state(rng, (2, 5, N))
    ctx = mx.array(rng.normal(size=(2, 5, 2 * N)).astype(np.float32))
    outs = []
    for r in ("none", rot):
        mx.random.seed(0)
        blk = BlockB(tiny(shear=shear, phase_rot=r, zero_c=zero_c))
        outs.append(to_np(blk(st, ctx, mx.array(1.0), "exact", 2)[0]))
        if r == rot:
            assert float(mx.max(mx.abs(blk.rot_theta(ctx)))) == 0.0
    for x, y in zip(*outs):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("shear", SHEARS)
@pytest.mark.parametrize("rot", ROTS)
@pytest.mark.parametrize("zero_c", [False, True])
def test_rot_no_violations_perturbed(shear, rot, zero_c):
    model = make_model(shear=shear, phase_rot=rot, zero_c=zero_c, cov_mode="hutchinson")
    ids, pm = batch()
    key = mx.random.key(3)
    _, aux = model.forward(ids, pm, key=key)
    assert float(mx.max(aux["abs_theta"])) == 0.0
    perturb(model, 1.0)
    st, aux = model.forward(ids, pm, key=key)
    assert int(mx.sum(aux["violations"])) == 0, np.array(aux["violations"])
    for x in st:
        assert np.all(np.isfinite(np.array(x)))
    if zero_c:
        assert float(mx.max(mx.abs(st.c))) == 0.0
    assert float(mx.min(aux["abs_theta"])) > 0.1
    assert aux["abs_theta"].shape == (2,)


@pytest.mark.parametrize("shear", SHEARS)
@pytest.mark.parametrize("rot", ROTS)
def test_rot_padding_invariance(shear, rot):
    model = perturb(make_model(shear=shear, phase_rot=rot, cov_mode="hutchinson"), 0.3)
    ids, pm = batch(pad_tail=(0, 2, 5))
    extra = 7
    ids2 = mx.concatenate([ids, mx.full((ids.shape[0], extra), PAD_ID, dtype=ids.dtype)], 1)
    pm2 = mx.concatenate([pm, mx.zeros((pm.shape[0], extra), dtype=mx.bool_)], 1)
    key = mx.random.key(7)
    s1, s2 = model.encode(ids, pm, key=key), model.encode(ids2, pm2, key=key)
    m = np.array(pm)
    for x, y in zip(to_np(s1), to_np(s2)):
        np.testing.assert_allclose(x[m], y[:, :L][m], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shear", SHEARS)
@pytest.mark.parametrize("rot", ROTS)
def test_rot_gradients_nonzero_at_init(shear, rot):
    """The rotation must be learnable from its identity initialization."""
    model = make_model(shear=shear, phase_rot=rot, cov_mode="hutchinson")
    ids, pm = batch()
    targets = mx.array(np.random.default_rng(5).integers(5, V, size=ids.shape).astype(np.int32))
    _, g = nn.value_and_grad(model, dummy_loss)(model, ids, pm, targets, mx.random.key(0))
    g = dict(tree_flatten(g))
    names = ["theta0"] + (["W_theta.weight", "W_theta.bias"] if rot == "ctx" else [])
    for i in range(2):
        for nm in names:
            v = np.array(g[f"encoder.blocks_b.{i}.{nm}"])
            assert np.all(np.isfinite(v)), nm
            assert np.abs(v).max() > 1e-6, (i, nm, np.abs(v).max())


def test_rot_checkpoint_matches():
    ids, pm = batch()
    targets = mx.array(np.random.default_rng(5).integers(5, V, size=ids.shape).astype(np.int32))
    res = []
    for ckpt in (False, True):
        mx.random.seed(0)
        model = PhaseSpaceEncoder(tiny(cov_mode="hutchinson", phase_rot="ctx"), checkpoint=ckpt)
        perturb(model, 0.3)
        loss, g = nn.value_and_grad(model, dummy_loss)(model, ids, pm, targets, mx.random.key(0))
        res.append((float(loss), dict(tree_flatten(g))))
    assert abs(res[0][0] - res[1][0]) < 1e-5
    for k, v in res[0][1].items():
        np.testing.assert_allclose(np.array(v), np.array(res[1][1][k]), rtol=1e-4, atol=1e-5)

"""Chain rule for Fisher information on a toy T5 (spec 2.2, 'Accumulation over an output sequence').

Sequence-level Fisher about h_j, enumerated exactly over all y in V^T,
    F_seq = sum_y p(y) g_y g_y^T,   g_y = grad_{h_j} log p(y) = sum_t s_t(y_t | y_<t),
equals sum_t E_{y_<t}[F^{(t)}(y_<t)] with the expectation over prefixes also enumerated exactly.
"""
import itertools

import pytest
import torch
from transformers import T5Config

from codebook_geometry import fisher as cf
from codebook_geometry.models import from_config

V, T, L, D = 5, 3, 3, 8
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


@pytest.fixture(scope="module")
def toy():
    c = T5Config(vocab_size=V, d_model=D, d_kv=4, d_ff=16, num_layers=2, num_decoder_layers=2, num_heads=2,
                 feed_forward_proj="gated-gelu", decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
                 tie_word_embeddings=False, attn_implementation="eager", initializer_factor=1.0)
    cm = from_config(c, seed=11, dtype=torch.float64)
    x = torch.tensor([[2, 4, 3]])
    H = cf.leaf_states(cm, x)
    return cm, H


def dec_ids(prefix):
    return torch.tensor([[0, *prefix]], dtype=torch.long)


def log_prob_seq(cm, H, y):
    with torch.no_grad():
        logp = torch.log_softmax(cm.logits(cm.decode(H, None, dec_ids(y[:-1])))[0], -1)
    return sum(logp[t, y[t]] for t in range(len(y)))


def test_chain_rule_exact(toy):
    cm, H = toy
    # sequence-level Fisher by enumeration of all V^T outputs
    F_seq = torch.zeros(L, D, D, dtype=torch.float64)
    total_p = 0.0
    for y in itertools.product(range(V), repeat=T):
        p_y = log_prob_seq(cm, H, y).exp()
        pairs = torch.tensor([[t, y[t]] for t in range(T)])
        S = cf.score_vectors(cm, H, dec_ids(y[:-1]), pairs, method="autograd")   # (T, L, D)
        g = S.sum(0)
        F_seq += p_y * torch.einsum("ld,le->lde", g, g)
        total_p += float(p_y)
    assert total_p == pytest.approx(1.0, abs=1e-12)

    # chain rule: sum over steps of the per-step Fisher, expectation over prefixes enumerated exactly
    acc = cf.FisherAccumulator(L, D, mode="dense")
    for t in range(T):
        for prefix in itertools.product(range(V), repeat=t):
            w = float(log_prob_seq(cm, H, prefix).exp()) if t else 1.0
            sf = cf.step_fisher(cm, H, dec_ids(prefix), K=V, steps=[t])
            assert float(sf.dropped[0]) == 0.0
            acc.add(sf.G[0], weight=w)
    F_chain = acc.dense()
    sc = F_seq.abs().max()
    torch.testing.assert_close(F_chain / sc, F_seq / sc, **TOL)


def test_teacher_forced_accumulation_single_prefix(toy):
    """The accumulator over one teacher-forced prefix equals sum_t F^{(t)}(y_<t) built step by step
    (separate prefix-truncated calls and the exact score path)."""
    cm, H = toy
    y = (3, 1, 4)
    sf = cf.step_fisher(cm, H, dec_ids(y[:-1]), K=V)
    acc = sf.accumulate()
    expected = torch.zeros(L, D, D, dtype=torch.float64)
    for t in range(T):
        part = cf.step_fisher(cm, H, dec_ids(y[:t]), K=V, steps=[t])
        expected += torch.einsum("kld,kle->lde", part.G[0], part.G[0])
        # score path at the same prefix
        with torch.no_grad():
            p = torch.softmax(cm.logits(cm.decode(H, None, dec_ids(y[:t])))[0, t], -1)
        S = cf.score_vectors(cm, H, dec_ids(y[:t]), torch.tensor([[t, u] for u in range(V)]))
        F_sc = cf.score_fisher(S, p)
        sc = F_sc.abs().max()
        F_t = torch.einsum("kld,kle->lde", sf.G[t], sf.G[t])
        torch.testing.assert_close(F_t / sc, F_sc / sc, **TOL)
    torch.testing.assert_close(acc.dense(), expected, rtol=1e-9, atol=1e-12)
    I = acc.info_curve()
    torch.testing.assert_close(I[-1], torch.ones(L, dtype=torch.float64))

"""Closed-form A J (spec 2.2) against autograd, on real BERT positions and on tiny synthetic heads."""
import pytest
import torch

from readout_geometry import fisher as fz
from readout_geometry.models import HeadParams

SENTS = ["The cat sat on the [MASK] next to the door.",
         "Paris is the capital of France and a very [MASK] city."]


@pytest.fixture(scope="module")
def bert():
    from readout_geometry.models import load_mlm
    try:
        rm = load_mlm("bert-base-uncased", device="cpu", local_files_only=True)
    except OSError:
        pytest.skip("bert-base-uncased not in HF cache")
    enc = rm.encode(SENTS)
    h = rm.hidden(**enc)
    sel = [(0, 0), (0, 6), (0, 3), (1, 10), (1, 4), (1, 12)]   # CLS, [MASK], ordinary tokens
    return rm, torch.stack([h[i, j] for i, j in sel])


def autograd_jac(head, h):
    return torch.stack([torch.autograd.functional.jacobian(head.head_g, h[i]) for i in range(len(h))])


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_bert_pullback_fp64(bert):
    rm, h = bert
    head64 = rm.head.to(dtype=torch.float64)
    h64 = h.double()
    J = autograd_jac(head64, h64)
    g = torch.Generator().manual_seed(0)
    A = torch.randn(len(h), 48, rm.d, generator=g, dtype=torch.float64)
    AJ = fz.pullback(A, head64, h64)
    err = rel(AJ, A @ J)
    print(f"BERT fp64: rel err A J vs autograd = {err:.2e}")
    assert err < 1e-12
    torch.testing.assert_close(fz.jacobian_dense(head64, h64), J, rtol=1e-11, atol=1e-11)


def test_bert_pullback_fp32(bert):
    rm, h = bert
    J64 = autograd_jac(rm.head.to(dtype=torch.float64), h.double())
    # real factor from the model's own top-K
    tk = fz.topk_probs(rm.logits(h), 64)
    A = fz.a_tilde(tk.p_top, rm.W[tk.idx])
    AJ = fz.pullback(A, rm, h)                                # fp32 path through ReadoutModel
    assert AJ.dtype == torch.float32
    err = rel(AJ.double(), A.double() @ J64)
    print(f"BERT fp32: rel err A J vs fp64 autograd = {err:.2e}")
    assert err < 1e-5
    # fisher_factors(space='h') is the same thing
    out = fz.fisher_factors(rm, h, K=64, space="h")
    torch.testing.assert_close(out["M"], AJ)
    torch.testing.assert_close(out["trace"], fz.trace_from_factor(AJ))


def synth_head(eps, d=6, V=30, seed=0, activation="gelu", small_var=True):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    scale = 0.05 if small_var else 1.0      # small activations -> var(x) comparable to eps
    return HeadParams(W_t=scale * r(d, d), b_t=scale * r(d), gamma=1 + 0.3 * r(d), beta=0.1 * r(d),
                      ln_eps=eps, W=r(V, d), b=r(V), activation=activation)


@pytest.mark.parametrize("activation", ["gelu", "gelu_new"])
def test_synthetic_large_eps(activation):
    head = synth_head(eps=0.5, activation=activation)
    h = torch.randn(4, 6, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    x = head.act(head.head_u(h))
    assert (x.var(-1, unbiased=False) < 0.5).all()       # eps dominates the LN denominator
    J = autograd_jac(head, h)
    A = torch.randn(4, 9, 6, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    err = rel(fz.pullback(A, head, h), A @ J)
    assert err < 1e-12
    # the eps = 0 formula would be badly wrong here: proves eps is actually handled
    from dataclasses import replace
    wrong = fz.pullback(A, replace(head, ln_eps=0.0), h)
    assert rel(wrong, A @ J) > 0.1


@pytest.mark.parametrize("activation", ["gelu", "gelu_new", "gelu_pytorch_tanh", "gelu_fast"])
def test_gelu_grad_matches_autograd(activation):
    head = synth_head(eps=1e-12, activation=activation)
    u = torch.linspace(-6, 6, 241, dtype=torch.float64, requires_grad=True)
    (gr,) = torch.autograd.grad(head.act(u).sum(), u)
    torch.testing.assert_close(head.gelu_grad(u.detach()), gr, rtol=1e-12, atol=1e-12)


def test_head_activation_is_exact_gelu(bert):
    rm, _ = bert
    from transformers.activations import ACT2FN
    act_hf = rm.model.cls.predictions.transform.transform_act_fn
    u = torch.linspace(-5, 5, 101)
    torch.testing.assert_close(rm.act(u), act_hf(u), rtol=0, atol=0)
    assert rm.activation == "gelu"
    assert type(act_hf) is type(ACT2FN["gelu"])


def test_unknown_activation_rejected():
    with pytest.raises(NotImplementedError):
        synth_head(eps=1e-5, activation="relu")

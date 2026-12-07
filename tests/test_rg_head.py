"""Split head == HF head; g recovered from logits; random-init control (spec 2.1, 2.6, 8)."""
import types

import pytest
import torch

from readout_geometry.models import _extract_head, load_mlm

SENTS = ["The cat sat on the [MASK] next to the door.",
         "Paris is the capital of France and a very [MASK] city.",
         "Quantum chromodynamics describes the strong interaction between quarks and gluons."]


def _load(name="bert-base-uncased", **kw):
    try:
        return load_mlm(name, device="cpu", local_files_only=True, **kw)
    except OSError:
        pytest.skip(f"{name} not in HF cache")


@pytest.fixture(scope="module")
def bert():
    rm = _load()
    enc = rm.encode(SENTS)
    return rm, enc, rm.hidden(**enc)


def test_split_head_equals_hf(bert):
    rm, enc, h = bert
    assert h.shape == (3, enc["input_ids"].shape[1], 768) and h.dtype == torch.float32
    ref = rm.hf_logits(**enc)
    diff = (rm.logits(h) - ref).abs().max().item()
    print(f"split vs HF logits: max abs diff = {diff:.2e} (max |logit| {ref.abs().max():.1f})")
    assert diff < 1e-3
    g = rm.head_g(h)
    torch.testing.assert_close(rm.logits_from_g(g), rm.logits(h))
    u = rm.head_u(h)
    tr = rm.model.cls.predictions.transform
    torch.testing.assert_close(u, tr.dense(h), rtol=0, atol=0)
    torch.testing.assert_close(g, tr(h), rtol=1e-5, atol=1e-5)
    assert rm.W.shape == (rm.vocab_size, rm.d) == (30522, 768)
    assert rm.b.shape == (30522,) and rm.W_t.shape == (768, 768)
    assert rm.ln_eps == 1e-12


def test_g_recovered_from_logits(bert):
    rm, _, h = bert
    g = rm.head_g(h.reshape(-1, rm.d)).double()
    logits = rm.logits(h.reshape(-1, rm.d)).double()
    W, b = rm.W.double(), rm.b.double()
    # from logits: least squares on W
    g_hat = torch.linalg.lstsq(W, (logits - b).T).solution.T
    r1 = ((g_hat - g).norm() / g.norm()).item()
    # from log-probs (logits up to an unknown per-position constant): least squares on [W, 1]
    logp = torch.log_softmax(logits, -1)
    Wc = torch.cat([W, torch.ones(W.shape[0], 1, dtype=W.dtype)], 1)
    sol = torch.linalg.lstsq(Wc, (logp - b).T).solution.T
    r2 = ((sol[:, :-1] - g).norm() / g.norm()).item()
    print(f"g recovery rel residual: from logits {r1:.2e}, from log-probs {r2:.2e}")
    assert torch.linalg.matrix_rank(W).item() == rm.d
    assert r1 < 1e-5 and r2 < 1e-5


def test_random_init_control(bert):
    rm, enc, h = bert
    r0 = _load(random_init=True, seed=0)
    r0b = _load(random_init=True, seed=0)
    r1 = _load(random_init=True, seed=1)
    assert r0.random_init and r0.tokenizer.vocab_size == rm.tokenizer.vocab_size
    assert torch.equal(r0.W, r0b.W) and torch.equal(r0.W_t, r0b.W_t)
    torch.testing.assert_close(r0.hidden(**enc), r0b.hidden(**enc), rtol=0, atol=0)
    assert not torch.equal(r0.W, r1.W)
    assert (r0.W - rm.W).abs().mean() > 1e-3
    assert not torch.allclose(r0.hidden(**enc), h)
    m = r0.model
    assert m.cls.predictions.decoder.weight is m.bert.embeddings.word_embeddings.weight
    torch.testing.assert_close(r0.W, m.bert.embeddings.word_embeddings.weight, rtol=0, atol=0)
    # global RNG untouched by the seeded construction
    torch.manual_seed(123)
    a = torch.rand(3)
    torch.manual_seed(123)
    _ = _load(random_init=True, seed=7)
    assert torch.equal(torch.rand(3), a)
    # split head still matches the HF forward for the random model
    torch.testing.assert_close(r0.logits(r0.hidden(**enc)), r0.hf_logits(**enc), rtol=1e-4, atol=1e-4)


def test_pretrained_embeddings_tied(bert):
    rm, _, _ = bert
    m = rm.model
    assert m.cls.predictions.decoder.weight is m.bert.embeddings.word_embeddings.weight


def test_unknown_architecture_raises():
    fake = types.SimpleNamespace(config=types.SimpleNamespace(model_type="gpt2"))
    with pytest.raises(NotImplementedError, match="gpt2"):
        _extract_head(fake)


def test_roberta_adapter_on_cached_distilroberta():
    """Exercises the RoBERTa code path with distilroberta-base if it is already cached."""
    rm = _load("distilroberta-base")
    assert rm.model.config.model_type == "roberta"
    enc = rm.encode(["The cat sat on the <mask> next to the door."])
    h = rm.hidden(**enc)
    diff = (rm.logits(h) - rm.hf_logits(**enc)).abs().max().item()
    assert diff < 1e-3
    assert rm.activation == "gelu" and rm.vocab_size == 50265


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu(bert):
    rm, enc, h = bert
    rmm = load_mlm("bert-base-uncased", device="mps", local_files_only=True)
    hm = rmm.hidden(**enc)
    assert hm.device.type == "mps"
    torch.testing.assert_close(hm.cpu(), h, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(rmm.logits(hm).cpu(), rm.logits(h), rtol=1e-3, atol=2e-3)

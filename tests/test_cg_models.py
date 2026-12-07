"""codebook_geometry.models: HF-exact encode/decode/head on tiny configs, untied check, layer path."""
import pytest
import torch
from transformers import T5Config

from codebook_geometry.models import CodebookModel, from_config, load_t5


def tiny_config(tie: bool, vocab: int = 50, **kw) -> T5Config:
    base = dict(vocab_size=vocab, d_model=16, d_kv=4, d_ff=32, num_layers=2, num_decoder_layers=2,
                num_heads=4, feed_forward_proj="gated-gelu", decoder_start_token_id=0, pad_token_id=0,
                eos_token_id=1, tie_word_embeddings=tie, attn_implementation="eager")
    base.update(kw)
    return T5Config(**base)


def inputs(vocab=50, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(2, vocab, (2, 7), generator=g)
    m = torch.ones_like(x)
    m[1, 5:] = 0
    y = torch.randint(2, vocab, (2, 5), generator=g)
    y[:, 0] = 0
    return x, m, y


@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_logits_match_hf(tie, dtype):
    cm = from_config(tiny_config(tie), seed=0, dtype=dtype)
    x, m, y = inputs()
    ref = cm.hf_logits(x, m, y)
    out = cm.logits(cm.decode(cm.encode(x, m), m, y))
    assert out.dtype == dtype
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_untied_check():
    cu = from_config(tiny_config(False), seed=0)
    assert cu.untied and cu.head_scale == 1.0
    assert cu.untied_info["same_tensor"] is False and cu.untied_info["equal_values"] is False
    assert not torch.equal(cu.E, cu.W_U)
    ct = from_config(tiny_config(True), seed=0)
    assert not ct.untied
    assert ct.untied_info["same_tensor"] is True
    assert ct.head_scale == pytest.approx(16 ** -0.5)
    torch.testing.assert_close(ct.W_head, ct.W_U * 16 ** -0.5)
    with pytest.raises(ValueError):
        from_config(tiny_config(True), seed=0, require_untied=True)
    from_config(tiny_config(False), seed=0, require_untied=True)   # no raise


def test_untied_check_flags_tied_values_in_distinct_tensors():
    cm = from_config(tiny_config(False), seed=0)
    cm.model.lm_head.weight = torch.nn.Parameter(cm.E.detach().clone(), requires_grad=False)
    cm2 = CodebookModel(cm.model)
    assert not cm2.untied and cm2.untied_info["equal_values"] and not cm2.untied_info["same_tensor"]


def test_random_init_is_seeded_and_restores_rng():
    torch.manual_seed(123)
    a = torch.rand(1)
    torch.manual_seed(123)
    c1 = from_config(tiny_config(False), seed=5)
    b = torch.rand(1)
    assert torch.equal(a, b)
    c2 = from_config(tiny_config(False), seed=5)
    assert torch.equal(c1.W_U, c2.W_U) and torch.equal(c1.E, c2.E)


@pytest.mark.parametrize("tie", [False, True])
def test_intermediate_layer_path(tie):
    cm = from_config(tiny_config(tie, num_layers=3), seed=0, dtype=torch.float64)
    x, m, y = inputs()
    ref = cm.hf_logits(x, m, y)
    st = cm.encoder_states(x, m)
    assert len(st) == cm.n_enc_layers + 1
    torch.testing.assert_close(cm.model.encoder.final_layer_norm(st[-1]), cm.encode(x, m), rtol=0, atol=1e-12)
    for layer in [None] + list(range(cm.n_enc_layers + 1)):
        leaf = cm.encode(x, m) if layer is None else st[layer]
        out = cm.logits(cm.decode_from(leaf, layer, m, y))
        torch.testing.assert_close(out, ref, rtol=0, atol=1e-10)


def test_intermediate_layer_is_a_leaf():
    cm = from_config(tiny_config(False), seed=0, dtype=torch.float64)
    x, m, y = inputs()
    X = cm.encoder_states(x, m)[1].detach().requires_grad_(True)
    z = cm.decode_from(X, 1, m, y)
    (g,) = torch.autograd.grad(z.sum(), X)
    assert torch.isfinite(g).all() and g.abs().sum() > 0
    # padded source positions receive no gradient through cross-attention, but do through self-attention
    # of later encoder layers only if unmasked: masked keys get zero weight, so their gradient is 0.
    assert g[1, 5:].abs().max() == 0


def test_attention_weights():
    cm = from_config(tiny_config(False), seed=0)
    aw = cm.attention_weights("decoder", "cross", 1)
    assert aw.q.shape == (cm.n_heads * cm.d_kv, cm.d) and aw.o.shape == (cm.d, cm.n_heads * cm.d_kv)
    h = aw.head(2)
    assert h["W_Q"].shape == (cm.d_kv, cm.d) and h["W_O"].shape == (cm.d, cm.d_kv)
    torch.testing.assert_close(h["W_K"], cm.model.decoder.block[1].layer[1].EncDecAttention.k.weight[8:12])
    assert len(cm.all_attention_weights()) == cm.n_enc_layers + 2 * cm.n_dec_layers
    with pytest.raises(ValueError):
        cm.attention_weights("encoder", "cross", 0)


def test_greedy_and_teacher_forcing():
    cm = from_config(tiny_config(False), seed=0)
    x, m, _ = inputs()
    out = cm.greedy(x[:1], m[:1], max_new_tokens=6)
    assert out[0, 0] == cm.decoder_start_token_id
    ref = cm.model.generate(input_ids=x[:1], attention_mask=m[:1], max_new_tokens=6, do_sample=False,
                            num_beams=1)
    n = min(ref.shape[1], out.shape[1])
    assert torch.equal(ref[:, :n], out[:, :n])
    di, tg = cm.teacher_forcing(out)
    assert torch.equal(di[0, 1:], tg[0, :-1])
    # teacher-forced argmax reproduces the greedy output
    z = cm.decode(cm.encode(x[:1], m[:1]), m[:1], di)
    assert torch.equal(cm.logits(z).argmax(-1), tg)


def test_teacher_forcing_strips_after_eos():
    cm = from_config(tiny_config(False), seed=0)
    out = torch.tensor([[0, 5, 6, 1, 0, 0]])
    di, tg = cm.teacher_forcing(out)
    assert di.tolist() == [[0, 5, 6]] and tg.tolist() == [[5, 6, 1]]


# --------------------------------------------------------------------------------------------
# real model (skipped if not cached)


@pytest.fixture(scope="module")
def flan():
    try:
        return load_t5("google/flan-t5-base", local_files_only=True, device="cpu")
    except Exception as e:  # not in the local HF cache
        pytest.skip(f"google/flan-t5-base not available locally: {type(e).__name__}")


def test_flan_untied(flan):
    assert flan.untied
    assert flan.head_scale == 1.0
    assert flan.E.shape == flan.W_U.shape == (32128, 768)


def test_flan_logits_match_hf(flan):
    enc = flan.tokenize(["Paraphrase: The cat sat on the mat."])
    x, m = enc["input_ids"], enc["attention_mask"]
    out = flan.greedy(x, m, max_new_tokens=8)
    di, _ = flan.teacher_forcing(out)
    ref = flan.hf_logits(x, m, di)
    with torch.no_grad():
        mine = flan.logits(flan.decode(flan.encode(x, m), m, di))
        st = flan.encoder_states(x, m)
        mid = flan.logits(flan.decode_from(st[6], 6, m, di))
    torch.testing.assert_close(mine, ref, rtol=0, atol=0)
    torch.testing.assert_close(mid, ref, rtol=1e-4, atol=1e-3)

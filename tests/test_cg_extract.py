import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, T5Config

from codebook_geometry import extract as ex
from codebook_geometry.fisher import leaf_states, step_fisher
from codebook_geometry.models import from_config
from codebook_geometry.tasks import format_prompt

TASK = "paraphrase_reword"
SENTS = ["The cat sat on the mat.", "Rivers flow slowly to the sea.", "We met at noon."]


def tiny_cm(seed=0, d=16):
    tok = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
    c = T5Config(vocab_size=len(tok), d_model=d, d_kv=4, d_ff=32, num_layers=2, num_decoder_layers=2,
                 num_heads=2, feed_forward_proj="gated-gelu", decoder_start_token_id=0, pad_token_id=0,
                 eos_token_id=1, tie_word_embeddings=False, attn_implementation="eager")
    cm = from_config(c, seed=seed, dtype=torch.float32)
    cm.tokenizer = tok
    cm.name = "tiny"
    return cm


@pytest.fixture(scope="module")
def cm():
    return tiny_cm()


def _run(cm, tmp_path, i=0, **kw):
    kw.setdefault("K", 8)
    kw.setdefault("max_new_tokens", 4)
    return ex.fisher_for_text(cm, SENTS[i], task=TASK, key=f"s{i:04d}", cache_dir=tmp_path, **kw)


def test_basic_fields_and_prefix(cm, tmp_path):
    sf = _run(cm, tmp_path)
    assert sf.prompt == format_prompt(TASK, SENTS[0])
    L, d = sf.L, cm.d
    assert sf.H.shape == (L, d) and sf.trace_steps.shape == (sf.T, L)
    assert sf.tokens[-1] == "</s>" and sf.pos_type[-1] == 2
    # sentence tokens are [prefix_len : L-1], template tokens before
    assert np.all(sf.pos_type[: sf.prefix_len] == 1) and np.all(sf.pos_type[sf.prefix_len: L - 1] == 0)
    sent_tok = cm.tokenizer(SENTS[0])["input_ids"]
    np.testing.assert_array_equal(sf.input_ids[sf.prefix_len:], sent_tok)
    # template prefix tokens == tokenized template prefix
    pre = cm.tokenizer(format_prompt(TASK, "").rstrip(), add_special_tokens=False)["input_ids"]
    np.testing.assert_array_equal(sf.input_ids[: sf.prefix_len], pre)
    assert sf.eps.shape == (sf.T,) and sf.entropy.shape == (sf.T,)
    assert 0.0 <= sf.overlap <= 1.0 or np.isnan(sf.overlap)
    assert sf.lam_full.shape == (L, min(sf.T * sf.K, d))
    assert sf.row_norm2.shape == (sf.T, sf.K, L)


def test_trace_consistency(cm, tmp_path):
    sf = _run(cm, tmp_path)
    np.testing.assert_allclose(sf.trace_steps.sum(0), sf.trace, rtol=1e-10)
    np.testing.assert_allclose(sf.lam_full.astype(np.float64).sum(1), sf.trace, rtol=1e-4)
    np.testing.assert_allclose(sf.row_norm2.astype(np.float64).sum(1).T, sf.trace_steps.T, rtol=1e-4)
    # matches a direct step_fisher on the same output
    ids = torch.as_tensor(sf.input_ids)[None]
    dec = torch.cat([torch.tensor([[0]]), torch.as_tensor(sf.out_ids)[None, :-1]], 1)
    s2 = step_fisher(cm, leaf_states(cm, ids), dec, K=8)
    np.testing.assert_allclose(s2.trace().double().numpy(), sf.trace_steps, rtol=1e-4)
    np.testing.assert_allclose(sf.H.astype(np.float32), leaf_states(cm, ids)[0].numpy(), atol=2e-2, rtol=2e-3)


def test_basis_orthonormal_and_ranks(cm, tmp_path):
    sf = _run(cm, tmp_path)
    for j in range(sf.L):
        prev = None
        for thr in (90, 95, 99):
            B = sf.basis(j, thr)
            r = int(sf.ranks[thr][j])
            assert B.shape == (r, cm.d)
            np.testing.assert_allclose(B @ B.T, np.eye(r), atol=1e-10)
            if prev is not None:     # nested
                assert np.linalg.norm(prev - prev @ B.T @ B) < 1e-8
            prev = B
        # visible basis captures >= thr of the trace (float16 storage tolerance)
        lam = sf.lam_full[j].astype(np.float64)
        assert lam[: sf.ranks[95][j]].sum() >= 0.95 * lam.sum() - 1e-6
        assert sf.pr[j] == pytest.approx(lam.sum() ** 2 / (lam ** 2).sum(), rel=1e-4)
    assert sf.rank(99.9).shape == (sf.L,)


def test_basis_spans_top_eigvecs(cm, tmp_path):
    """stored (float16 -> QR) basis spans the top eigenvectors of the dense accumulated F"""
    sf = _run(cm, tmp_path)
    ids = torch.as_tensor(sf.input_ids)[None]
    dec = torch.cat([torch.tensor([[0]]), torch.as_tensor(sf.out_ids)[None, :-1]], 1)
    s2 = step_fisher(cm, leaf_states(cm, ids), dec, K=8)
    F = s2.accumulate().dense().numpy()
    j = sf.prefix_len
    ev, Q = np.linalg.eigh(F[j])
    r = int(sf.ranks[95][j])
    top = Q[:, ::-1][:, :r].T
    B = sf.basis(j, 95)
    # projector distance relative (eigen-gaps may make individual vectors ambiguous; use span)
    assert np.linalg.norm(top @ top.T - (top @ B.T) @ (B @ top.T)) < 5e-2


def test_cached_equals_recomputed(cm, tmp_path):
    a = _run(cm, tmp_path)
    b = _run(cm, tmp_path)                      # cache hit
    np.testing.assert_array_equal(a.lam_full, b.lam_full)
    c = _run(cm, tmp_path, force=True)          # recompute
    np.testing.assert_allclose(c.trace, a.trace, rtol=1e-6)
    np.testing.assert_allclose(c.lam_full, a.lam_full, rtol=1e-5, atol=1e-7 * a.lam_full.max())
    for t in (90, 95, 99):
        np.testing.assert_array_equal(c.ranks[t], a.ranks[t])
    for j in range(a.L):
        A, C = a.basis(j), c.basis(j)
        np.testing.assert_allclose(A.T @ A, C.T @ C, atol=5e-3)
    loaded = ex.load_cached(tmp_path, "tiny__random_init", TASK, None, "s0000")
    assert loaded is not None and loaded.key == "s0000"
    assert ex.load_cached(tmp_path, cm, TASK, None, "s0000", K=16) is None


def test_resume_and_staleness(cm, tmp_path, monkeypatch):
    for i in range(3):
        _run(cm, tmp_path, i)
    p = ex.cache_path(tmp_path, cm, TASK, None, "s0001")
    p.unlink()
    calls = []
    orig = ex._compute

    def spy(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(ex, "_compute", spy)
    for i in range(3):
        _run(cm, tmp_path, i)
    assert len(calls) == 1 and p.exists()
    # K mismatch -> recompute, never reuse
    s = _run(cm, tmp_path, 0, K=4)
    assert s.K == 4 and len(calls) == 2
    # max_new_tokens mismatch on an unfinished output -> recompute
    prev = ex.load_cached(tmp_path, cm, TASK, None, "s0000")
    s = _run(cm, tmp_path, 0, K=4, max_new_tokens=3)
    unfinished = not (prev.out_ids[-1] == cm.eos_token_id and prev.T <= 3)
    assert len(calls) == 2 + int(unfinished) and s.T <= 3
    # no temp files left behind
    assert not list(tmp_path.rglob(".*tmp*"))


def test_layer_and_forced_output(cm, tmp_path):
    a = _run(cm, tmp_path)
    b = _run(cm, tmp_path, layer=1, out_ids=a.out_ids)
    np.testing.assert_array_equal(b.out_ids, a.out_ids)
    assert b.layer == 1 and b.meta["decode"] == "forced"
    assert ex.cache_path(tmp_path, cm, TASK, 1, "s0000").exists()
    ids = torch.as_tensor(a.input_ids)[None]
    np.testing.assert_allclose(b.H.astype(np.float32), cm.encoder_states(ids)[1][0].detach().numpy(),
                               atol=2e-2, rtol=2e-3)


def test_custom_prompt_prefix(cm, tmp_path):
    p = "Shuffled context here. Express it: " + SENTS[1]
    sf = ex.fisher_for_text(cm, SENTS[1], task="custom", key="c0", cache_dir=tmp_path, K=8,
                            max_new_tokens=3, prompt=p)
    np.testing.assert_array_equal(sf.input_ids[sf.prefix_len:], cm.tokenizer(SENTS[1])["input_ids"])
    sf2 = ex.fisher_for_text(cm, "not in prompt", task="custom", key="c1", cache_dir=tmp_path, K=8,
                             max_new_tokens=3, prompt=p, prefix_len=sf.prefix_len)
    np.testing.assert_array_equal(sf2.pos_type, sf.pos_type)
    with pytest.raises(ValueError):
        ex.fisher_for_text(cm, "not in prompt", task="custom", key="c2", cache_dir=tmp_path, K=8,
                           max_new_tokens=3, prompt=p)


def test_growth(cm, tmp_path):
    sf = _run(cm, tmp_path, max_new_tokens=6, growth_steps=(1, 2, 4))
    if sf.T > 1:
        g = sf.growth
        assert g is not None and list(g["t"]) == [t for t in (1, 2, 4) if t < sf.T]
        cum = np.cumsum(sf.trace_steps, 0)
        for i, t in enumerate(g["t"]):
            np.testing.assert_allclose(g["trace"][i], cum[t - 1], rtol=1e-6)
            assert np.all(g["r99"][i] <= min(t * 8, cm.d))

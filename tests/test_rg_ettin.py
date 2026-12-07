"""Ettin extension: ModernBERT / ModernBERT-decoder adapters, read-offset bookkeeping, BPE token
classes, exact (full-vocabulary) Fisher. Tiny random models are built in the test (no network)."""
import types

import numpy as np
import pytest
import torch

from readout_geometry import data as D
from readout_geometry import fisher as fz
from readout_geometry.experiments import common as C
from readout_geometry.experiments import extract as X
from readout_geometry.models import HeadParams, ReadoutModel, read_offset_for

# --------------------------------------------------------------------------------------------
# tiny ModernBERT models


def _tiny_cfg(cls, **kw):
    base = dict(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
                max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1,
                sep_token_id=2, global_attn_every_n_layers=1, local_attention=16)
    base.update(kw)
    return cls(**base)


@pytest.fixture(scope="module")
def tiny_mlm():
    from transformers import ModernBertConfig, ModernBertForMaskedLM
    torch.manual_seed(0)
    m = ModernBertForMaskedLM(_tiny_cfg(ModernBertConfig)).eval()
    return m


@pytest.fixture(scope="module")
def tiny_clm():
    from transformers import ModernBertDecoderConfig, ModernBertDecoderForCausalLM
    torch.manual_seed(0)
    return ModernBertDecoderForCausalLM(_tiny_cfg(ModernBertDecoderConfig)).eval()


def _ids(B=3, L=11, V=97, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, V, (B, L), generator=g)
    am = torch.ones(B, L, dtype=torch.long)
    am[1, 8:] = 0                       # right padding on one row
    ids[1, 8:] = 0
    return ids, am


@pytest.mark.parametrize("which", ["mlm", "clm"])
def test_modernbert_head_split_equals_hf(which, tiny_mlm, tiny_clm):
    model = tiny_mlm if which == "mlm" else tiny_clm
    rm = ReadoutModel(model, None, "cpu", name="tiny", read_offset=0 if which == "mlm" else -1)
    assert rm.causal == (which == "clm")
    assert rm.d == 32 and rm.vocab_size == 97
    assert torch.count_nonzero(rm.b_t) == 0 and torch.count_nonzero(rm.beta) == 0   # no biases in ModernBERT head
    assert rm.activation == "gelu"
    # tied output embedding
    assert torch.equal(rm.W.cpu(), model.model.embeddings.tok_embeddings.weight.detach())
    ids, am = _ids()
    ref = rm.hf_logits(ids, am)
    split = rm.logits(rm.hidden(ids, am))
    m = am.bool()
    assert torch.allclose(split[m], ref[m], atol=1e-5, rtol=1e-5)


def test_causal_model_is_causal(tiny_clm):
    rm = ReadoutModel(tiny_clm, None, "cpu", name="tiny", read_offset=-1)
    ids, am = _ids()
    am[:] = 1
    ids2 = ids.clone()
    ids2[:, 6] = (ids2[:, 6] + 7) % 90 + 5
    h1, h2 = rm.hidden(ids, am), rm.hidden(ids2, am)
    assert torch.allclose(h1[:, :6], h2[:, :6], atol=1e-6)        # positions before 6 cannot see token 6
    assert not torch.allclose(h1[:, 6:], h2[:, 6:], atol=1e-4)


def test_read_offset_rules(tiny_clm, tiny_mlm):
    assert read_offset_for("jhu-clsp/ettin-encoder-17m") == 0
    assert read_offset_for("jhu-clsp/ettin-enc-from-dec-17m") == -1
    assert read_offset_for("jhu-clsp/ettin-decoder-150m") == -1
    assert read_offset_for("jhu-clsp/ettin-dec-from-enc-1b") == -1
    assert read_offset_for("bert-base-uncased", "bert") == 0
    assert read_offset_for("roberta-base", "roberta") == 0
    with pytest.raises(ValueError):
        read_offset_for("answerdotai/ModernBERT-base", "modernbert")      # objective not in the config
    with pytest.raises(ValueError):
        ReadoutModel(tiny_clm, None, "cpu", name="tiny", read_offset=0)   # causal LM read at its own position
    with pytest.raises(ValueError):
        ReadoutModel(tiny_mlm, None, "cpu", name="tiny", read_offset=1)
    rm = ReadoutModel(tiny_mlm, None, "cpu", name="jhu-clsp/ettin-enc-from-dec-17m")
    assert rm.read_offset == -1 and not rm.causal


def test_ettin_configs():
    for m in C.ETTIN_ORDER:
        cfg = C.get_ettin_config(m, "17m", smoke=True, out="runs/rg/x")
        assert cfg.min_pos == 2 and cfg.fisher_mode == "exact" and not cfg.with_wic
        assert cfg.pdir == cfg.out.parent / "positions"
        causal = C.ETTIN_MODELS[m]["attention"] == "causal"
        assert cfg.conditions == (("next",) if causal else ("masked", "visible"))
        assert cfg.e2_shuffled == (m == "ettin-encoder")
        assert ("init" in cfg.variants) == (m in ("ettin-encoder", "ettin-decoder"))
    # the M1 config is unchanged
    m1 = C.get_config(False)
    assert m1.model_name == "bert-base-uncased" and m1.conditions == ("masked", "visible")
    assert m1.fisher_mode == "topk" and m1.min_pos == 0 and m1.e2_shuffled and m1.with_wic
    assert X.sets_conds(m1) == X.SETS_CONDS


# --------------------------------------------------------------------------------------------
# read-offset bookkeeping


def _enc():
    rng = np.random.default_rng(0)
    sents = []
    for L in (9, 12, 7, 15):
        ids = np.r_[1, rng.integers(10, 60, L - 2), 2].astype(np.int32)
        sp = np.zeros(L, bool)
        sp[[0, -1]] = True
        wi = ~sp & (rng.random(L) < 0.7)
        sents.append(D.EncodedSentence(ids, sp, wi, np.where(sp, -1, np.arange(L)).astype(np.int32),
                                       [""] * L, np.zeros((L, 2), np.int32)))
    return D.Encoded(sents, mask_id=4, pad_id=0, vocab_size=64)


def test_min_pos_position_sets():
    enc = _enc()
    uni = X.sample_uniform(enc, 12, 4, seed=0, min_pos=2)
    assert (uni.pos >= 2).all() and len(uni) == 12
    cand = X.candidate_counts(enc, 2)
    assert cand.sum() == sum(len(s) - 3 for s in enc.sentences)
    assert np.array_equal(X.candidate_counts(enc, 0), D.token_counts(enc))
    typ, tids, n = X.sample_types(enc, cand, 2, 3, seed=0, min_pos=2)
    assert (typ.pos >= 2).all()
    with pytest.raises(ValueError):
        X.sample_types(enc, D.token_counts(enc), 2, 3, seed=0, min_pos=2)   # counts must be the candidate counts


@pytest.mark.parametrize("mode", ["masked", "visible", "next"])
def test_jobs_read_offset(mode):
    enc = _enc()
    pos = X.sample_uniform(enc, 10, 3, seed=1, min_pos=2)
    j0 = X.Jobs(enc, pos, mode, read_offset=0)
    j1 = X.Jobs(enc, pos, mode, read_offset=-1)
    for jb in j1.batches(4):
        ids1, am1, b1, rows1, g1 = j1.make(jb)
        ids0, am0, b0, rows0, g0 = j0.make(jb)
        assert torch.equal(ids0, ids1) and np.array_equal(rows0, rows1)   # same inputs, same studied rows
        assert np.array_equal(g1, g0 - 1)                                 # read one position earlier
        studied = pos.pos[rows1]
        assert np.array_equal(g0, studied)
        for b, r, g in zip(b1, rows1, g0):
            tok = int(ids1[b, g])
            if mode == "masked":
                assert tok == enc.mask_id                                 # the masked token is the studied one
            else:
                assert tok == pos.orig_id[r]


def test_jobs_offset_guards():
    enc = _enc()
    pos = X.sample_uniform(enc, 10, 3, seed=1, min_pos=1)
    if (pos.pos == 1).any():
        with pytest.raises(ValueError):
            X.Jobs(enc, pos, "masked", read_offset=-1)
    pos2 = X.sample_uniform(enc, 10, 3, seed=1, min_pos=2)
    host = (np.zeros(len(pos2), np.int64) + 1, np.full(len(pos2), 2))
    with pytest.raises(ValueError):
        X.Jobs(enc, pos2, "shuffled", host=host, read_offset=-1)


# --------------------------------------------------------------------------------------------
# BPE token classes


def test_token_class_bpe_and_wordpiece():
    G = "Ġ"
    assert C.token_class(G + "bank", "bpe") == "word"
    assert C.token_class("The", "bpe", 0.95) == "word"          # sentence-initial word, no marker
    assert C.token_class("ing", "bpe", 0.0) == "continuation"
    assert C.token_class("ing", "bpe") == "continuation"
    assert C.token_class("'s", "bpe", 1.0) == "other"
    assert C.token_class(G + "1999", "bpe") == "other"
    assert C.token_class(",", "bpe") == "other"
    assert C.token_class(G, "bpe") == "other"
    # WordPiece (M1) behaviour unchanged
    assert C.token_class("##ing") == "continuation"
    assert C.token_class("bank") == "word"
    assert C.token_class("1999") == "other"


class _FakeTok:
    def __init__(self, vocab, special=()):
        self.vocab = vocab
        self.all_special_tokens = list(special)

    def __len__(self):
        return len(self.vocab)

    def convert_ids_to_tokens(self, ids):
        return [self.vocab[i] for i in ids]


def test_subword_scheme_and_sense_counts(monkeypatch):
    G = "Ġ"
    bpe = _FakeTok(["[CLS]", G + "bank", "Bank", "ing", G + "1999", G + "a", ",", G + "the"], special=["[CLS]"])
    wp = _FakeTok(["[CLS]", "bank", "##ing", "##s", "a"], special=["[CLS]"])
    assert D.subword_scheme(bpe) == "bpe"
    assert D.subword_scheme(wp) == "wordpiece"
    monkeypatch.setattr(D, "wordnet_sense_count", lambda w: len(w))  # no WordNet needed: length as a stand-in
    sc = D.vocab_sense_counts(bpe)
    assert sc.tolist() == [-1, 4, 4, 3, -1, -1, -1, 3]
    sc = D.vocab_sense_counts(wp)
    assert sc.tolist() == [-1, 4, -1, -1, -1]


def test_encode_bpe_words_and_word_initial():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-17m", local_files_only=True)
    except Exception:
        pytest.skip("Ettin tokenizer not in the local HF cache")
    enc = D.encode_sentences(tok, ["The riverside bank's view."])
    s = enc[0]
    toks = tok.convert_ids_to_tokens(s.input_ids.tolist())
    assert toks[0] == "[CLS]" and toks[-1] == "[SEP]" and s.special[0] and s.special[-1]
    i = toks.index("The")
    assert s.word_initial[i] and s.words[i] == "the"              # sentence-initial word has no marker
    j = toks.index("Ġbank")
    assert s.word_initial[j] and s.words[j] == "bank"             # no leading space in the surface word
    k = j - 1                                                     # "ide" of "riverside"
    assert not s.word_initial[k] and s.words[k] == "riverside"
    assert D.subword_scheme(tok) == "bpe"


# --------------------------------------------------------------------------------------------
# exact Fisher


def _tiny_head(V=40, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    return HeadParams(W_t=r(d, d) / d ** 0.5, b_t=torch.zeros(d, dtype=torch.float64), gamma=1 + 0.1 * r(d),
                      beta=torch.zeros(d, dtype=torch.float64), ln_eps=1e-5, W=r(V, d), b=0.1 * r(V))


@pytest.mark.parametrize("k_head", [1, 5, 40])
@pytest.mark.parametrize("temp", [0.3, 3.0, 30.0])
def test_exact_equals_truncated_at_K_equals_V(k_head, temp):
    head = _tiny_head()
    V = head.W.shape[0]
    g = torch.Generator().manual_seed(1)
    h = temp * torch.randn(6, 8, generator=g, dtype=torch.float64)
    logits = head.logits(h)
    tk = fz.topk_probs(logits, V)                            # the top-K code path with K = V (fp32 there)
    assert torch.all(tk.dropped == 0) and torch.allclose(tk.p_top.sum(-1), torch.ones(6))
    p = torch.softmax(logits, -1)
    p_top = p.gather(1, tk.idx)                              # same truncation at K = V, in float64
    A = fz.a_tilde(p_top, head.W[tk.idx])
    AJ = fz.pullback(A, head, h)
    ef = fz.ExactFisher(head.W, k_head=k_head, v_chunk=7)
    Fg = ef.fg(p)
    assert torch.allclose(Fg, A.mT @ A, atol=1e-11, rtol=1e-9)
    assert torch.allclose(Fg, fz.fisher_dense(p, head.W), atol=1e-11, rtol=1e-9)
    Fh = fz.pullback_matrix(Fg, head.head_u(h), head)
    assert torch.allclose(Fh, AJ.mT @ AJ, atol=1e-11, rtol=1e-9)
    # spectral summaries from the matrix agree with the factor route
    lam_m = fz.eigvals_from_matrix(Fh, n_workers=1)
    lam_f = fz.spectrum(AJ, eigvals_only=True).lam
    assert torch.allclose(lam_m, lam_f[:, : lam_m.shape[1]], rtol=1e-4, atol=1e-6 * float(lam_f.max()))
    tr, pr = fz.pr_from_matrix(Fh)
    assert torch.allclose(pr.float(), fz.participation_ratio(lam_f), rtol=1e-4)
    assert torch.allclose(tr, fz.trace_from_factor(AJ), rtol=1e-9)


def test_exact_permuted_codebook_equals_truncated_override():
    head = _tiny_head(V=30, d=6, seed=2)
    V = 30
    h = torch.randn(4, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    p = torch.softmax(head.logits(h), -1)
    groups = np.zeros(V, dtype=np.int64)
    groups[[0, 3]] = -1                                        # "specials" stay fixed
    pp = fz.permute_within_groups(p, groups, torch.Generator().manual_seed(4))
    assert torch.allclose(pp.sum(-1), p.sum(-1))
    assert torch.equal(pp[:, [0, 3]], p[:, [0, 3]])
    for n in range(4):                                         # each row is a permutation of p's values
        assert torch.equal(pp[n].sort().values, p[n].sort().values)
    # the same control through the top-K code: slot k (token idx_k) uses the embedding of the id its
    # probability moved to
    tk = fz.topk_probs(head.logits(h), V)
    moved = torch.empty_like(tk.idx)
    for n in range(4):
        for k in range(V):
            src = int(tk.idx[n, k])
            dest = int(((pp[n] == p[n, src]).nonzero().squeeze(-1))[0])
            moved[n, k] = dest
    A = fz.a_tilde(p.gather(1, tk.idx), head.W[moved])
    Fg = fz.ExactFisher(head.W, k_head=4, v_chunk=8).fg(pp)
    assert torch.allclose(Fg, A.mT @ A, atol=1e-11, rtol=1e-9)


def test_frequency_matched_exact_permutation_stays_in_bin():
    V = 50
    bins = np.repeat(np.arange(5), 10)
    groups = bins.copy()
    groups[7] = -1
    p = torch.softmax(torch.randn(3, V, dtype=torch.float64), -1)
    pp = fz.permute_within_groups(p, groups, torch.Generator().manual_seed(0))
    for b in range(5):
        ids = np.flatnonzero(groups == b)
        assert torch.allclose(pp[:, ids].sort(-1).values, p[:, ids].sort(-1).values)
    assert torch.equal(pp[:, 7], p[:, 7])


def test_exact_fisher_near_one_hot_float32():
    """fp32 exact path stays accurate where p is almost one-hot (tr F tiny)."""
    head = _tiny_head(V=200, d=16, seed=5)
    p64 = torch.full((1, 200), 1e-9, dtype=torch.float64)
    p64[0, 17] = 1.0
    p64[0, 3] = 1e-5
    p64 /= p64.sum()
    ref = fz.fisher_dense(p64, head.W)
    F32 = fz.ExactFisher(head.W.float(), k_head=8, v_chunk=64).fg(p64.float())
    rel = (F32.double() - ref).norm() / ref.norm()
    assert rel < 1e-4


def test_verdict_wording():
    h9_bad = C.h9_check(-0.1, -0.08)
    h9_ok = C.h9_check(-0.1, 0.0)
    assert C.verdict(False, h9_ok, True) == "fails"
    assert C.verdict(True, h9_bad, True) == "fails H9 check"
    assert C.verdict(True, h9_ok, False) == "fails sensitivity sweep"
    assert C.verdict(True, h9_ok, True) == "holds"
    assert C.verdict(True, None, True) == "holds (H9 not evaluated)"

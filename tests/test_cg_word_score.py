"""codebook_geometry.words: word boundaries, beam enumeration, word scores, word-level Fisher."""
import itertools
import math

import pytest
import torch
from transformers import T5Config
from transformers.modeling_outputs import BaseModelOutput

from codebook_geometry import fisher as cf
from codebook_geometry import words as cw
from codebook_geometry.models import from_config, load_t5

V = 10
EOS = 1
STARTS = [2, 3, 4, 5]                 # toy "▁" pieces; 0 and 6..9 continue a word
TOL = dict(rtol=1e-9, atol=1e-12)


@pytest.fixture(autouse=True, scope="module")
def _exact_rmsnorm():
    """float64-preserving T5LayerNorm for the tiny float64 models (see tests/test_cg_fisher.py)."""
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


def tiny(seed=0):
    c = T5Config(vocab_size=V, d_model=16, d_kv=4, d_ff=24, num_layers=2, num_decoder_layers=2,
                 num_heads=4, feed_forward_proj="gated-gelu", decoder_start_token_id=0, pad_token_id=0,
                 eos_token_id=EOS, tie_word_embeddings=False, attn_implementation="eager")
    return from_config(c, seed=seed, dtype=torch.float64)


@pytest.fixture(scope="module")
def setup():
    cm = tiny()
    g = torch.Generator().manual_seed(7)
    x = torch.randint(2, V, (1, 5), generator=g)
    base = torch.tensor([[0, 3, 7]])                    # word-start step = 2
    H = cf.leaf_states(cm, x)
    rule = cw.BoundaryRule.from_ids(V, STARTS, EOS)
    return cm, x, base, H, rule


# --------------------------------------------------------------------------------------------
# independent reference via the unmodified HF forward


def hf_logp(cm, H, ids):
    """log p(. | ids[:t+1]) for every t, via HF T5ForConditionalGeneration with encoder_outputs."""
    out = cm.model(encoder_outputs=BaseModelOutput(last_hidden_state=H), decoder_input_ids=ids,
                   use_cache=False)
    return torch.log_softmax(out.logits, -1)[0]          # (T, V)


def hf_logp_outcome(cm, H, base, pieces, kind, rule):
    """log p(outcome) differentiably in H (independent of words.py)."""
    T0 = base.shape[1]
    ids = torch.cat([base, torch.tensor([list(pieces)], dtype=torch.long)], 1)
    lp = hf_logp(cm, H, ids)
    if kind == "eos":
        return lp[T0 - 1, EOS]
    tot = sum(lp[T0 - 1 + k, u] for k, u in enumerate(pieces))
    lB = torch.logsumexp(lp[T0 - 1 + len(pieces)][rule.boundary], -1)
    return tot + (lB if kind == "word" else torch.log(-torch.expm1(lB)))


def all_outcomes(max_len):
    """Every outcome of the toy word variable up to the cap: EOS, words, capped words."""
    first = [u for u in range(V) if u != EOS]
    cont = [u for u in range(V) if u not in STARTS + [EOS]]
    out = [((), "eos")]
    for n in range(1, max_len + 1):
        for rest in itertools.product(cont, repeat=n - 1):
            for u in first:
                out.append(((u,) + rest, "word"))
                if n == max_len:
                    out.append(((u,) + rest, "capped"))
    return out


# --------------------------------------------------------------------------------------------
# boundary rule / segmentation


def test_segmentation_toy():
    rule = cw.BoundaryRule.from_ids(V, STARTS, EOS)
    assert not rule.starts[EOS] and rule.boundary[EOS]
    y = [3, 7, 8, 2, 4, 6, 0, EOS, 0, 0]
    assert cw.segment_words(y, rule) == [(0, 3), (3, 4), (4, 7)]
    assert cw.word_start_steps(y, rule) == [0, 3, 4]
    assert cw.segment_words([7, 8, 3], rule) == [(0, 2), (2, 3)]      # step 0 always starts
    assert cw.segment_words([EOS], rule) == []
    assert cw.segment_words([3, 6], rule) == [(0, 2)]                 # no EOS: open last word


# --------------------------------------------------------------------------------------------
# enumeration


@pytest.mark.parametrize("max_len", [2, 3])
def test_beam_equals_exhaustive(setup, max_len):
    cm, _, base, H, rule = setup
    outs = all_outcomes(max_len)
    with torch.no_grad():
        ref = {(p, k): float(hf_logp_outcome(cm, H, base, p, k, rule)) for p, k in outs}
    tot = sum(math.exp(v) for v in ref.values())
    assert abs(tot - 1) < 1e-10                         # exact distribution incl. cap mass
    ws = cw.enumerate_words(cm, H, base, rule, K_w=10_000, max_len=max_len, chunk=7)
    got = {(p, k): float(lp) for p, k, lp in zip(ws.pieces, ws.kind, ws.logp)}
    assert set(got) == set(ref)
    for key in ref:
        assert abs(got[key] - ref[key]) < 1e-10
    assert ws.exact_topk and abs(ws.covered - 1) < 1e-10 and ws.dropped < 1e-10
    cap_ref = sum(math.exp(v) for (p, k), v in ref.items() if k == "capped")
    assert abs(ws.capped_mass - cap_ref) < 1e-12 and abs(ws.capped_mass_seen - cap_ref) < 1e-12
    assert cap_ref > 1e-3                                # the cap matters in the toy
    assert abs(ws.eos_mass - math.exp(ref[((), "eos")])) < 1e-12
    # without the boundary factor the "words" are not a distribution
    units = {(p, k): float(lu) for p, k, lu in zip(ws.pieces, ws.kind, ws.logp_units)}
    assert sum(math.exp(v) for (p, k), v in units.items() if k != "capped") > 1.1
    # sorted descending
    assert (ws.logp[1:] <= ws.logp[:-1]).all()


def test_beam_topk_matches_exhaustive_topk(setup):
    """Small K_w / beam: the reported top-K equals the exhaustive top-K whenever certified exact."""
    cm, _, base, H, rule = setup
    full = cw.enumerate_words(cm, H, base, rule, K_w=10_000, max_len=3)
    for K_w, beam in [(5, 5), (12, 12), (12, 40), (30, 30)]:
        ws = cw.enumerate_words(cm, H, base, rule, K_w=K_w, max_len=3, beam=beam)
        assert ws.K == K_w
        if ws.exact_topk:
            assert list(zip(ws.pieces, ws.kind)) == list(zip(full.pieces, full.kind))[:K_w]
            torch.testing.assert_close(ws.logp, full.logp[:K_w], rtol=0, atol=1e-12)
        assert ws.covered <= 1 + 1e-12
        assert abs(ws.covered - float(full.p[:K_w].sum())) < 1e-12 or not ws.exact_topk
        torch.testing.assert_close(ws.p_top.sum(), torch.tensor(1.0, dtype=torch.float64))
    # a beam much larger than K_w is always certified here
    assert cw.enumerate_words(cm, H, base, rule, K_w=12, max_len=3, beam=500).exact_topk


# --------------------------------------------------------------------------------------------
# scores


@pytest.mark.parametrize("include_boundary", [True, False])
def test_word_score_equals_autograd(setup, include_boundary):
    cm, _, base, H, rule = setup
    ws = cw.enumerate_words(cm, H, base, rule, K_w=10_000, max_len=2)
    S = cw.word_scores(cm, H, ws, rule, include_boundary=include_boundary, chunk=11)
    torch.testing.assert_close(ws.extra["logp_check"], ws.logp, rtol=0, atol=1e-11)
    torch.testing.assert_close(ws.extra["logp_units_check"], ws.logp_units, rtol=0, atol=1e-11)
    sel = [i for i, k in enumerate(ws.kind) if k == "eos"] + \
          [i for i, k in enumerate(ws.kind) if k == "word"][::7] + \
          [i for i, k in enumerate(ws.kind) if k == "capped"][::9]
    T0 = base.shape[1]
    for i in sel:
        Hl = H.clone().requires_grad_(True)
        if include_boundary:
            f = hf_logp_outcome(cm, Hl, base, ws.pieces[i], ws.kind[i], rule)
        else:                                           # literal spec: sum of subword log-probs
            pieces = ws.pieces[i] if ws.kind[i] != "eos" else (EOS,)
            ids = torch.cat([base, torch.tensor([list(ws.pieces[i])], dtype=torch.long)], 1)
            lp = hf_logp(cm, Hl, ids)
            f = sum(lp[T0 - 1 + k, u] for k, u in enumerate(pieces))
        (g,) = torch.autograd.grad(f, Hl)
        torch.testing.assert_close(S[i], g[0], **TOL)
    # word score = sum of per-step subword scores (+ boundary) via fisher.score_vectors
    i = next(i for i, (p, k) in enumerate(zip(ws.pieces, ws.kind)) if k == "word" and len(p) == 2)
    ids = torch.cat([base, torch.tensor([list(ws.pieces[i])])], 1)
    pairs = [[T0 - 1 + k, u] for k, u in enumerate(ws.pieces[i])]
    s_sub = cf.score_vectors(cm, H, ids, pairs).sum(0)
    if not include_boundary:
        torch.testing.assert_close(S[i], s_sub, **TOL)
    else:   # boundary term = p(B)-weighted mean of the scores of the boundary units at the next step
        tB = T0 - 1 + 2
        pairs_b = [[tB, int(u)] for u in rule.boundary.nonzero().squeeze(-1)]
        with torch.no_grad():
            p = torch.softmax(cm.logits(cm.decode(H, None, ids))[0, tB], -1)[rule.boundary]
        sB = torch.einsum("n,nld->ld", p / p.sum(), cf.score_vectors(cm, H, ids, pairs_b))
        torch.testing.assert_close(S[i], s_sub + sB, **TOL)


# --------------------------------------------------------------------------------------------
# word-level Fisher: exactness and the data-processing sandwich


def _pull(cm, H, ids, rows):
    """Factor (R, L, d) of J^T (sum_r a_r a_r^T) J at the last step of ids."""
    t = ids.shape[1] - 1
    return cf.pullback(cm, H, None, ids, torch.full((rows.shape[0],), t), rows)


def _F(G):
    return torch.einsum("kld,kle->lde", G, G)


def _min_eig(F):
    F = 0.5 * (F + F.transpose(-1, -2))
    return torch.linalg.eigvalsh(F)[:, 0]


def test_word_fisher_exact_and_data_processing(setup):
    cm, _, base, H, rule = setup
    max_len = 2
    T0 = base.shape[1]
    W = cm.W_head
    Bm = rule.boundary
    # (1) brute-force Fisher of the word variable from HF autograd scores, all outcomes
    F_bf = 0
    mean = 0
    for pieces, kind in all_outcomes(max_len):
        Hl = H.clone().requires_grad_(True)
        lp = hf_logp_outcome(cm, Hl, base, pieces, kind, rule)
        (g,) = torch.autograd.grad(lp, Hl)
        p = float(lp.detach().exp())
        F_bf = F_bf + p * torch.einsum("ld,le->lde", g[0], g[0])
        mean = mean + p * g[0]
    assert mean.abs().max() < 1e-9 * F_bf.abs().max() ** 0.5          # E[s] = 0 (exact distribution)
    wf = cw.word_fisher(cm, H, base, rule, K_w=10_000, max_len=max_len)
    assert wf.dropped < 1e-10 and wf.G.shape == (len(all_outcomes(max_len)), 5, 16)
    F_w = _F(wf.G)
    sc = F_bf.abs().max()
    torch.testing.assert_close(F_w / sc, F_bf / sc, **TOL)
    acc = cf.FisherAccumulator(5, 16)
    acc.add(wf.G)
    torch.testing.assert_close(acc.dense() / sc, F_bf / sc, **TOL)

    # (2) chain rule over the stopped, coarsened subword process; full-step bound
    cont = [u for u in range(V) if u not in STARTS + [EOS]]
    first = [u for u in range(V) if u != EOS]
    F_coarse, F_full = 0, 0
    prefixes = [((), 0.0)]
    for depth in range(max_len + 1):
        nxt = []
        for pre, lw in prefixes:
            ids = torch.cat([base, torch.tensor([list(pre)], dtype=torch.long)], 1)
            with torch.no_grad():
                lp = torch.log_softmax(cm.logits(cm.decode(H, None, ids))[0, -1], -1)
            p = lp.exp()
            Ew = p @ W
            full_rows = p.sqrt()[:, None] * (W - Ew)
            # categories of the word variable's step outcome at this depth
            if depth == 0:
                cats = [[u] for u in range(V)]
            elif depth < max_len:
                cats = [Bm.nonzero().squeeze(-1).tolist()] + [[u] for u in cont]
            else:
                cats = [Bm.nonzero().squeeze(-1).tolist(), cont]
            rows = []
            for c in cats:
                pc = p[c].sum()
                rows.append(pc.sqrt() * ((p[c] @ W[c]) / pc - Ew))
            w = math.exp(lw)
            F_full = F_full + w * _F(_pull(cm, H, ids, full_rows))
            F_coarse = F_coarse + w * _F(_pull(cm, H, ids, torch.stack(rows)))
            if depth < max_len:
                for u in (first if depth == 0 else cont):
                    nxt.append((pre + (u,), lw + float(lp[u])))
        prefixes = nxt
    torch.testing.assert_close(F_coarse / sc, F_bf / sc, **TOL)              # chain rule: equality
    gap = _min_eig(F_full - F_bf)                                              # F_Y <= F_acc
    assert (gap > -1e-9 * sc).all()
    assert (torch.einsum("ldd->l", F_full - F_bf) > 1e-3 * torch.einsum("ldd->l", F_bf)).all()
    # first-step Fisher <= word Fisher (u_1 is a function of Y)
    F1 = _F(cf.step_fisher(cm, H, base, K=V, steps=[T0 - 1]).G[0])
    gap1 = _min_eig(F_bf - F1)
    assert (gap1 > -1e-9 * sc).all()
    assert (torch.einsum("ldd->l", F_bf - F1) > 1e-3 * torch.einsum("ldd->l", F1)).all()
    # the literal-spec scores (no boundary term) do NOT give the word Fisher
    wf0 = cw.word_fisher(cm, H, base, rule, words=wf.words, include_boundary=False)
    assert (F_w - _F(wf0.G)).abs().max() > 1e-3 * sc


def test_truncated_word_fisher_convention(setup):
    """Truncated: centred with the renormalised top-K_w mean (= fisher.py's head-space convention)."""
    cm, _, base, H, rule = setup
    wf = cw.word_fisher(cm, H, base, rule, K_w=15, max_len=3)
    assert wf.G.shape[0] == 15 and 0 < wf.dropped < 1
    p = wf.p_top
    sbar = torch.einsum("k,kld->ld", p, wf.S)
    F_ref = torch.einsum("k,kld,kle->lde", p, wf.S - sbar, wf.S - sbar)
    torch.testing.assert_close(_F(wf.G), F_ref, **TOL)
    # single-step analogue: centring pulled-back full scores by the p~-mean == fisher.py's factor
    sf = cf.step_fisher(cm, H, base, K=4, steps=[2])
    S = cf.score_vectors(cm, H, base, [[2, int(u)] for u in sf.idx[0]])
    torch.testing.assert_close(_F(cw.fisher_factor_from_scores(S, sf.p_top[0])), _F(sf.G[0]), **TOL)


def test_compare_helper_toy(setup):
    cm, _, _, H, rule = setup
    out = torch.tensor([[0, 3, 7, 8, 2, 6, EOS]])
    spans = cw.segment_words(out[0, 1:], rule)
    assert spans == [(0, 3), (3, 5)]
    cmp = cw.compare_word_subword(cm, H, out, spans[0], rule, K=V, K_w=10_000, max_len=3)
    sf = cf.step_fisher(cm, H, out[:, :-1], K=V)
    torch.testing.assert_close(cmp.first, sf.G[0], **TOL)
    torch.testing.assert_close(cmp.accumulated.dense(), sum(_F(sf.G[t]) for t in range(3)), **TOL)
    torch.testing.assert_close(cmp.boundary_step, sf.G[3], **TOL)
    i = cmp.observed_index
    assert i is not None and cmp.word.words.pieces[i] == (3, 7, 8) and cmp.word.words.kind[i] == "word"
    assert set(cmp.traces) == {"first", "accumulated", "accumulated_with_boundary_step", "word"}
    cmp2 = cw.compare_word_subword(cm, H, out, spans[1], rule, K=V, K_w=50, max_len=3)
    assert cmp2.observed_complete and cmp2.word.words.pieces[cmp2.observed_index] == (2, 6)


# --------------------------------------------------------------------------------------------
# real tokenizer / model (skipped if not cached)


@pytest.fixture(scope="module")
def flan_tok():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
    except Exception as e:
        pytest.skip(f"flan-t5-base tokenizer not available locally: {type(e).__name__}")


@pytest.mark.parametrize("text", ["The cat sat on the mat.",
                                  "It's 3.5 \"great\" (really)! Antidisestablishmentarianism, ok?",
                                  "A  double   space and naïve café-au-lait."])
def test_flan_segmentation_is_whitespace_words(flan_tok, text):
    rule = cw.BoundaryRule.from_tokenizer(flan_tok, vocab_size=32128)
    assert rule.name == "sentencepiece" and rule.V == 32128 and rule.eos_id == 1
    assert rule.starts[[0, 32099, 32127]].all() and not rule.starts[[1, 2]].any()   # pad/sentinel/extra; eos, unk
    ids = flan_tok(text).input_ids                                             # ends with </s>
    spans = cw.segment_words(ids, rule)
    words = [flan_tok.decode(ids[s:e]).strip() for s, e in spans]
    assert words == text.replace("ï", "<unk>").split()          # "ï" is not in the T5 vocab
    assert all(rule.is_start(ids[s]) for s, _ in spans)


@pytest.fixture(scope="module")
def flan():
    try:
        return load_t5("google/flan-t5-base", local_files_only=True, device="cpu")
    except Exception as e:
        pytest.skip(f"google/flan-t5-base not available locally: {type(e).__name__}")


def test_flan_enumeration_smoke(flan):
    rule = cw.BoundaryRule.from_tokenizer(flan.tokenizer, vocab_size=flan.vocab_size)
    enc = flan.tokenize(["Paraphrase: The cat sat on the mat."])
    x, m = enc["input_ids"], enc["attention_mask"]
    out = flan.greedy(x, m, max_new_tokens=12)
    spans = cw.segment_words(out[0, 1:], rule)
    assert len(spans) >= 2
    s, e = spans[1]
    H = cf.leaf_states(flan, x, m)
    ws = cw.enumerate_words(flan, H, out[:, : s + 1], rule, m, K_w=16, max_len=6)
    assert torch.isfinite(ws.logp).all() and ws.K == 16
    assert 0 < ws.covered <= 1 + 1e-9 and ws.dropped >= 0
    # greedy picks the argmax unit at every step; with a peaked model the top word is the greedy word
    if e < out.shape[1] - 1:
        assert ws.kind[0] == "word" and list(ws.pieces[0]) == out[0, s + 1: e + 1].tolist()
    wf = cw.word_fisher(flan, H, out[:, : s + 1], rule, m, words=cw.enumerate_words(
        flan, H, out[:, : s + 1], rule, m, K_w=4, max_len=6), chunk=4)
    assert wf.G.shape == (4, x.shape[1], 768) and torch.isfinite(wf.G).all() and (wf.trace() > 0).all()

import numpy as np
import pytest

from phase_encoder.config import PAD_ID
from phase_encoder.data import (MAX_SPAN, MIN_SPAN, SPECIAL_TOKENS, SpanDataset, doc_to_spans, pack_spans,
                                split_sentences, token_classes, train_tokenizer, write_spans)


def test_split_sentences():
    s = split_sentences('Hello world. This is "great." And (so) on! e.g. not here.\nNew para')
    assert s == ["Hello world.", 'This is "great."', "And (so) on! e.g. not here.", "New para"]


def test_pack_spans_rules():
    sents = [list(range(5)), list(range(100)), list(range(30)), list(range(300)), list(range(3)), list(range(4))]
    spans = pack_spans(sents)
    lens = [len(s) for s in spans]
    # 5+100 packed; 30 would overflow -> new span; 300 split hard into 128,128,44; tail 44 packs 3+4
    assert lens == [105, 30, 128, 128, 51]
    assert all(MIN_SPAN <= n <= MAX_SPAN for n in lens)
    assert sum(lens) == sum(len(s) for s in sents)  # nothing dropped here
    # short spans are dropped
    assert pack_spans([[1, 2, 3]]) == []
    assert pack_spans([[1] * 7, [2] * 125]) == [[1] * 7, [2] * 125][1:]


def _toy_dataset(tmp_path, n=50, seed=0):
    rng = np.random.default_rng(seed)
    spans = [rng.integers(5, 1000, size=rng.integers(MIN_SPAN, 129)).tolist() for _ in range(n)]
    write_spans(tmp_path / "toy", spans)
    return spans


def test_idx_roundtrip(tmp_path):
    spans = _toy_dataset(tmp_path)
    idx = np.load(tmp_path / "toy.idx.npy")
    assert idx.dtype == np.uint64 and idx[0] == 0 and len(idx) == len(spans) + 1
    assert np.fromfile(tmp_path / "toy.bin", dtype=np.uint16).size == idx[-1]
    ds = SpanDataset(tmp_path / "toy")
    assert len(ds) == len(spans) and ds.n_tokens == sum(map(len, spans))
    for i, s in enumerate(spans):
        assert ds.span(i).tolist() == s


def test_batches_shapes_padding_determinism(tmp_path):
    spans = _toy_dataset(tmp_path, n=50)
    ds = SpanDataset(tmp_path / "toy")
    bs = list(ds.batches(8, seed=3, epochs=1))
    assert len(bs) == 50 // 8  # drop_last
    seen = []
    for ids, pm in bs:
        assert ids.dtype == np.int32 and pm.dtype == bool and ids.shape == pm.shape
        assert ids.shape[0] == 8 and ids.shape[1] == pm.sum(1).max() <= MAX_SPAN
        assert (ids[~pm] == PAD_ID).all() and (ids[pm] >= 5).all()
        # each row is a real span, left-aligned
        for row, m in zip(ids, pm):
            n = int(m.sum())
            assert m[:n].all() and not m[n:].any()
            seen.append(tuple(row[:n].tolist()))
    assert len(set(seen)) == len(seen) and set(seen) <= {tuple(s) for s in spans}
    bs2 = list(ds.batches(8, seed=3, epochs=1))
    assert all((a[0] == b[0]).all() for a, b in zip(bs, bs2))
    bs3 = list(ds.batches(8, seed=4, epochs=1))
    assert any(a[0].shape != b[0].shape or (a[0] != b[0]).any() for a, b in zip(bs, bs3))
    # no shuffle, no drop_last: all spans in order
    ns = list(ds.batches(8, shuffle=False, drop_last=False, epochs=1))
    assert sum(b[0].shape[0] for b in ns) == 50
    assert ns[0][0][0, :len(spans[0])].tolist() == spans[0]
    # infinite iterator
    it = ds.batches(8, seed=0)
    for _ in range(20):
        next(it)


def test_tokenizer_special_ids_and_classes():
    texts = ["The quick brown fox jumps over the lazy dog. It's 2024, (really) quick!"] * 50
    tok = train_tokenizer(texts, vocab_size=200)
    for i, s in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(s) == i
    enc = tok.encode("The quick fox, quickly.")
    assert enc.tokens[0].startswith("▁")
    assert tok.decode(enc.ids) == "The quick fox, quickly."
    vocab = sorted(tok.get_vocab(), key=tok.get_vocab().get)
    cls = token_classes(vocab)
    assert cls[tok.token_to_id("▁quick")] and not cls[tok.token_to_id(",")]
    per_doc = doc_to_spans(tok, ["The quick brown fox jumps over the lazy dog. " * 30])
    assert len(per_doc) == 1 and all(MIN_SPAN <= len(s) <= MAX_SPAN for s in per_doc[0])

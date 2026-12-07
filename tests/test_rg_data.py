"""Fast tests for readout_geometry.data and readout_geometry.cache (no network unless RG_NETWORK_TESTS=1)."""
import os

import numpy as np
import pytest

from readout_geometry import data as D
from readout_geometry.cache import PositionStore, as_fp32, typical_fields

SENTS = [
    "The quick brown fox jumps over the unbelievably lazy dog.",
    "Photosynthesis converts sunlight into chemical energy in chloroplasts.",
    "She didn't want to go to the bank by the river today.",
    "A short one.",
    "Researchers measured the electroencephalographic responses of forty participants.",
    "We deposited the money at the bank before noon.",
]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"bert-base-uncased tokenizer not cached: {e}")


@pytest.fixture(scope="module")
def enc(tok):
    return D.encode_sentences(tok, SENTS, max_len=64)


@pytest.fixture(scope="module")
def positions(enc):
    return D.sample_positions(enc, per_sentence=4, seed=3)


def _collect(it):
    out = {}
    for b in it:
        for k, v in b.items():
            out.setdefault(k, []).append(v)
    return out


def test_encode_word_bookkeeping(tok, enc):
    for text, es in zip(SENTS, enc.sentences):
        e = tok(text, truncation=True, max_length=64)
        wids = e.word_ids()
        assert es.input_ids.tolist() == e["input_ids"]
        assert es.special.tolist() == [w is None for w in wids]
        prev = None
        for i, w in enumerate(wids):
            assert es.word_initial[i] == (w is not None and w != prev)
            assert es.word_idx[i] == (-1 if w is None else w)
            prev = w
        # surface word equals the concatenated pieces (uncased, ASCII text)
        for i, w in enumerate(wids):
            if w is None:
                assert es.words[i] == ""
            else:
                pieces = [tok.convert_ids_to_tokens(int(es.input_ids[j])).removeprefix("##")
                          for j in range(len(wids)) if wids[j] == w]
                assert es.words[i] == "".join(pieces)
        assert not es.truncated
    # a multi-subword word is present, and its later pieces are not word-initial
    es = enc.sentences[0]
    toks = tok.convert_ids_to_tokens(es.input_ids.tolist())
    k = [i for i, t in enumerate(toks) if t.startswith("##")]
    assert k and not es.word_initial[k].any()


def test_truncation_flag(tok):
    e = D.encode_sentences(tok, [" ".join(["word"] * 100)], max_len=16)
    assert len(e[0]) == 16 and e[0].truncated and e[0].special[-1]


def test_positions_deterministic_distinct(enc, positions):
    p2 = D.sample_positions(enc, per_sentence=4, seed=3)
    assert np.array_equal(positions.pos, p2.pos) and np.array_equal(positions.sent_id, p2.sent_id)
    p3 = D.sample_positions(enc, per_sentence=4, seed=4)
    assert not (np.array_equal(positions.pos, p3.pos) and len(p3) == len(positions))
    for s in range(len(enc)):
        ps = positions.pos[positions.sent_id == s]
        n_ns = int((~enc[s].special).sum())
        assert len(ps) == min(4, n_ns)
        assert len(set(ps.tolist())) == len(ps)
        assert not enc[s].special[ps].any()
        assert np.array_equal(positions.word_initial[positions.sent_id == s], enc[s].word_initial[ps])
        assert np.array_equal(positions.orig_id[positions.sent_id == s], enc[s].input_ids[ps])
    assert np.all(np.diff(positions.sent_id) >= 0)


def test_word_initial_only(enc):
    p = D.sample_positions(enc, per_sentence=50, seed=0, word_initial_only=True)
    assert p.word_initial.all()
    assert len(p) == sum(int(s.word_initial.sum()) for s in enc.sentences)


def test_masked_visible_alignment(enc, positions):
    m = _collect(D.masked_batches(enc, positions, batch_size=5, return_tensors="np"))
    v = _collect(D.visible_batches(enc, positions, batch_size=5, return_tensors="np"))
    rows_m = np.concatenate(m["row"])
    assert np.array_equal(rows_m, np.arange(len(positions)))
    assert np.array_equal(rows_m, np.concatenate(v["row"]))
    for bm, bv, am, av, pm, pv, om, sm, sv, wm in zip(m["input_ids"], v["input_ids"], m["attention_mask"],
                                                      v["attention_mask"], m["pos"], v["pos"], m["orig_id"],
                                                      m["sent_id"], v["sent_id"], m["word_initial"]):
        assert np.array_equal(pm, pv) and np.array_equal(sm, sv) and np.array_equal(am, av)
        for i in range(len(bm)):
            p = pm[i]
            es = enc[sm[i]]
            L = len(es)
            assert am[i].sum() == L
            assert (bm[i] == enc.mask_id).sum() == 1 and bm[i, p] == enc.mask_id
            assert not es.special[p]
            assert bv[i, p] == om[i]
            assert np.array_equal(bv[i, :L], es.input_ids)
            diff = np.flatnonzero(bm[i] != bv[i])
            assert diff.tolist() == [p]
            assert (bv[i, L:] == enc.pad_id).all()
            assert wm[i] == es.word_initial[p]


def test_torch_batches(enc, positions):
    import torch
    b = next(D.masked_batches(enc, positions, batch_size=4))
    assert isinstance(b["input_ids"], torch.Tensor) and b["input_ids"].dtype == torch.int64
    assert torch.equal(b["input_ids"][torch.arange(4), b["pos"]], torch.full((4,), enc.mask_id))


def test_shuffled_context(enc, positions):
    s = _collect(D.shuffled_context_batches(enc, positions, batch_size=7, seed=1, return_tensors="np"))
    s2 = _collect(D.shuffled_context_batches(enc, positions, batch_size=7, seed=1, return_tensors="np"))
    assert all(np.array_equal(a, b) for a, b in zip(s["input_ids"], s2["input_ids"]))
    assert np.array_equal(np.concatenate(s["row"]), np.arange(len(positions)))
    assert np.array_equal(np.concatenate(s["sent_id"]), positions.sent_id)
    hosts = []
    for ids, pos, orig, sid, hid, wi in zip(s["input_ids"], s["pos"], s["orig_id"], s["sent_id"],
                                            s["host_sent_id"], s["word_initial"]):
        for i in range(len(ids)):
            assert hid[i] != sid[i]
            host = enc[hid[i]]
            assert ids[i, pos[i]] == orig[i]
            assert not host.special[pos[i]]
            expect = host.input_ids.copy()
            expect[pos[i]] = orig[i]
            assert np.array_equal(ids[i, :len(host)], expect)
            # word-initial matching (all hosts here have both kinds of slot or fall back)
            if wi[i] and host.word_initial.any():
                assert host.word_initial[pos[i]]
            hosts.append(hid[i])
    assert len(set(hosts)) > 1


def test_token_counts(enc):
    c = D.token_counts(enc)
    assert c.shape == (enc.vocab_size,)
    assert c.sum() == sum(int((~s.special).sum()) for s in enc.sentences)
    assert c[101] == 0 and D.token_counts(enc, include_special=True)[101] == len(enc)
    lf = D.log_frequency(c)
    assert np.isclose(np.exp(lf).sum(), 1.0)


WIC_RECORDS = [
    # single-subword target, same surface
    {"word": "bank", "sentence1": "He sat on the bank of the river.", "sentence2": "The bank raised rates.",
     "start1": 14, "end1": 18, "start2": 4, "end2": 8, "label": 0},
    # inflected target, different surface; multi-subword in sentence 2
    {"word": "photosynthesize", "sentence1": "Plants photosynthesize daily.",
     "sentence2": "Algae photosynthesized quickly.", "start1": 7, "end1": 22, "start2": 6, "end2": 22,
     "label": 1},
    # target not at a word start in the token stream: preceded by punctuation
    {"word": "run", "sentence1": "(Run) fast!", "sentence2": "They ran home.",
     "start1": 1, "end1": 4, "start2": 5, "end2": 8, "label": 1},
]


def test_wic_offsets_verify():
    for r in WIC_RECORDS:
        assert D._verify_offsets(r["word"], r["sentence1"], r["start1"], r["end1"])
        assert D._verify_offsets(r["word"], r["sentence2"], r["start2"], r["end2"])
    assert not D._verify_offsets("bank", "He sat on the bank.", 13, 17)  # off by one


def test_wic_positions(tok):
    w = D.wic_token_positions(tok, WIC_RECORDS)
    assert w.ok.all()
    for k, r in enumerate(WIC_RECORDS):
        for o in range(2):
            sent = r[f"sentence{o + 1}"]
            st, en = r[f"start{o + 1}"], r[f"end{o + 1}"]
            es = w.encoded[2 * k + o]
            target = sent[st:en].lower()
            toks = tok.convert_ids_to_tokens(es.input_ids.tolist())
            sub = w.subwords[k][o]
            assert w.first[k, o] == sub[0] and w.n_subwords[k, o] == len(sub)
            assert "".join(toks[i].removeprefix("##") for i in sub) == target
            assert es.word_initial[sub[0]] and not es.word_initial[sub[1:]].any()
            assert w.surface[k][o] == target
    assert w.n_subwords[0].tolist() == [1, 1] and w.same_surface[0]
    assert w.n_subwords[1, 1] > 1 and not w.same_surface[1]
    # masked / visible WiC batches
    vb = _collect(D.wic_batches(w, "visible", batch_size=4, return_tensors="np"))
    mb = _collect(D.wic_batches(w, "masked", batch_size=4, return_tensors="np"))
    pid = np.concatenate(vb["pair_id"])
    assert pid.tolist() == [0, 0, 1, 1, 2, 2] and np.concatenate(vb["occ"]).tolist() == [0, 1] * 3
    assert np.concatenate(vb["label"]).tolist() == [0, 0, 1, 1, 1, 1]
    for bv, bm, pv, ov, ns in zip(vb["input_ids"], mb["input_ids"], vb["pos"], vb["orig_id"], vb["n_subwords"]):
        for i in range(len(bv)):
            assert bv[i, pv[i]] == ov[i] and bm[i, pv[i]] == tok.mask_token_id
            assert (bm[i] == tok.mask_token_id).sum() == 1
    assert np.concatenate(vb["n_subwords"]).tolist() == w.n_subwords.reshape(-1).tolist()


def test_wordnet_sense_count(tok):
    try:
        n = D.wordnet_sense_count("bank")
    except LookupError:  # pragma: no cover
        pytest.skip("wordnet corpus not available")
    assert n >= 10 and D.wordnet_sense_count("the") == 0
    assert D.wordnet_sense_count("Banks") >= n


def test_position_store_roundtrip(tmp_path):
    n, d, K = 10, 6, 3
    st = PositionStore(tmp_path / "s").create(
        n, typical_fields(d=d, K=K), model="m", condition="masked", K=K, seed=7, extra={"note": "x"})
    rng = np.random.default_rng(0)
    h = rng.standard_normal((n, d)).astype(np.float32)
    ids = rng.integers(0, 100, (n, K)).astype(np.int32)
    st.append(h=h[:4], topk_idx=ids[:4], pos=np.arange(4))
    st.append(h=h[4:7], topk_idx=ids[4:7], pos=np.arange(4, 7))
    with pytest.raises(ValueError):
        st.finalize()
    st.write(np.array([9, 7, 8]), h=h[[9, 7, 8]], topk_idx=ids[[9, 7, 8]], pos=np.array([9, 7, 8]))
    assert st.finalize() == n
    with pytest.raises(FileExistsError):
        PositionStore(tmp_path / "s").create(n, typical_fields(d=d, K=K))

    r = PositionStore.open(tmp_path / "s")
    assert r.meta["model"] == "m" and r.meta["condition"] == "masked" and r.meta["K"] == K
    assert r.meta["seed"] == 7 and r.meta["extra"] == {"note": "x"} and r.meta["complete"]
    assert r.n_written == n and r.check() == n
    assert r["h"].dtype == np.float16
    hr = r.get("h")
    assert hr.dtype == np.float32 and np.allclose(hr, h, atol=2e-3)
    assert np.array_equal(r.get("topk_idx"), ids) and r.get("pos").tolist() == list(range(n))
    assert r.get("h", slice(2, 5)).shape == (3, d)
    assert as_fp32(r["pos"]).dtype == np.int16
    with pytest.raises(PermissionError):
        r.write(0, pos=np.zeros(1))


def test_position_store_slice_and_torch(tmp_path):
    import torch
    st = PositionStore(tmp_path / "t").create(6, {"x": ((2,), "float16"), "e": ((), "float32")})
    st.write(slice(2, 4), x=torch.ones(2, 2, dtype=torch.bfloat16), e=torch.tensor([1.0, 2.0]))
    st.write(torch.tensor([0, 1]), x=np.zeros((2, 2)), e=np.zeros(2))
    st.flush()
    r = PositionStore.open(tmp_path / "t", mode="r+")
    assert r.n_written == 4 and r.written_mask().tolist() == [1, 1, 1, 1, 0, 0]
    r.append(x=np.full((2, 2), 3.0), e=np.array([5.0, 6.0]))
    assert r.finalize() == 6
    assert r.get("e").tolist() == [0, 0, 1, 2, 5, 6]


@pytest.mark.skipif(not os.environ.get("RG_NETWORK_TESTS"), reason="set RG_NETWORK_TESTS=1")
def test_load_wic_network(tmp_path):  # pragma: no cover
    recs = D.load_wic("validation", data_dir=tmp_path)
    assert len(recs) == 638 and set(r["label"] for r in recs) == {0, 1}

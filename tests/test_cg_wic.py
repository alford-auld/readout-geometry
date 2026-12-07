"""codebook_geometry.wic: target alignment, lemma blocks, shuffled contexts, within-type pairs."""
from __future__ import annotations

import re

import numpy as np
import pytest

from codebook_geometry.wic import (SP, TypeOcc, align_target, block_occurrences, matched_reference_pairs,
                                   prompt_offsets, select_blocks, shuffled_occurrences, within_type_pairs,
                                   words_from_tokens)


class FakeTokenizer:
    """SentencePiece-like toy: words split into <= 4-char pieces, first piece gets "▁"; punctuation
    is its own "▁"-less piece; words in ``bare`` are emitted as a bare "▁" + the word (offset of the
    bare piece points at the word's first character, as the real T5 tokenizer does); EOS last."""

    def __init__(self, bare=()):
        self.vocab: dict[str, int] = {"</s>": 1}
        self.bare = set(bare)

    def _id(self, t):
        return self.vocab.setdefault(t, len(self.vocab) + 1)

    def __call__(self, text, return_offsets_mapping=False):
        toks, offs = [], []
        for m in re.finditer(r"[A-Za-z']+|[^\sA-Za-z']", text):
            w, s = m.group(0), m.start()
            if not re.match(r"[A-Za-z']", w):
                toks.append(w)
                offs.append((s, s + len(w)))
                continue
            if w in self.bare:
                toks += [SP, w]
                offs += [(s, s + 1), (s, s + len(w))]
                continue
            for k in range(0, len(w), 4):
                toks.append((SP if k == 0 else "") + w[k:k + 4])
                offs.append((s + k, s + min(k + 4, len(w))))
        toks.append("</s>")
        offs.append((0, 0))
        out = {"input_ids": [self._id(t) for t in toks]}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out

    def convert_ids_to_tokens(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return [inv[int(i)] for i in ids]


def test_align_single_and_multipiece_with_prefix():
    tok = FakeTokenizer()
    s = "The killings were bad."
    st, en = 4, 12
    p, ps, pe = prompt_offsets("paraphrase_reword", s, st, en)
    assert p[ps:pe] == "killings"
    sp = align_target(tok, p, ps, pe)
    assert sp.ok and sp.decoded == "killings" and len(sp.positions) == 2
    toks = tok.convert_ids_to_tokens(tok(p)["input_ids"])
    assert toks[sp.first] == SP + "kill" and toks[sp.positions[1]] == "ings"
    # same piece pattern in the bare sentence, shifted by the prefix
    sp0 = align_target(tok, s, st, en)
    assert sp0.ok and sp.first - sp0.first == len(tok(p)["input_ids"]) - len(tok(s)["input_ids"])


def test_align_failures():
    tok = FakeTokenizer()
    s = "Drunken driving kills."
    assert align_target(tok, s, 16, 21).ok                       # "kills"
    bad = align_target(tok, s, 17, 21)                           # "ills": piece runs past the target
    assert not bad.ok and bad.reason == "span_mismatch"
    assert align_target(tok, s, 5, 5).reason == "bad_offsets"
    ids = tok(s)["input_ids"]
    assert align_target(tok, s, 16, 21, input_ids=ids[:-1]).reason == "ids_mismatch"
    assert align_target(tok, s, 16, 21, input_ids=ids).ok


def test_align_skips_bare_piece():
    tok = FakeTokenizer(bare={"he"})
    s = '"Yes", he said.'
    st = s.index("he")
    sp = align_target(tok, s, st, st + 2)
    toks = tok.convert_ids_to_tokens(tok(s)["input_ids"])
    assert sp.ok and toks[sp.first] == "he" and toks[sp.first - 1] == SP


def test_align_real_t5_tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("google/flan-t5-base", local_files_only=True)
    except Exception:
        pytest.skip("flan-t5-base tokenizer not cached")
    s = '"Unbelievable", he said; this pipe admits air.'
    p, ps, pe = prompt_offsets("translate_de", s, s.index("he"), s.index("he") + 2)
    sp = align_target(tok, p, ps, pe)
    assert sp.ok and sp.decoded == "he"
    st = s.index("admits")
    p, ps, pe = prompt_offsets("paraphrase_reword", s, st, st + 6)
    sp = align_target(tok, p, ps, pe, tok(p)["input_ids"])
    assert sp.ok and sp.decoded.lower() == "admits"


def _records():
    """Synthetic WiC records: lemmas a..f with both labels, distinct sentences; lemma g shares a
    sentence between its only same/diff records; one record with unverified offsets."""
    recs, idx = [], 0

    def rec(word, s1, s2, label, ok=True):
        nonlocal idx
        i1, i2 = s1.index(word), s2.index(word)
        r = {"word": word, "sentence1": s1, "sentence2": s2, "label": label, "start1": i1, "end1": i1 + len(word),
             "start2": i2, "end2": i2 + len(word), "idx": idx, "offsets_ok1": ok, "offsets_ok2": True}
        idx += 1
        return r

    for w in ["bank", "plant", "spring", "bat", "pitch", "seal"]:
        for k in range(2):
            recs.append(rec(w, f"The {w} was here {k} one.", f"A {w} stood there {k} two.", 1))
            recs.append(rec(w, f"My {w} went away {k} three.", f"Every {w} is fine {k} four.", 0))
    recs.append(rec("rock", "The rock fell.", "A rock band.", 1))
    recs.append(rec("rock", "The rock fell.", "Rock the boat rock.", 0))
    recs.append(rec("bank", "The bank is bad x.", "A bank thing y.", 1, ok=False))
    return recs


def test_select_blocks_balanced_distinct_nested():
    tok = FakeTokenizer()
    recs = _records()
    blocks, rep = select_blocks(recs, tok, seed=0, check_tasks=("paraphrase_reword", "translate_de"))
    assert rep["alignment_failures"] == {"offsets_not_verified": 1}
    assert rep["lemmas_both_labels"] == 7 and rep["lemmas_dropped_shared_sentence"] == 1
    assert len(blocks) == 6 and {b.lemma for b in blocks} == {"bank", "plant", "spring", "bat", "pitch", "seal"}
    for b in blocks:
        assert b.same["label"] == 1 and b.diff["label"] == 0 and b.same["word"] == b.diff["word"] == b.lemma
        sents = [b.same["sentence1"], b.same["sentence2"], b.diff["sentence1"], b.diff["sentence2"]]
        assert len(set(sents)) == 4
    o2, o6 = block_occurrences(blocks, 2), block_occurrences(blocks, 6)
    assert len(o2) == 4 and len(o6) == 12 and [o.key for o in o2] == [o.key for o in o6[:4]]
    assert len(block_occurrences(blocks, 3)) == 8                  # ceil(3/2) blocks
    assert [o.slot for o in o6[:4]] == [0, 1, 2, 3] and [o.label for o in o6[:4]] == [1, 1, 0, 0]
    for o in o6:
        assert o.sentence[o.start:o.end] == o.surface == o.lemma
    # deterministic
    b2, _ = select_blocks(recs, tok, seed=0, check_tasks=("paraphrase_reword",))
    assert [(b.lemma, b.same["idx"], b.diff["idx"]) for b in b2] == [(b.lemma, b.same["idx"], b.diff["idx"]) for b in blocks]


def test_shuffled_occurrences():
    tok = FakeTokenizer()
    recs = _records()
    blocks, _ = select_blocks(recs, tok, seed=0)
    occ = block_occurrences(blocks, 4)
    sh = shuffled_occurrences(occ, recs, tok, seed=3)
    assert len(sh) == len(occ)
    for o, s in zip(occ, sh):
        assert s.condition == "shuffled" and s.key.startswith("shuf3-") and s.block == o.block and s.slot == o.slot
        assert s.sentence[s.start:s.end] == o.surface
        assert s.host["lemma"] != o.lemma and s.sentence != o.sentence
        assert align_target(tok, *prompt_offsets("paraphrase_reword", s.sentence, s.start, s.end)).ok
    # nested: the plan of a block does not depend on which other blocks are requested
    sh2 = shuffled_occurrences(occ[4:], recs, tok, seed=3)
    assert [s.sentence for s in sh2] == [s.sentence for s in sh[4:]]


def test_words_from_tokens():
    toks = ["▁Express", ":", "▁The", "▁kill", "ings", "▁were", "▁", "he", "▁bad", "-", "ish", ".", "</s>"]
    pt = np.array([1, 1] + [0] * 10 + [2])
    ws = words_from_tokens(toks, pt)
    assert [w["word"] for w in ws] == ["the", "killings", "were", "he", "bad", "ish"]
    assert ws[1]["positions"] == [3, 4] and ws[3]["positions"] == [7] and ws[3]["first"] == 7
    assert [w["index"] for w in ws] == list(range(6))
    assert [w["word"] for w in words_from_tokens(toks, None, prefix_len=2)] == [w["word"] for w in ws]
    # trailing punctuation does not glue onto the word
    toks2 = ["▁Any", "▁certain", "▁assumptions", ".", "</s>"]
    assert [w["word"] for w in words_from_tokens(toks2, None, 0)] == ["any", "certain", "assumptions"]


def test_within_type_pairs_and_reference():
    occs = [TypeOcc("s1", 3, "bank", 1), TypeOcc("s2", 5, "bank", 3), TypeOcc("s3", 4, "bank", 2),
            TypeOcc("s4", 2, "bank", 0), TypeOcc("s1", 6, "bank", 4),
            TypeOcc("s2", 4, "river", 2), TypeOcc("s2", 9, "money", 7), TypeOcc("s3", 7, "river", 5),
            TypeOcc("s5", 3, "money", 1)]
    pairs = within_type_pairs(occs, n_cross=2, seed=0)
    for p in pairs:
        a, b = occs[p["a"]], occs[p["b"]]
        assert a.word == b.word and a.sid != b.sid
        assert all(occs[c].sid not in (a.sid, b.sid) and occs[c].word == a.word for c in p["cross"])
        assert len({occs[c].sid for c in p["cross"]}) == len(p["cross"]) <= 2
    bank = [p for p in pairs if p["word"] == "bank"]
    assert len(bank) == 9          # 5 occurrences in 4 sentences; the two in s1 never pair
    capped = within_type_pairs(occs, max_pairs_per_type=2, seed=0)
    assert sum(p["word"] == "bank" for p in capped) == 2
    filt = within_type_pairs(occs, pair_filter=lambda a, b: "s4" in (a.sid, b.sid))
    assert all("s4" in (occs[p["a"]].sid, occs[p["b"]].sid) for p in filt)
    # reference: pair (s1 bank@1, s2 bank@3): different word in s2 nearest to spos 3 -> river (2) vs money (7)
    p = next(p for p in pairs if (occs[p["a"]].sid, occs[p["b"]].sid) == ("s1", "s2"))
    ref = matched_reference_pairs([p], occs, seed=0)[0]
    X = occs[ref["x"]]
    assert X.sid == "s2" and X.word == "river" and ref["dpos_match"] == 1
    assert all(occs[c].word == "river" and occs[c].sid not in ("s1", "s2") for c in ref["cross_x"])
    # without recurring types in b's sentence -> no reference
    lonely = [TypeOcc("a", 1, "w", 0), TypeOcc("b", 1, "w", 0), TypeOcc("b", 2, "z", 1)]
    pr = within_type_pairs(lonely)
    assert matched_reference_pairs(pr, lonely)[0]["x"] is None
    assert matched_reference_pairs(pr, lonely, require_recurring=False)[0]["x"] == 2

"""Data layer of the readout-geometry study (spec v0.2, sections 2.5, 4, E1/E2).

Contents
--------
English contexts   ``english_sentences``: 50k FineWeb-Edu sentences, cached as a text file.
Encoding           ``encode_sentences`` -> ``Encoded``: token ids plus per-token bookkeeping
                   (special / word-initial / word index / lowercased surface word).
Positions          ``sample_positions`` -> ``Positions``: the studied (sentence, token position) pairs.
Batches            ``masked_batches`` / ``visible_batches`` / ``shuffled_context_batches``: one studied
                   position per row, all three with the same row order (row ``i`` of every iterator is
                   ``positions[i]``), so results can be matched row by row and written to a
                   ``readout_geometry.cache.PositionStore`` at index ``batch["row"]``.
Frequencies        ``token_counts``, ``log_frequency``.
WiC                ``load_wic``, ``wic_token_positions`` -> ``WiCPositions``, ``wic_batches``.
WordNet            ``wordnet_sense_count``, ``vocab_sense_counts``.

Conventions
-----------
* Token positions are indices into the tokenized sequence *including* the leading ``[CLS]``.
* "Special" means a token added by the tokenizer (``[CLS]``, ``[SEP]``), i.e. ``word_ids()[i] is None``.
* "Word-initial" means the first sub-token of a word as defined by the fast tokenizer's
  ``word_ids()`` (BERT pre-tokenization: whitespace and punctuation split words, so ``don't`` is the
  three words ``don ' t``).
* Batch tensors are padded on the right with the tokenizer's pad id; ``attention_mask`` is 1 on real
  tokens.

All functions are deterministic given their ``seed`` arguments.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

DEFAULT_DATA_DIR = "data/rg"

# --------------------------------------------------------------------------------------------
# English sentences (FineWeb-Edu)
# --------------------------------------------------------------------------------------------

_URLISH = re.compile(r"https?:|www\.|\.com\b|\.org\b|@|\|")
_WS = re.compile(r"\s+")


def _sentence_ok(s: str, min_words: int, max_words: int) -> bool:
    n_words = len(s.split(" "))
    if not (min_words <= n_words <= max_words):
        return False
    chars = s.replace(" ", "")
    if not chars:
        return False
    n_ascii = sum(c.isascii() for c in chars)
    n_alpha = sum(c.isalpha() for c in chars)
    if n_ascii < 0.98 * len(chars) or n_alpha < 0.7 * len(chars):
        return False
    if not (s[0].isupper() or s[0] in "\"'(“"):
        return False
    if s[-1] not in ".!?\"'”)":
        return False
    return _URLISH.search(s) is None


def english_sentences(n: int = 50_000, seed: int = 0, data_dir: str | Path = DEFAULT_DATA_DIR,
                      max_per_doc: int = 5, min_words: int = 8, max_words: int = 40) -> list[str]:
    """Return ``n`` English sentences from FineWeb-Edu, building and caching them on first call.

    Cache: ``<data_dir>/english_n{n}_seed{seed}.txt`` (one sentence per line, UTF-8) and a ``.json``
    sidecar with the build parameters and source. If the file exists it is read and returned as is.

    Build (needs network):
      1. Fetch one ~100M-character part of FineWeb-Edu ``sample/10BT`` (the first row groups of shard
         ``000``, in file order) with ``phase_encoder.data.RawCorpus`` into ``<data_dir>/raw``
         (HTTP range reads; nothing goes to the HF cache). Further parts are fetched only if the
         first one does not yield ``n`` sentences.
      2. Split each document with ``phase_encoder.data.split_sentences``; collapse whitespace.
      3. Keep a sentence if it has ``min_words``..``max_words`` whitespace words, at least 98% of its
         non-space characters are ASCII and 70% are letters, starts with an upper-case letter or an
         opening quote/bracket, ends with ``. ! ?`` or a closing quote/bracket, and contains no
         URL/e-mail/table markers.
      4. Visit documents in a random order (``numpy.random.default_rng(seed)``), take at most
         ``max_per_doc`` randomly chosen qualifying sentences per document, skip sentences whose
         lower-cased form was already taken, and stop at ``n``.
      5. Delete ``<data_dir>/raw``.

    The returned list is in selection order (documents in random order), which is itself random;
    no further shuffling is needed. Deterministic given ``seed`` and the (fixed) source shard.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"english_n{n}_seed{seed}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").split("\n")[:n]

    from phase_encoder.data import HF_REPO, HF_SHARDS, RawCorpus, log, split_sentences

    raw_dir = data_dir / "raw"
    rng = np.random.default_rng(seed)
    out: list[str] = []
    seen: set[str] = set()
    n_docs_used = n_docs_seen = 0
    t0 = time.time()
    try:
        raw = RawCorpus(raw_dir)
        for docs in _iter_parts(raw):
            n_docs_seen += len(docs)
            for d in rng.permutation(len(docs)):
                sents = [_WS.sub(" ", s).strip() for s in split_sentences(docs[d])]
                sents = [s for s in sents if _sentence_ok(s, min_words, max_words)]
                if not sents:
                    continue
                took = 0
                for j in rng.permutation(len(sents)):
                    key = sents[j].lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(sents[j])
                    took += 1
                    if took >= max_per_doc or len(out) >= n:
                        break
                n_docs_used += took > 0
                if len(out) >= n:
                    break
            log(f"english_sentences: {len(out)}/{n} sentences from {n_docs_used} docs "
                f"({n_docs_seen} docs read), {time.time() - t0:.0f}s")
            if len(out) >= n:
                break
        parts = raw.state["parts"]
    finally:
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(out), encoding="utf-8")
    os.replace(tmp, path)
    path.with_suffix(".json").write_text(json.dumps({
        "source": f"hf://datasets/{HF_REPO}/{HF_SHARDS[0]} (first row groups, file order)",
        "parts": parts, "n": n, "seed": seed, "max_per_doc": max_per_doc,
        "min_words": min_words, "max_words": max_words,
        "docs_used": int(n_docs_used), "docs_read": int(n_docs_seen),
    }, indent=1))
    return out


def _iter_parts(raw) -> Iterator[list[str]]:
    """Yield the documents of each fetched part as one list (so document order is shuffled per part)."""
    import pyarrow.parquet as pq

    k = 0
    while True:
        if k >= len(raw.state["parts"]):
            raw.fetch_part()
        yield pq.read_table(raw.dir / raw.state["parts"][k]["file"]).column("text").to_pylist()
        k += 1


# --------------------------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------------------------

@dataclass
class EncodedSentence:
    """One tokenized sentence. All arrays have length ``L`` (number of tokens incl. [CLS]/[SEP]).

    input_ids     int32  token ids
    special       bool   True for tokens added by the tokenizer ([CLS], [SEP])
    word_initial  bool   True for the first sub-token of a word (``word_ids`` changes); False on specials
    word_idx      int32  word index from ``word_ids()``, -1 on specials
    words         list[str] lowercased surface word (original text of the whole word the token belongs
                  to, cut out by character offsets); "" on specials
    offsets       (L, 2) int32 character span of each token in the sentence text ((0, 0) on specials)
    truncated     bool   the sentence was cut at ``max_len``
    """
    input_ids: np.ndarray
    special: np.ndarray
    word_initial: np.ndarray
    word_idx: np.ndarray
    words: list[str]
    offsets: np.ndarray
    truncated: bool = False

    def __len__(self) -> int:
        return len(self.input_ids)


@dataclass
class Encoded:
    """A tokenized sentence collection: ``sentences[i]`` is sentence ``i`` (its ``sent_id``)."""
    sentences: list[EncodedSentence]
    mask_id: int
    pad_id: int
    vocab_size: int

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, i: int) -> EncodedSentence:
        return self.sentences[i]

    def lengths(self) -> np.ndarray:
        return np.array([len(s) for s in self.sentences], dtype=np.int64)


def _encode_one(enc, b: int, text: str, max_len: int) -> EncodedSentence:
    ids = np.asarray(enc["input_ids"][b], dtype=np.int32)
    wids = enc.word_ids(b)
    offs = enc["offset_mapping"][b]
    L = len(ids)
    special = np.array([w is None for w in wids], dtype=bool)
    word_idx = np.array([-1 if w is None else w for w in wids], dtype=np.int32)
    word_initial = np.zeros(L, dtype=bool)
    prev = None
    span: dict[int, list[int]] = {}
    for i, w in enumerate(wids):
        if w is not None:
            word_initial[i] = w != prev
            s, e = offs[i]
            if w in span:
                span[w][0] = min(span[w][0], s)
                span[w][1] = max(span[w][1], e)
            else:
                span[w] = [s, e]
        prev = w
    # strip: byte-level BPE offsets may include the leading space of a word (no-op for WordPiece)
    words = ["" if w is None else text[span[w][0]:span[w][1]].strip().lower() for w in wids]
    return EncodedSentence(ids, special, word_initial, word_idx, words,
                           np.asarray(offs, dtype=np.int32).reshape(L, 2))


def encode_sentences(tokenizer, sentences: list[str], max_len: int = 64,
                     chunk: int = 2048) -> Encoded:
    """Tokenize ``sentences`` with a HF *fast* tokenizer (adds [CLS]/[SEP], truncates to ``max_len``).

    Returns an ``Encoded`` whose ``sentences[i]`` is an ``EncodedSentence`` (see there) for
    ``sentences[i]``. Word bookkeeping comes from ``word_ids()`` and ``offset_mapping``:
    a token is word-initial iff its word id differs from the previous token's; its surface word is the
    lowercased character span of all tokens sharing its word id. Sentences longer than ``max_len``
    tokens are truncated (``[SEP]`` kept) and flagged ``truncated``.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("encode_sentences needs a fast tokenizer (word_ids / offsets)")
    out: list[EncodedSentence] = []
    for c in range(0, len(sentences), chunk):
        part = sentences[c:c + chunk]
        enc = tokenizer(part, truncation=True, max_length=max_len, return_offsets_mapping=True,
                        return_overflowing_tokens=False, add_special_tokens=True)
        for b, text in enumerate(part):
            es = _encode_one(enc, b, text, max_len)
            if len(es) >= max_len:
                # cheap exact check: re-tokenize without truncation
                es.truncated = len(tokenizer(text, add_special_tokens=True)["input_ids"]) > max_len
            out.append(es)
    return Encoded(out, int(tokenizer.mask_token_id), int(tokenizer.pad_token_id), len(tokenizer))


def pad_batch(seqs: list[np.ndarray], pad_id: int, return_tensors: str = "pt"):
    """Right-pad 1-D id arrays to a common length.

    Returns ``(input_ids, attention_mask)`` of shape (B, max_len), int64; as torch tensors if
    ``return_tensors == "pt"`` else numpy arrays.
    """
    B = len(seqs)
    L = max((len(s) for s in seqs), default=0)
    ids = np.full((B, L), pad_id, dtype=np.int64)
    am = np.zeros((B, L), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        am[i, :len(s)] = 1
    if return_tensors == "pt":
        import torch
        return torch.from_numpy(ids), torch.from_numpy(am)
    return ids, am


# --------------------------------------------------------------------------------------------
# Positions and batches
# --------------------------------------------------------------------------------------------

@dataclass
class Positions:
    """The studied (sentence, position) pairs, one entry per row of every batch iterator.

    sent_id       int32  index into ``Encoded.sentences``
    pos           int32  token index in that sentence (never a special token)
    orig_id       int32  original token id at ``pos``
    word_initial  bool   ``EncodedSentence.word_initial[pos]``
    Row order is sentence-major (all positions of sentence 0 in ascending ``pos``, then sentence 1, ...).
    """
    sent_id: np.ndarray
    pos: np.ndarray
    orig_id: np.ndarray
    word_initial: np.ndarray

    def __len__(self) -> int:
        return len(self.sent_id)

    def subset(self, idx) -> "Positions":
        """Rows ``idx`` (any numpy index), in the given order."""
        return Positions(self.sent_id[idx], self.pos[idx], self.orig_id[idx], self.word_initial[idx])


def sample_positions(encoded: Encoded, per_sentence: int = 4, seed: int = 0,
                     word_initial_only: bool = False) -> Positions:
    """Choose up to ``per_sentence`` distinct non-special token positions per sentence, uniformly.

    Candidates are all non-special tokens, or only word-initial ones if ``word_initial_only``.
    Sentences with fewer candidates contribute all of them. Uses ``numpy.random.default_rng(seed)``,
    sentences visited in order, so the result is a deterministic function of (encoded, per_sentence,
    seed, word_initial_only). Within a sentence positions are returned in ascending order.
    Spec section 4 asks for about 15% of positions per sentence; with sentences of ~25-35 tokens,
    ``per_sentence=4`` is ~12-16%.
    """
    rng = np.random.default_rng(seed)
    S, P, O, W = [], [], [], []
    for i, s in enumerate(encoded.sentences):
        cand = ~s.special
        if word_initial_only:
            cand &= s.word_initial
        cand = np.flatnonzero(cand)
        k = min(per_sentence, len(cand))
        if k == 0:
            continue
        chosen = np.sort(rng.choice(cand, size=k, replace=False))
        S.append(np.full(k, i, dtype=np.int32))
        P.append(chosen.astype(np.int32))
        O.append(s.input_ids[chosen].astype(np.int32))
        W.append(s.word_initial[chosen])
    if not S:
        e = np.zeros(0, dtype=np.int32)
        return Positions(e, e.copy(), e.copy(), np.zeros(0, dtype=bool))
    return Positions(np.concatenate(S), np.concatenate(P), np.concatenate(O), np.concatenate(W))


def _to(x: np.ndarray, return_tensors: str):
    if return_tensors == "pt":
        import torch
        return torch.from_numpy(np.ascontiguousarray(x))
    return x


def _batches(encoded: Encoded, positions: Positions, mode: str, batch_size: int,
             return_tensors: str, host: tuple[np.ndarray, np.ndarray] | None = None) -> Iterator[dict]:
    n = len(positions)
    for b0 in range(0, n, batch_size):
        rows = np.arange(b0, min(b0 + batch_size, n))
        seqs, pos = [], np.empty(len(rows), dtype=np.int64)
        for j, r in enumerate(rows):
            if host is None:
                s = encoded.sentences[positions.sent_id[r]]
                p = int(positions.pos[r])
                ids = s.input_ids.copy()
                if ids[p] != positions.orig_id[r]:
                    raise ValueError(f"row {r}: positions do not match encoded (orig_id differs)")
                if mode == "masked":
                    ids[p] = encoded.mask_id
            else:
                s = encoded.sentences[host[0][r]]
                p = int(host[1][r])
                ids = s.input_ids.copy()
                ids[p] = positions.orig_id[r]
            seqs.append(ids)
            pos[j] = p
        input_ids, am = pad_batch(seqs, encoded.pad_id, return_tensors)
        batch = {
            "input_ids": input_ids,
            "attention_mask": am,
            "pos": _to(pos, return_tensors),
            "sent_id": _to(positions.sent_id[rows].astype(np.int64), return_tensors),
            "orig_id": _to(positions.orig_id[rows].astype(np.int64), return_tensors),
            "word_initial": _to(positions.word_initial[rows].copy(), return_tensors),
            "row": _to(rows.astype(np.int64), return_tensors),
        }
        if host is not None:
            batch["host_sent_id"] = _to(host[0][rows].astype(np.int64), return_tensors)
        yield batch


def masked_batches(encoded: Encoded, positions: Positions, batch_size: int = 64,
                   return_tensors: str = "pt") -> Iterator[dict]:
    """Masked condition (spec 2.5): row ``i`` is sentence ``positions.sent_id[i]`` with exactly one
    token, at ``positions.pos[i]``, replaced by ``[MASK]``; everything else is the original input.

    Rows follow ``positions`` order, ``batch_size`` rows per batch (last batch may be smaller).
    Each batch is a dict (torch tensors if ``return_tensors == "pt"``, else numpy):
      input_ids       (B, L) int64, right-padded
      attention_mask  (B, L) int64
      pos             (B,) int64  index of the studied position in each row
      sent_id         (B,) int64
      orig_id         (B,) int64  original token id at ``pos`` (the masked-out token)
      word_initial    (B,) bool
      row             (B,) int64  global row index = index into ``positions`` (use for cache writes)
    Rows of one sentence are consecutive (positions are sentence-major), so a batch typically holds
    several copies of the same sentence, each with a different single mask.
    """
    return _batches(encoded, positions, "masked", batch_size, return_tensors)


def visible_batches(encoded: Encoded, positions: Positions, batch_size: int = 64,
                    return_tensors: str = "pt") -> Iterator[dict]:
    """Visible condition (spec 2.5): same rows, order and fields as ``masked_batches`` but with the
    input left intact (``input_ids[i, pos[i]] == orig_id[i]``).

    Rows of the same sentence are identical inputs here; a caller may run each sentence once and
    gather the positions instead, as long as results are stored by ``row``.
    """
    return _batches(encoded, positions, "visible", batch_size, return_tensors)


def shuffled_context_plan(encoded: Encoded, positions: Positions, seed: int = 0,
                          match_word_initial: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Host sentence and host position for each studied row of the shuffled-context control.

    For row ``i`` (studied token ``orig_id[i]`` from sentence ``sent_id[i]``): the host sentence is
    drawn uniformly from all sentences other than ``sent_id[i]``; the host position is drawn uniformly
    from the host's non-special positions, restricted to positions with the same word-initial flag as
    the studied position when ``match_word_initial`` and the host has any (so ``##`` continuation
    pieces land on continuation slots and word-initial tokens on word starts). Uses
    ``numpy.random.default_rng(seed)``, rows in order. Returns ``(host_sent_id, host_pos)``, int32.
    """
    rng = np.random.default_rng(seed)
    S = len(encoded)
    if S < 2:
        raise ValueError("shuffled context needs at least two sentences")
    ns_cand = [np.flatnonzero(~s.special) for s in encoded.sentences]
    wi_cand = [np.flatnonzero(~s.special & s.word_initial) for s in encoded.sentences]
    co_cand = [np.flatnonzero(~s.special & ~s.word_initial) for s in encoded.sentences]
    hs = np.empty(len(positions), dtype=np.int32)
    hp = np.empty(len(positions), dtype=np.int32)
    for i in range(len(positions)):
        own = int(positions.sent_id[i])
        while True:
            h = int(rng.integers(S - 1))
            h += h >= own
            if len(ns_cand[h]):
                break
        cand = ns_cand[h]
        if match_word_initial:
            c2 = wi_cand[h] if positions.word_initial[i] else co_cand[h]
            if len(c2):
                cand = c2
        hs[i] = h
        hp[i] = cand[rng.integers(len(cand))]
    return hs, hp


def shuffled_context_batches(encoded: Encoded, positions: Positions, batch_size: int = 64, seed: int = 0,
                             match_word_initial: bool = True, return_tensors: str = "pt") -> Iterator[dict]:
    """Shuffled-context control of E2 (spec 2.6), visible condition only.

    Row ``i``: take the host sentence and position from ``shuffled_context_plan(encoded, positions,
    seed, match_word_initial)``, copy the host sentence, and overwrite the token at the host position
    with the studied token ``positions.orig_id[i]``. Nothing is masked. The studied token thus appears
    in an unrelated context; its hidden state at ``pos`` is grouped by ``orig_id`` exactly like the
    visible condition. (A masked variant would not depend on the studied token at all, so none is
    offered.)

    Same rows, order and fields as ``visible_batches``, except:
      pos           position of the inserted token in the *host* sentence
      sent_id       the studied pair's original sentence (as in the other iterators, for matching)
      host_sent_id  (B,) int64, the sentence whose context surrounds the token (never == sent_id)
    ``input_ids[i, pos[i]] == orig_id[i]`` holds for every row.
    """
    host = shuffled_context_plan(encoded, positions, seed, match_word_initial)
    return _batches(encoded, positions, "shuffled", batch_size, return_tensors, host=host)


# --------------------------------------------------------------------------------------------
# Frequencies
# --------------------------------------------------------------------------------------------

def token_counts(encoded: Encoded, vocab_size: int | None = None, include_special: bool = False) -> np.ndarray:
    """Occurrence count of every token id over all (non-special, unless ``include_special``) tokens of
    ``encoded``. Returns int64 array of length ``vocab_size`` (default ``encoded.vocab_size``)."""
    V = vocab_size or encoded.vocab_size
    parts = [s.input_ids if include_special else s.input_ids[~s.special] for s in encoded.sentences]
    ids = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    return np.bincount(ids, minlength=V)[:V].astype(np.int64)


def log_frequency(counts: np.ndarray, add: float = 1.0) -> np.ndarray:
    """Natural-log relative frequency with add-``add`` smoothing:
    ``log((counts + add) / (counts.sum() + add * len(counts)))``, float64."""
    c = counts.astype(np.float64)
    return np.log((c + add) / (c.sum() + add * len(c)))


# --------------------------------------------------------------------------------------------
# WiC
# --------------------------------------------------------------------------------------------

WIC_HUB_ID = "aps/super_glue"   # the canonical "super_glue" id redirects here; parquet, no script
WIC_CONFIG = "wic"


def _verify_offsets(word: str, sentence: str, start: int, end: int) -> bool:
    """True if ``sentence[start:end]`` is one word that is a form of ``word`` (same string, shared
    3-letter prefix, starts with ``word``, or ``word`` is among WordNet's morphy
    lemma candidates for it, e.g. fell -> fall)."""
    if not (0 <= start < end <= len(sentence)):
        return False
    form = sentence[start:end].lower()
    w = word.lower()
    if not re.fullmatch(r"[a-z][a-z'\-]*", form):
        return False
    if start > 0 and sentence[start - 1].isalpha():
        return False
    if end < len(sentence) and sentence[end].isalpha() and not sentence[end:end + 3].lower() == "n't":
        return False
    if form == w or form[:3] == w[:3] or form.startswith(w):
        return True
    try:
        from nltk.corpus import wordnet as wn
        return any(w in wn._morphy(form, p) for p in ("n", "v", "a", "r"))
    except Exception:
        return False


def load_wic(split: str = "train", data_dir: str | Path = DEFAULT_DATA_DIR) -> list[dict]:
    """Word-in-Context (Pilehvar & Camacho-Collados, 2019) as distributed in SuperGLUE.

    ``split``: "train" (5,428 pairs) or "validation" (alias "dev", 638 pairs). The test split has no
    labels and is not supported.

    Source: HF hub dataset ``aps/super_glue`` config ``wic`` (parquet; loaded with ``datasets``, no
    remote code). Cached on first call as ``<data_dir>/wic/<split>.jsonl``; the ``datasets`` download
    goes to a temporary cache under ``<data_dir>`` that is deleted afterwards (as are the
    metadata entries it creates in the global HF hub cache).

    Each record is a dict:
      word        target lemma (str)
      pos_tag     None: the SuperGLUE release drops the N/V tag of the original WiC
      sentence1, sentence2
      label       1 = same sense, 0 = different sense
      start1, end1, start2, end2   character offsets of the target in each sentence (end exclusive)
      idx         index within the split
      offsets_ok1, offsets_ok2     the span is a single word that is a form of ``word`` (see
                  ``_verify_offsets``: identical, same 3-letter prefix, or ``word`` among
                  WordNet's morphy candidates)
    """
    split = {"dev": "validation"}.get(split, split)
    if split not in ("train", "validation"):
        raise ValueError(f"unsupported WiC split {split!r}")
    data_dir = Path(data_dir)
    path = data_dir / "wic" / f"{split}.jsonl"
    if path.exists():
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from datasets import load_dataset

    tmp_cache = data_dir / "_hf_tmp"
    from huggingface_hub.constants import HF_HUB_CACHE
    hub_entries = [Path(HF_HUB_CACHE) / f"datasets--{WIC_HUB_ID.replace('/', '--')}",
                   Path(HF_HUB_CACHE) / "datasets--super_glue"]
    preexisting = {e for e in hub_entries if e.exists()}
    try:
        ds = load_dataset(WIC_HUB_ID, WIC_CONFIG, split=split, cache_dir=str(tmp_cache))
        assert ds.features["label"].names == ["False", "True"], ds.features["label"]
        rows = ds.to_list()
    finally:
        shutil.rmtree(tmp_cache, ignore_errors=True)
        for e in hub_entries:  # small metadata entries datasets leaves in the global hub cache
            if e not in preexisting:
                shutil.rmtree(e, ignore_errors=True)
    recs = []
    for r in rows:
        rec = {
            "word": r["word"], "pos_tag": None,
            "sentence1": r["sentence1"], "sentence2": r["sentence2"],
            "label": int(r["label"]),
            "start1": int(r["start1"]), "end1": int(r["end1"]),
            "start2": int(r["start2"]), "end2": int(r["end2"]),
            "idx": int(r["idx"]),
        }
        rec["offsets_ok1"] = _verify_offsets(rec["word"], rec["sentence1"], rec["start1"], rec["end1"])
        rec["offsets_ok2"] = _verify_offsets(rec["word"], rec["sentence2"], rec["start2"], rec["end2"])
        recs.append(rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return recs


@dataclass
class WiCPositions:
    """Tokenized WiC pairs. Pair ``k`` (``records[k]``) occupies sentences ``2k`` (sentence1) and
    ``2k+1`` (sentence2) of ``encoded``; arrays below are indexed by pair, with a trailing axis of 2
    for the two occurrences where applicable.

    encoded       ``Encoded`` with 2 * n_pairs sentences
    first         (n, 2) int32  token index of the FIRST subword of the target in each sentence (-1 if
                  not found)
    subwords      list of n pairs of lists: all token indices covering the target's character span
    n_subwords    (n, 2) int32
    surface       list of n (str, str): lowercased target surface form (``sentence[start:end].lower()``)
    same_surface  (n,) bool  both surface forms identical
    label         (n,) int32 1 = same sense
    word          list[str]   target lemma
    ok            (n,) bool  target found in both sentences, not truncated away, and offsets verified
    """
    encoded: Encoded
    first: np.ndarray
    subwords: list
    n_subwords: np.ndarray
    surface: list
    same_surface: np.ndarray
    label: np.ndarray
    word: list
    ok: np.ndarray

    def __len__(self) -> int:
        return len(self.label)

    def positions(self, pairs: np.ndarray | None = None) -> Positions:
        """``Positions`` for the first subword of both occurrences of ``pairs`` (default: all pairs with
        ``ok``), ordered pair-major: rows ``2j, 2j+1`` are occurrence 1 and 2 of ``pairs[j]``.
        ``sent_id // 2`` is the pair index and ``sent_id % 2`` the occurrence."""
        if pairs is None:
            pairs = np.flatnonzero(self.ok)
        pairs = np.asarray(pairs, dtype=np.int64)
        sid = np.stack([2 * pairs, 2 * pairs + 1], 1).reshape(-1).astype(np.int32)
        pos = self.first[pairs].reshape(-1).astype(np.int32)
        if (pos < 0).any():
            raise ValueError("some requested pairs have no target position (ok == False)")
        orig = np.array([self.encoded.sentences[s].input_ids[p] for s, p in zip(sid, pos)], dtype=np.int32)
        wi = np.array([self.encoded.sentences[s].word_initial[p] for s, p in zip(sid, pos)], dtype=bool)
        return Positions(sid, pos, orig, wi)


def wic_token_positions(tokenizer, records: list[dict], max_len: int = 64) -> WiCPositions:
    """Map each WiC target occurrence to its tokens.

    Both sentences of each record are encoded with ``encode_sentences(tokenizer, ..., max_len)``.
    The target's tokens are the non-special tokens whose character offsets overlap
    ``[start, end)``; ``first`` is the smallest such index (the first subword), ``subwords`` all of
    them. ``surface`` is the lowercased character span. ``ok`` requires tokens in both sentences
    (none if the target was truncated away) and ``offsets_ok1/2`` when those keys are present.
    """
    sents = []
    for r in records:
        sents += [r["sentence1"], r["sentence2"]]
    encoded = encode_sentences(tokenizer, sents, max_len=max_len)
    n = len(records)
    first = np.full((n, 2), -1, dtype=np.int32)
    nsub = np.zeros((n, 2), dtype=np.int32)
    subwords, surface = [], []
    ok = np.ones(n, dtype=bool)
    for j, es in enumerate(encoded.sentences):
        k, o = divmod(j, 2)
        r = records[k]
        st, en = r[f"start{o + 1}"], r[f"end{o + 1}"]
        hit = ~es.special & (es.offsets[:, 0] < en) & (es.offsets[:, 1] > st)
        idx = [int(i) for i in np.flatnonzero(hit)]
        if o == 0:
            subwords.append([idx, None])
            surface.append([None, None])
        subwords[k][o] = idx
        surface[k][o] = sents[j][st:en].lower()
        if idx:
            first[k, o] = idx[0]
            nsub[k, o] = len(idx)
        else:
            ok[k] = False
        if not r.get(f"offsets_ok{o + 1}", True):
            ok[k] = False
    surface = [tuple(s) for s in surface]
    subwords = [tuple(s) for s in subwords]
    same = np.array([a == b for a, b in surface], dtype=bool)
    label = np.array([int(r["label"]) for r in records], dtype=np.int32)
    return WiCPositions(encoded, first, subwords, nsub, surface, same, label,
                        [r["word"] for r in records], ok)


def wic_batches(wic: WiCPositions, condition: str = "visible", batch_size: int = 64,
                pairs: np.ndarray | None = None, return_tensors: str = "pt") -> Iterator[dict]:
    """Batches for the WiC target occurrences, two rows per pair (occurrence 1 then 2), pair-major.

    ``condition``: "visible" (input intact) or "masked" (the FIRST subword of the target replaced by
    ``[MASK]``). For multi-subword targets the later subwords stay visible in the masked condition,
    so the word is partly readable; use ``n_subwords == 1`` to restrict to single-subword targets.
    ``pairs``: pair indices to include (default all with ``wic.ok``).

    Fields: those of ``masked_batches`` (``pos`` = first subword, ``sent_id`` = 2*pair + occurrence,
    ``row`` = row index in this iterator) plus
      pair_id     (B,) int64  index into the records
      occ         (B,) int64  0 = sentence1, 1 = sentence2
      label       (B,) int64  1 = same sense
      n_subwords  (B,) int64  subword count of the target in this sentence
    """
    if condition not in ("visible", "masked"):
        raise ValueError(condition)
    positions = wic.positions(pairs)
    for batch in _batches(wic.encoded, positions, condition, batch_size, "np"):
        sid = batch["sent_id"]
        pid, occ = sid // 2, sid % 2
        batch["pair_id"] = pid
        batch["occ"] = occ
        batch["label"] = wic.label[pid].astype(np.int64)
        batch["n_subwords"] = wic.n_subwords[pid, occ].astype(np.int64)
        yield {k: _to(v, return_tensors) for k, v in batch.items()}


# --------------------------------------------------------------------------------------------
# WordNet
# --------------------------------------------------------------------------------------------

_wn = None


def _wordnet():
    global _wn
    if _wn is None:
        from nltk.corpus import wordnet as wn
        try:
            wn.synsets("dog")
        except LookupError:
            import nltk
            nltk.download("wordnet", quiet=True)
            from nltk.corpus import wordnet as wn
        _wn = wn
    return _wn


def wordnet_sense_count(word: str) -> int:
    """Number of WordNet 3.0 synsets of ``word`` over all parts of speech (``len(wn.synsets(word))``).

    ``wn.synsets`` lemmatizes with ``morphy``, so inflected forms count their lemma's senses
    ("banks" -> senses of "bank" plus "banks"). 0 for words not in WordNet (incl. most function words).
    """
    return len(_wordnet().synsets(word.lower()))


BPE_MARKER = "\u0120"   # "Ġ": byte-level BPE marker of a word-initial token (preceded by a space)


def subword_scheme(tokenizer) -> str:
    """"wordpiece" (``##`` continuation pieces, e.g. BERT) or "bpe" (byte-level BPE with the ``Ġ``
    word-initial marker, e.g. RoBERTa, ModernBERT/Ettin), decided by which marker is more frequent in
    the vocabulary. Raises ``ValueError`` if neither occurs."""
    vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    n_hash = sum(t.startswith("##") for t in vocab)
    n_g = sum(t.startswith(BPE_MARKER) for t in vocab)
    if n_hash == 0 and n_g == 0:
        raise ValueError("unknown subword scheme (neither '##' nor 'Ġ' tokens in the vocabulary)")
    return "wordpiece" if n_hash > n_g else "bpe"


def vocab_sense_counts(tokenizer, min_len: int = 2, scheme: str | None = None) -> np.ndarray:
    """WordNet sense count for every vocabulary id, int32 of length ``len(tokenizer)``.

    Only tokens that can be whole alphabetic words get a count: not special, ``str.isalpha()`` and
    ASCII, at least ``min_len`` characters, and for ``scheme="wordpiece"`` not a ``##`` continuation
    piece; for ``scheme="bpe"`` the ``Ġ`` marker is stripped first (unmarked alphabetic tokens are
    counted too: they may be sentence-initial words; continuation pieces are separated later by the
    token class). Lookup is case-insensitive. All other ids get -1, so ``>= 0`` selects the word
    tokens and 0 means "a word with no WordNet entry". ``scheme`` defaults to :func:`subword_scheme`.
    """
    scheme = scheme or subword_scheme(tokenizer)
    vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    special = set(tokenizer.all_special_tokens)
    out = np.full(len(vocab), -1, dtype=np.int32)
    for i, t in enumerate(vocab):
        if t in special:
            continue
        if scheme == "wordpiece":
            if t.startswith("##"):
                continue
        elif t.startswith(BPE_MARKER):
            t = t[1:]
        if len(t) < min_len or not (t.isascii() and t.isalpha()):
            continue
        out[i] = wordnet_sense_count(t)
    return out

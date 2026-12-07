"""WiC records for T5 prompts, the S3 design (lemma blocks), shuffled contexts and within-type pairs.

Spec sections 4 and 5 (S3). Everything here is model-free: it needs a tokenizer with offset
mappings (the HF fast T5 tokenizer, or any callable with the same interface) and the WiC records
of :func:`readout_geometry.data.load_wic`.

Target alignment
----------------
A WiC target is given by character offsets ``[start, end)`` in one sentence. The sentence is put
into a FLAN prompt (``tasks.format_prompt``), which shifts the offsets by the template prefix;
:func:`align_target` tokenizes the full prompt with ``return_offsets_mapping=True`` and keeps the
tokens whose character span overlaps the target. Pure "▁" pieces (SentencePiece emits a bare
word-boundary piece before some words; its offset points at the next character) are not part of
the span. The alignment is accepted only if the concatenated piece texts (without "▁") equal the
target surface form, case-insensitively — so a piece that runs into punctuation or a neighbouring
word, an ``<unk>`` piece, or a target lost in normalisation fails and is counted. Inflected
targets need nothing special: WiC offsets point at the inflected form in the sentence (e.g.
"admits" for lemma "admit"), and ``load_wic`` already verified the form against the lemma
(``offsets_ok1/2``). Multi-piece targets keep all pieces (``positions``; ``first`` = primary).

S3 design: lemma blocks
-----------------------
A *block* is one lemma with two WiC records of it: one same-sense (label 1) and one
different-sense (label 0) pair, i.e. four occurrences (slots 0, 1 = the same-sense record's
sentences; slots 2, 3 = the different-sense record's). This gives

* exactly balanced labels, and a within-lemma paired contrast different - same;
* for every WiC pair (A, B) two further occurrences (C, D) of the same lemma in other sentences,
  so the visible subspace can be taken from them (cross-fitting, see ``experiments/s3_sense.py``);
* four cross-record pairs per block for the within-type contextual variation.

Blocks are ordered by a seeded permutation of the eligible lemmas; ``n_pairs`` pairs are the first
``ceil(n_pairs / 2)`` blocks, so smaller designs are prefixes of larger ones (nested).
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field

import numpy as np

from .tasks import TEMPLATES, format_prompt

SP = "▁"   # SentencePiece word-boundary marker

__all__ = ["TargetSpan", "align_target", "prompt_offsets", "Block", "Occurrence", "select_blocks",
           "block_occurrences", "shuffled_occurrences", "words_from_tokens", "TypeOcc",
           "within_type_pairs", "matched_reference_pairs", "occurrence_key", "STOPWORDS"]


# --------------------------------------------------------------------------------------------
# alignment


@dataclass
class TargetSpan:
    """Token span of a target word in a prompt.

    ``positions``: token indices (into the prompt's input_ids) of the target's pieces, ascending;
    ``first``: primary position (first piece) or -1; ``decoded``: concatenated piece texts;
    ``surface``: ``prompt[start:end]``; ``ok``; ``reason`` ("" if ok, else one of
    ``ids_mismatch``, ``not_found``, ``not_contiguous``, ``span_mismatch``, ``bad_offsets``).
    """

    positions: list
    first: int
    decoded: str
    surface: str
    ok: bool
    reason: str = ""


def _piece_text(tok: str) -> str:
    return tok.replace(SP, "")


def align_target(tokenizer, prompt: str, start: int, end: int, input_ids=None) -> TargetSpan:
    """Token positions of the target ``prompt[start:end]`` (see module docstring).

    ``input_ids``: if given (e.g. from a cache), the tokenizer's ids for ``prompt`` must equal them
    (otherwise ``ok=False, reason="ids_mismatch"``)."""
    surface = prompt[start:end] if 0 <= start < end <= len(prompt) else ""
    if not surface:
        return TargetSpan([], -1, "", surface, False, "bad_offsets")
    enc = tokenizer(prompt, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    if input_ids is not None and list(np.asarray(input_ids).ravel().tolist()) != ids:
        return TargetSpan([], -1, "", surface, False, "ids_mismatch")
    toks = tokenizer.convert_ids_to_tokens(ids)
    offs = [tuple(int(x) for x in o) for o in enc["offset_mapping"]]
    hits, bare = [], []
    for i, (a, b) in enumerate(offs):
        if b <= a or not (a < end and b > start):
            continue
        (hits if _piece_text(toks[i]) else bare).append(i)
    if not hits:
        return TargetSpan([], -1, "", surface, False, "not_found")
    # contiguous up to bare "▁" pieces in between
    allowed = set(hits) | set(bare)
    if any(i not in allowed for i in range(hits[0], hits[-1] + 1)):
        return TargetSpan(hits, hits[0], "", surface, False, "not_contiguous")
    decoded = "".join(_piece_text(toks[i]) for i in hits)
    ok = decoded.lower() == surface.lower()
    return TargetSpan(hits, hits[0], decoded, surface, ok, "" if ok else "span_mismatch")


def prompt_offsets(task: str, sentence: str, start: int, end: int) -> tuple[str, int, int]:
    """(prompt, start', end'): the task prompt for ``sentence`` and the target's offsets in it.
    Templates must contain ``{s}`` once (the template prefix shifts the offsets)."""
    tpl = TEMPLATES[task] if task in TEMPLATES else None
    if tpl is None:
        raise ValueError(f"unknown task {task!r}")
    prompt = format_prompt(task, sentence)
    shift = tpl.index("{s}")
    s2, e2 = start + shift, end + shift
    if prompt[s2:e2] != sentence[start:end]:
        raise ValueError("template shift does not reproduce the target span")
    return prompt, s2, e2


# --------------------------------------------------------------------------------------------
# blocks and occurrences


@dataclass
class Occurrence:
    """One target occurrence (one sentence = one cache entry per task).

    ``slot``: 0, 1 = sentence1/2 of the block's same-sense record; 2, 3 = of the different-sense
    record. ``label`` is the label of the record the occurrence belongs to. ``sentence`` is the
    text actually fed (for the shuffled condition: the host sentence with the target inserted);
    ``start``/``end`` the target's offsets in ``sentence``. ``host``: shuffled-context metadata.
    """

    key: str
    condition: str          # "wic" | "shuffled"
    split: str
    record_idx: int
    occ: int                # 0 = sentence1, 1 = sentence2 of the record
    lemma: str
    label: int
    block: int
    slot: int
    sentence: str
    start: int
    end: int
    surface: str
    host: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Block:
    index: int
    lemma: str
    same: dict              # WiC record with label 1
    diff: dict              # WiC record with label 0


def occurrence_key(condition: str, split: str, idx: int, occ: int, seed: int = 0) -> str:
    if condition == "wic":
        return f"wic-{split}-{idx:05d}-{occ}"
    return f"shuf{seed}-{split}-{idx:05d}-{occ}"


def _record_alignment(tokenizer, rec: dict, tasks) -> tuple[bool, str]:
    """Both sentences align (bare sentence and every task prompt); offsets verified by load_wic."""
    for o in (1, 2):
        if not rec.get(f"offsets_ok{o}", True):
            return False, "offsets_not_verified"
        s, st, en = rec[f"sentence{o}"], rec[f"start{o}"], rec[f"end{o}"]
        sp = align_target(tokenizer, s, st, en)
        if not sp.ok:
            return False, sp.reason
        for t in tasks:
            p, ps, pe = prompt_offsets(t, s, st, en)
            sp2 = align_target(tokenizer, p, ps, pe)
            if not sp2.ok:
                return False, sp2.reason
            if [i - sp2.positions[0] for i in sp2.positions] != [i - sp.positions[0] for i in sp.positions]:
                return False, "prefix_changes_pieces"
    return True, ""


def select_blocks(records: list[dict], tokenizer, split: str = "train", seed: int = 0,
                  check_tasks=("paraphrase_reword",)) -> tuple[list[Block], dict]:
    """Lemma blocks for S3 (module docstring) from WiC ``records`` of one split.

    A record is usable if both target spans align, in the bare sentence and inside every
    ``check_tasks`` prompt, with the same piece pattern. Lemmas with at least one usable record of
    each label form blocks; the same- and different-sense record of a block are drawn with
    ``default_rng(seed)`` (lemmas visited in sorted order), and blocks are ordered by a
    ``default_rng(seed + 1)`` permutation. Returns ``(blocks, report)``; ``report`` counts records,
    alignment failures by reason, and lemmas.
    """
    fails: dict[str, int] = defaultdict(int)
    by_lemma: dict[str, dict[int, list]] = defaultdict(lambda: {0: [], 1: []})
    n_ok = 0
    for r in records:
        ok, why = _record_alignment(tokenizer, r, check_tasks)
        if not ok:
            fails[why] += 1
            continue
        n_ok += 1
        by_lemma[r["word"]][int(r["label"])].append(r)
    rng = np.random.default_rng(seed)
    blocks = []
    n_both, n_overlap = 0, 0
    for lemma in sorted(by_lemma):
        g = by_lemma[lemma]
        if not g[0] or not g[1]:
            continue
        n_both += 1
        # the four sentences of a block must be distinct (WiC reuses sentences across records;
        # a shared sentence would make a cross-record delta zero and leak into the cross-fit)
        pick = None
        for i in rng.permutation(len(g[1])):
            same = g[1][int(i)]
            ss = {same["sentence1"], same["sentence2"]}
            ok = [r for r in g[0] if not ({r["sentence1"], r["sentence2"]} & ss) and r["sentence1"] != r["sentence2"]]
            if ok and same["sentence1"] != same["sentence2"]:
                pick = (same, ok[int(rng.integers(len(ok)))])
                break
        if pick is None:
            n_overlap += 1
            continue
        blocks.append((lemma, *pick))
    order = np.random.default_rng(seed + 1).permutation(len(blocks))
    out = [Block(i, *blocks[j]) for i, j in enumerate(order)]
    report = {"split": split, "records": len(records), "records_aligned": n_ok,
              "alignment_failures": dict(fails), "lemmas_aligned": len(by_lemma),
              "lemmas_both_labels": n_both, "lemmas_dropped_shared_sentence": n_overlap,
              "blocks": len(out), "max_pairs": 2 * len(out)}
    return out, report


def n_blocks_for(n_pairs: int) -> int:
    return int(math.ceil(n_pairs / 2))


def block_occurrences(blocks: list[Block], n_pairs: int | None = None, split: str = "train") -> list[Occurrence]:
    """Occurrences of the first ``ceil(n_pairs / 2)`` blocks (all if None), block-major, slots 0..3."""
    nb = len(blocks) if n_pairs is None else min(len(blocks), n_blocks_for(n_pairs))
    out = []
    for b in blocks[:nb]:
        for rec, base in ((b.same, 0), (b.diff, 2)):
            for o in (0, 1):
                s, st, en = rec[f"sentence{o + 1}"], rec[f"start{o + 1}"], rec[f"end{o + 1}"]
                out.append(Occurrence(occurrence_key("wic", split, rec["idx"], o), "wic", split, int(rec["idx"]), o,
                                      b.lemma, int(rec["label"]), b.index, base + o, s, st, en, s[st:en]))
    return out


_WORD_RE = re.compile(r"[A-Za-z]+")


def shuffled_occurrences(occs: list[Occurrence], host_records: list[dict], tokenizer, seed: int = 0,
                         check_tasks=("paraphrase_reword",), max_tries: int = 50) -> list[Occurrence]:
    """Shuffled-context control (spec section 7), the variant of the BERT study
    (``readout_geometry.data.shuffled_context_plan``): each occurrence's target word, in its
    original surface form, replaces one word of an unrelated host sentence.

    Host sentence: drawn uniformly from the sentences of ``host_records`` whose lemma differs from
    the occurrence's and that do not contain the surface form as a word; host word: a uniformly
    drawn alphabetic word of the host. (BERT replaced one random token, word-initial matched; here
    whole words are replaced.) The draw for an occurrence uses ``default_rng([seed, block, slot])``,
    so the plan of a block does not depend on how many blocks are requested (nested). A draw is
    retried if the target does not align in the new sentence. Raises if ``max_tries`` fail.
    """
    pool = [(r, o) for r in host_records for o in (1, 2)]
    out = []
    for oc in occs:
        rng = np.random.default_rng([seed, oc.block, oc.slot])
        pat = re.compile(rf"(?<![A-Za-z]){re.escape(oc.surface)}(?![A-Za-z])", re.IGNORECASE)
        for _ in range(max_tries):
            r, o = pool[int(rng.integers(len(pool)))]
            host = r[f"sentence{o}"]
            if r["word"] == oc.lemma or pat.search(host):
                continue
            ws = list(_WORD_RE.finditer(host))
            if not ws:
                continue
            w = ws[int(rng.integers(len(ws)))]
            sent = host[:w.start()] + oc.surface + host[w.end():]
            st, en = w.start(), w.start() + len(oc.surface)
            if not align_target(tokenizer, sent, st, en).ok:
                continue
            if not all(align_target(tokenizer, *prompt_offsets(t, sent, st, en)).ok for t in check_tasks):
                continue
            hostinfo = {"record_idx": int(r["idx"]), "occ": o - 1, "lemma": r["word"], "replaced": w.group(0),
                        "word_index": ws.index(w), "orig_word_index": len(_WORD_RE.findall(oc.sentence[:oc.start]))}
            out.append(Occurrence(occurrence_key("shuffled", oc.split, oc.record_idx, oc.occ, seed), "shuffled",
                                  oc.split, oc.record_idx, oc.occ, oc.lemma, oc.label, oc.block, oc.slot,
                                  sent, st, en, oc.surface, hostinfo))
            break
        else:
            raise RuntimeError(f"no host found for {oc.key}")
    return out


# --------------------------------------------------------------------------------------------
# words in a tokenized prompt and within-type pairs

STOPWORDS = frozenset("""a an the and or but if of to in on at by for with from as is are was were be been being
it its this that these those he she they we you i me him her them us my your his our their not no so
do does did have has had will would can could should may might must shall than then there here which who
whom whose what when where why how all any some such also just only very into over under about up down out
""".split())


def words_from_tokens(tokens: list[str], pos_type=None, prefix_len: int = 0) -> list[dict]:
    """Whitespace words of the sentence part of a tokenized prompt.

    A word starts at a piece beginning with "▁" (a bare "▁" piece attaches to the next piece) and
    continues over following alphabetic pieces without "▁". A piece without letters (punctuation,
    digits) ends the current word and is not part of any word, so "assumptions." gives
    "assumptions"; an alphabetic piece right after it starts a new word ("fell-runner" gives
    "fell", "runner"). Only sentence tokens are used (``pos_type == 0`` when given, else positions
    >= ``prefix_len`` except the last, EOS). Returns dicts ``{"first", "positions", "word"
    (lower-cased concatenation), "index" (index among the returned words)}``; only purely
    alphabetic words are returned.
    """
    L = len(tokens)
    sent = (np.flatnonzero(np.asarray(pos_type) == 0) if pos_type is not None
            else np.arange(prefix_len, max(prefix_len, L - 1)))
    words, cur = [], None
    for j in sent:
        t = tokens[int(j)]
        txt = _piece_text(t)
        if txt and not txt.isalpha():            # punctuation / digits: word boundary
            if cur is not None:
                words.append(cur)
            words.append({"positions": [int(j)], "text": txt, "bare": False})
            cur = None
            continue
        starts = t.startswith(SP) or cur is None
        if cur is not None and cur.get("bare") and not t.startswith(SP):
            starts = False                       # piece right after a bare "▁" continues it
        if starts:
            if cur is not None:
                words.append(cur)
            cur = {"positions": [], "text": "", "bare": t == SP}
        if txt:
            cur["positions"].append(int(j))
            cur["text"] += txt
            cur["bare"] = False
    if cur is not None:
        words.append(cur)
    out = []
    for w in words:
        if w["positions"] and w["text"].isalpha():
            out.append({"first": w["positions"][0], "positions": w["positions"], "word": w["text"].lower(),
                        "index": len(out)})
    return out


@dataclass
class TypeOcc:
    """One occurrence of a word type: ``sid`` sentence id (cache key), ``pos`` primary token
    position, ``word`` type key, ``spos`` position within the sentence (token offset from the
    sentence start, for position matching), ``group`` cluster label for the bootstrap."""

    sid: str
    pos: int
    word: str
    spos: int
    group: str = ""
    extra: dict = field(default_factory=dict)


def within_type_pairs(occs: list[TypeOcc], max_pairs_per_type: int | None = None, n_cross: int = 2,
                      seed: int = 0, pair_filter=None) -> list[dict]:
    """Pairs of occurrences of the same type in different sentences, with cross-fitting partners.

    For every type with occurrences in >= 2 sentences: all pairs (i, j), i < j (indices into
    ``occs``), in different sentences, optionally filtered by ``pair_filter(a, b) -> bool`` and
    subsampled to ``max_pairs_per_type`` (seeded). ``cross``: up to ``n_cross`` further occurrences
    of the same type in sentences other than both (seeded choice; may be empty), from which the
    cross-fitted visible subspace is taken. Returns dicts ``{"a", "b", "cross", "word", "group"}``.
    """
    rng = np.random.default_rng(seed)
    by_type: dict[str, list[int]] = defaultdict(list)
    for i, o in enumerate(occs):
        by_type[o.word].append(i)
    out = []
    for w in sorted(by_type):
        idx = by_type[w]
        pairs = [(a, b) for k, a in enumerate(idx) for b in idx[k + 1:]
                 if occs[a].sid != occs[b].sid and (pair_filter is None or pair_filter(occs[a], occs[b]))]
        if max_pairs_per_type is not None and len(pairs) > max_pairs_per_type:
            pick = np.sort(rng.choice(len(pairs), max_pairs_per_type, replace=False))
            pairs = [pairs[k] for k in pick]
        for a, b in pairs:
            others = [c for c in idx if occs[c].sid not in (occs[a].sid, occs[b].sid)]
            # one occurrence per sentence
            seen, uniq = set(), []
            for c in others:
                if occs[c].sid not in seen:
                    seen.add(occs[c].sid)
                    uniq.append(c)
            cross = [uniq[k] for k in np.sort(rng.choice(len(uniq), min(n_cross, len(uniq)), replace=False))] \
                if uniq else []
            out.append({"a": a, "b": b, "cross": cross, "word": w, "group": occs[a].group or w})
    return out


def matched_reference_pairs(pairs: list[dict], occs: list[TypeOcc], pool: list[TypeOcc] | None = None,
                            seed: int = 0, require_recurring: bool = True) -> list[dict]:
    """Different-word reference for within-type pairs, at matched positions.

    For pair (a, b): X = an occurrence in b's sentence (from ``pool``, default ``occs``) of a
    different type, with ``|spos(X) - spos(b)|`` minimal (ties broken by the seeded RNG); with
    ``require_recurring`` only types that also occur in another sentence are eligible, so the
    reference can be cross-fitted too. The reference pair is (a, X). ``cross``: one further
    occurrence of a's type (from the within-type pair's ``cross``) plus one occurrence of X's type
    in a sentence other than a's and X's. Returns dicts ``{"a" (index into occs), "x" (index into
    pool), "cross_a" (indices into occs), "cross_x" (indices into pool), "dpos_match"}``; pairs
    without an eligible X get ``x = None``.
    """
    pool = occs if pool is None else pool
    rng = np.random.default_rng(seed)
    by_sid: dict[str, list[int]] = defaultdict(list)
    sids_of_type: dict[str, set] = defaultdict(set)
    by_type: dict[str, list[int]] = defaultdict(list)
    for i, o in enumerate(pool):
        by_sid[o.sid].append(i)
        sids_of_type[o.word].add(o.sid)
        by_type[o.word].append(i)
    out = []
    for p in pairs:
        a, b = occs[p["a"]], occs[p["b"]]
        cand = [i for i in by_sid.get(b.sid, []) if pool[i].word != a.word and pool[i].word != b.word
                and (not require_recurring or len(sids_of_type[pool[i].word] - {b.sid, a.sid}) > 0)]
        if not cand:
            out.append({"a": p["a"], "x": None, "cross_a": p["cross"][:1], "cross_x": [], "dpos_match": None})
            continue
        dist = np.array([abs(pool[i].spos - b.spos) for i in cand])
        best = [c for c, dd in zip(cand, dist) if dd == dist.min()]
        x = best[int(rng.integers(len(best)))]
        X = pool[x]
        cx = [i for i in by_type[X.word] if pool[i].sid not in (a.sid, X.sid)]
        cross_x = [cx[int(rng.integers(len(cx)))]] if cx else []
        out.append({"a": p["a"], "x": x, "cross_a": p["cross"][:1], "cross_x": cross_x,
                    "dpos_match": int(dist.min())})
    return out

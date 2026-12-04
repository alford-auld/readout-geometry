"""Token-level noise (spec §7) and the mask weighting of §8.

Tables (built once, ``uv run python -m phase_encoder.noise build``):

* ``data/typo_table.npy``    int32 (V, 8), -1 padded. Vocabulary tokens at Damerau-Levenshtein (OSA)
  distance 1, then 2, from the token string, within the same word-initial/continuation class and the
  same character class (letters / digits / other). Candidates come from deletion-neighbourhood hashing (SymSpell): two
  strings within distance d share a string obtainable by deleting <= d characters from each, so we
  index every token under its deletion variants and verify the (few) colliding pairs exactly.
  Distance 1 needs a body of >= 1 character, distance 2 a body of >= 4 (neighbour >= 3).
  Within a distance, neighbours are ordered by corpus frequency (train_10m counts), most frequent
  first; the Corruptor samples uniformly among the kept (up to 8) entries.
* ``data/synonym_table.npy`` int32 (V, 8), -1 padded. Single-token WordNet synonyms: the token must be
  a whole word ("▁" + letters), the synonym must be a "▁" + letters vocabulary token too. Only synsets
  in which the word itself is a lemma are used (keeps inflection), capitalization is carried over.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .config import (CLS_ID, KIND_CLEAN, KIND_MASK, KIND_RANDOM, KIND_SYNONYM, KIND_TYPO, MASK_ID,
                     N_SPECIAL, PAD_ID, SEP_ID, NoiseConfig)

K_NEIGHBORS = 8
WORD_PREFIX = "▁"


# --------------------------------------------------------------------------------------------
# Typo table
# --------------------------------------------------------------------------------------------

def osa_distance(a: str, b: str, cap: int = 3) -> int:
    """Optimal string alignment (restricted Damerau-Levenshtein) distance, early exit above cap."""
    la, lb = len(a), len(b)
    if abs(la - lb) > cap:
        return cap + 1
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        row_min = cur[0]
        for j in range(1, lb + 1):
            bj = b[j - 1]
            cost = 0 if ai == bj else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == bj:
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[lb]


def _deletes(s: str, d: int) -> set[str]:
    out = {s}
    n = len(s)
    for k in range(1, min(d, n) + 1):
        for pos in combinations(range(n), k):
            out.add("".join(c for i, c in enumerate(s) if i not in pos))
    return out


def _split_token(t: str) -> tuple[bool, str]:
    if t.startswith(WORD_PREFIX):
        return True, t[1:]
    return False, t


def _char_class(body: str) -> str:
    if body.isalpha():
        return "alpha"
    if body.isdigit():
        return "digit"
    return "other"


def build_typo_table(vocab: list[str], k: int = K_NEIGHBORS, n_special: int = N_SPECIAL,
                     min_len_d2: int = 4, min_nbr_len_d2: int = 3,
                     freq: np.ndarray | None = None) -> np.ndarray:
    """freq: optional corpus counts per token; within a distance, more frequent neighbours come first
    (default: lower token id first)."""
    V = len(vocab)
    rank = np.arange(V) if freq is None else np.argsort(np.argsort(-np.asarray(freq), kind="stable"))
    key = rank.__getitem__
    table = np.full((V, k), -1, dtype=np.int32)
    groups: dict[tuple, list[int]] = defaultdict(list)
    bodies = {}
    for i, t in enumerate(vocab):
        if i < n_special:
            continue
        initial, body = _split_token(t)
        if not body:
            continue
        bodies[i] = body
        groups[(initial, _char_class(body))].append(i)

    for ids in groups.values():
        idx1: dict[str, list[int]] = defaultdict(list)
        idx2: dict[str, list[int]] = defaultdict(list)
        for i in ids:
            b = bodies[i]
            for v in _deletes(b, 1):
                idx1[v].append(i)
            if len(b) >= min_nbr_len_d2:
                for v in _deletes(b, 2):
                    idx2[v].append(i)
        for i in ids:
            b = bodies[i]
            cand = set()
            for v in _deletes(b, 1):
                cand.update(idx1.get(v, ()))
            cand.discard(i)
            d1 = sorted((j for j in cand if osa_distance(b, bodies[j], 1) == 1), key=key)
            nbrs = d1[:k]
            if len(nbrs) < k and len(b) >= min_len_d2:
                cand2 = set()
                for v in _deletes(b, 2):
                    cand2.update(idx2.get(v, ()))
                cand2.discard(i)
                cand2.difference_update(d1)
                d2 = sorted((j for j in cand2 if osa_distance(b, bodies[j], 2) == 2), key=key)
                nbrs += d2[:k - len(nbrs)]
            table[i, :len(nbrs)] = nbrs
    return table


# --------------------------------------------------------------------------------------------
# Synonym table
# --------------------------------------------------------------------------------------------

def _ensure_wordnet(nltk_dir: Path | None = None):
    import nltk

    if nltk_dir is not None:
        nltk_dir = Path(nltk_dir)
        if str(nltk_dir) not in nltk.data.path:
            nltk.data.path.insert(0, str(nltk_dir))
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("dog")
    except LookupError:
        nltk.download("wordnet", download_dir=str(nltk_dir) if nltk_dir else None, quiet=True)
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
    return wn


def _case_like(src: str, word: str) -> str | None:
    if src.islower():
        return word.lower()
    if src[0].isupper() and src[1:].islower():
        return word[0].upper() + word[1:].lower()
    return None  # all caps / mixed case: skip


def build_synonym_table(vocab: list[str], k: int = K_NEIGHBORS, n_special: int = N_SPECIAL,
                        wordnet=None, nltk_dir: Path | None = None) -> np.ndarray:
    wn = wordnet if wordnet is not None else _ensure_wordnet(nltk_dir)
    tok2id = {t: i for i, t in enumerate(vocab)}
    V = len(vocab)
    table = np.full((V, k), -1, dtype=np.int32)
    for i, t in enumerate(vocab):
        if i < n_special or not t.startswith(WORD_PREFIX):
            continue
        body = t[1:]
        if len(body) < 2 or not body.isalpha():
            continue
        if _case_like(body, body) is None:
            continue
        w = body.lower()
        out: list[int] = []
        for syn in wn.synsets(w):
            names = [l.name() for l in syn.lemmas()]
            if w not in (n.lower() for n in names):
                continue
            for n in names:
                if "_" in n or "-" in n or not n.isalpha() or n.lower() == w:
                    continue
                cand = _case_like(body, n)
                j = tok2id.get(WORD_PREFIX + cand) if cand else None
                if j is not None and j >= n_special and j != i and j not in out:
                    out.append(j)
            if len(out) >= k:
                break
        table[i, :min(len(out), k)] = out[:k]
    return table


# --------------------------------------------------------------------------------------------
# Corruptor
# --------------------------------------------------------------------------------------------

class Corrupted(NamedTuple):
    ids: np.ndarray        # int32 (B, L)
    kind: np.ndarray       # int8  (B, L)
    loss_mask: np.ndarray  # bool  (B, L)
    weight: np.ndarray     # float32 (B, L)
    p: np.ndarray          # float32 (B,)


def _sanitize_table(table: np.ndarray, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Drop specials, self-references and out-of-range entries; compact valid entries to the left."""
    t = np.asarray(table, dtype=np.int64).copy()
    assert t.shape[0] == vocab_size, (t.shape, vocab_size)
    rows = np.arange(vocab_size)[:, None]
    bad = (t < N_SPECIAL) | (t >= vocab_size) | (t == rows)
    t[bad] = -1
    order = np.argsort(t < 0, axis=1, kind="stable")
    t = np.take_along_axis(t, order, axis=1)
    t[:N_SPECIAL] = -1
    counts = (t >= 0).sum(1).astype(np.int64)
    return t.astype(np.int32), counts


class Corruptor:
    """Vectorized token-level corruption. See module docstring and spec §7-8."""

    NON_CORRUPTIBLE = np.array([PAD_ID, MASK_ID, CLS_ID, SEP_ID])

    def __init__(self, typo_table: np.ndarray, synonym_table: np.ndarray, vocab_size: int,
                 cfg: NoiseConfig | None = None):
        self.cfg = cfg or NoiseConfig()
        self.V = int(vocab_size)
        self.typo, self.n_typo = _sanitize_table(typo_table, self.V)
        self.syn, self.n_syn = _sanitize_table(synonym_table, self.V)
        shares = np.array([self.cfg.share_typo, self.cfg.share_synonym, self.cfg.share_random,
                           self.cfg.share_mask], dtype=np.float64)
        assert (shares >= 0).all() and shares.sum() > 0
        self.cum_shares = np.cumsum(shares / shares.sum())
        self.cum_shares[-1] = 1.0
        self.corruptible = np.ones(self.V, dtype=bool)
        self.corruptible[self.NON_CORRUPTIBLE] = False
        # cumulative counters: drawn kind (typo/syn/random/mask) and realized kind, over corrupted positions
        self.stats = {"drawn": np.zeros(5, np.int64), "realized": np.zeros(5, np.int64)}

    def reset_stats(self) -> None:
        for v in self.stats.values():
            v[:] = 0

    def _random_replacement(self, orig: np.ndarray, u: np.ndarray) -> np.ndarray:
        n_reg = self.V - N_SPECIAL
        regular = orig >= N_SPECIAL
        r_excl = N_SPECIAL + np.minimum((u * (n_reg - 1)).astype(np.int64), n_reg - 2)
        r_excl += r_excl >= orig
        r_all = N_SPECIAL + np.minimum((u * n_reg).astype(np.int64), n_reg - 1)
        return np.where(regular, r_excl, r_all)

    def corrupt(self, ids: np.ndarray, pad_mask: np.ndarray, rng: np.random.Generator) -> Corrupted:
        cfg = self.cfg
        ids = np.asarray(ids)
        pad_mask = np.asarray(pad_mask, dtype=bool)
        B, L = ids.shape
        if cfg.fixed_p is not None:
            p = np.full(B, cfg.fixed_p, dtype=np.float32)
        else:
            p = rng.uniform(cfg.p_min, cfg.p_max, size=B).astype(np.float32)

        u = rng.random((4, B, L))
        orig = ids.astype(np.int64)
        safe = np.where(pad_mask, orig, 0)
        corruptible = pad_mask & self.corruptible[safe]
        corrupted = corruptible & (u[0] < p[:, None])

        drawn = np.searchsorted(self.cum_shares, u[1], side="right").astype(np.int8) + 1  # 1..4
        drawn = np.minimum(drawn, KIND_MASK)

        # typo / synonym pick: uniform over the available table entries (u[2])
        nt = self.n_typo[safe]
        ns = self.n_syn[safe]
        typo_tok = self.typo[safe, np.minimum((u[2] * nt).astype(np.int64), np.maximum(nt - 1, 0))]
        syn_tok = self.syn[safe, np.minimum((u[2] * ns).astype(np.int64), np.maximum(ns - 1, 0))]
        rand_tok = self._random_replacement(safe, u[3])

        kind = np.where(corrupted, drawn, KIND_CLEAN).astype(np.int8)
        # Fallback chain synonym -> typo -> random: only ~26% of tokens have a synonym, and
        # sending the rest to random replacement would more than double the random share.
        kind[(kind == KIND_SYNONYM) & (ns == 0)] = KIND_TYPO
        kind[(kind == KIND_TYPO) & (nt == 0)] = KIND_RANDOM

        out = np.where(kind == KIND_TYPO, typo_tok, safe)
        out = np.where(kind == KIND_SYNONYM, syn_tok, out)
        out = np.where(kind == KIND_RANDOM, rand_tok, out)
        out = np.where(kind == KIND_MASK, MASK_ID, out)
        out = np.where(pad_mask, out, orig).astype(np.int32)

        clean_loss = pad_mask & ~corrupted & (u[3] < cfg.clean_loss_frac)
        loss_mask = corrupted | clean_loss
        if cfg.fixed_p is not None:
            wmask = np.ones(B, dtype=np.float32)
        else:
            wmask = np.minimum(1.0 / p, cfg.w_max).astype(np.float32)
        weight = np.where(kind == KIND_MASK, wmask[:, None], np.float32(1.0)).astype(np.float32)
        weight = np.where(loss_mask, weight, np.float32(0.0)).astype(np.float32)

        self.stats["drawn"] += np.bincount(drawn[corrupted], minlength=5)
        self.stats["realized"] += np.bincount(kind[corrupted], minlength=5)
        return Corrupted(out, kind, loss_mask, weight, p)


def load_corruptor(data_dir: Path | str, vocab_size: int, cfg: NoiseConfig | None = None) -> Corruptor:
    d = Path(data_dir)
    return Corruptor(np.load(d / "typo_table.npy"), np.load(d / "synonym_table.npy"), vocab_size, cfg)


# --------------------------------------------------------------------------------------------
# Build / report
# --------------------------------------------------------------------------------------------

def _vocab_list(tok) -> list[str]:
    v = tok.get_vocab()
    out = [""] * len(v)
    for t, i in v.items():
        out[i] = t
    return out


def build_tables(data_dir: Path | str, force: bool = False) -> None:
    from .data import SpanDataset, load_tokenizer, log

    d = Path(data_dir)
    vocab = _vocab_list(load_tokenizer(d))
    freq = None
    if (d / "train_10m.idx.npy").exists():
        freq = np.bincount(np.asarray(SpanDataset(d / "train_10m").tokens), minlength=len(vocab))
    tp, sp = d / "typo_table.npy", d / "synonym_table.npy"
    if force or not tp.exists():
        t0 = time.time()
        table = build_typo_table(vocab, freq=freq)
        np.save(tp, table)
        log(f"tables: typo table built in {time.time() - t0:.1f}s")
    else:
        log("tables: typo table exists, skipping")
    if force or not sp.exists():
        t0 = time.time()
        table = build_synonym_table(vocab, nltk_dir=d / "nltk_data")
        np.save(sp, table)
        log(f"tables: synonym table built in {time.time() - t0:.1f}s")
    else:
        log("tables: synonym table exists, skipping")


def report(data_dir: Path | str, dataset: str = "heldout_1m", n_batches: int = 200) -> dict:
    from .data import SpanDataset, load_tokenizer

    d = Path(data_dir)
    V = load_tokenizer(d).get_vocab_size()
    corr = load_corruptor(d, V)
    ds = SpanDataset(d / dataset)
    counts = np.bincount(np.asarray(ds.tokens), minlength=V).astype(np.float64)
    has_t, has_s = corr.n_typo > 0, corr.n_syn > 0
    res = {
        "vocab_frac_typo": float(has_t[N_SPECIAL:].mean()),
        "vocab_frac_syn": float(has_s[N_SPECIAL:].mean()),
        "occ_frac_typo": float(counts[has_t].sum() / counts.sum()),
        "occ_frac_syn": float(counts[has_s].sum() / counts.sum()),
    }
    rng = np.random.default_rng(0)
    it = ds.batches(64, seed=0)
    batch_times, corr_times = [], []
    for _ in range(n_batches):
        t0 = time.perf_counter()
        ids, pm = next(it)
        t1 = time.perf_counter()
        corr.corrupt(ids, pm, rng)
        t2 = time.perf_counter()
        batch_times.append(t1 - t0)
        corr_times.append(t2 - t1)
    real = corr.stats["realized"][1:].astype(float)
    drawn = corr.stats["drawn"][1:].astype(float)
    res["drawn_mix"] = dict(zip(["typo", "synonym", "random", "mask"], np.round(drawn / drawn.sum(), 4).tolist()))
    res["realized_mix"] = dict(zip(["typo", "synonym", "random", "mask"], np.round(real / real.sum(), 4).tolist()))
    res["batch_ms_median"] = float(np.median(batch_times) * 1e3)
    res["corrupt_ms_median"] = float(np.median(corr_times) * 1e3)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m phase_encoder.noise")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data-dir", default="data")
    b.add_argument("--force", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--data-dir", default="data")
    r.add_argument("--dataset", default="heldout_1m")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build_tables(a.data_dir, force=a.force)
    else:
        print(json.dumps(report(a.data_dir, a.dataset), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])

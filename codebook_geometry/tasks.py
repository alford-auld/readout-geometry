"""Task formatting and data for the codebook-geometry study (spec section 4).

Contents (M1 scope)
-------------------
``load_sentences(n, seed)``      general English sentences (FineWeb-Edu, the BERT study's cache).
``format_prompt(task, s)``       FLAN prompt for a task key in ``TEMPLATES``.
``TEMPLATES``                    task key -> template with a ``{s}`` slot (mutable; edit to change).
``lexical_overlap(src, out)``    source/output token overlap, to detect copying (spec section 10, risk 7).

Span corruption, WiC, PAWS and synthetic noise are later milestones and are not here.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "rg"  # absolute: cwd-independent
_POOL_N = 50_000  # size of the cached FineWeb-Edu sentence file built by the BERT study

# Default templates. "paraphrase" is the plain prompt (copies the source verbatim for most
# sentences); "paraphrase_reword" is the least-copying variant of the copy-rate check
# (report/cg/S1-results.md, section 0): 30 sentences, verbatim copies 0.83 (plain) vs 0.20.
TEMPLATES: dict[str, str] = {
    "paraphrase": "Paraphrase the following sentence: {s}",
    "correct": "Correct the sentence: {s}",
    "paraphrase_reword": "Express the same idea in your own words: {s}",
    # S3 (task dependence, H4): a non-degenerate third measurement, and a second paraphrase
    # template used only as the within-task noise floor for subspace comparisons.
    "translate_de": "Translate to German: {s}",
    # (PARAPHRASE_VARIANTS["same_meaning"]: the second-least copying variant of the S1 check, 0.30)
    "paraphrase_alt": "Write a sentence that means the same thing but uses different words: {s}",
}

# Variants tried in the copy-rate check (not used by default).
PARAPHRASE_VARIANTS: dict[str, str] = {
    "plain": "Paraphrase the following sentence: {s}",
    "reword": "Rewrite the following sentence using different words: {s}",
    "same_meaning": "Write a sentence that means the same thing but uses different words: {s}",
    "another_way": "How would you say this in another way? {s}",
    "simpler": "Rephrase this sentence in simpler words: {s}",
    "own_words": "Express the same idea in your own words: {s}",
    "after_q": "{s}\n\nWhat is another way to say the sentence above, using different words?",
    "paraphrase_q": "{s}\n\nParaphrase the sentence above in different words.",
}


def load_sentences(n: int, seed: int = 0, data_dir: str | Path = DEFAULT_DATA_DIR) -> list[str]:
    """Return ``n`` general English sentences, deterministic in ``(n, seed)``.

    Source: the cached 50k FineWeb-Edu sentence file of the BERT study
    (``readout_geometry.data.english_sentences(50_000, seed=0)``, built once from network; read
    from ``<data_dir>/english_n50000_seed0.txt`` if present). The first ``n`` sentences of a
    ``numpy.random.default_rng(seed)`` permutation of that pool are returned, so ``load_sentences(n,
    s)`` is a prefix of ``load_sentences(m, s)`` for ``n <= m``.
    """
    path = Path(data_dir) / f"english_n{_POOL_N}_seed0.txt"
    if path.exists():
        pool = path.read_text(encoding="utf-8").split("\n")
    else:  # builds the cache (needs network)
        from readout_geometry.data import english_sentences

        pool = english_sentences(_POOL_N, seed=0, data_dir=data_dir)
    pool = [s for s in pool if s.strip()]
    if n > len(pool):
        raise ValueError(f"requested {n} sentences, pool has {len(pool)}")
    order = np.random.default_rng(seed).permutation(len(pool))[:n]
    return [pool[i] for i in order]


def format_prompt(task: str, sentence: str) -> str:
    """FLAN prompt for ``task`` (a key of ``TEMPLATES``) applied to ``sentence``."""
    try:
        tpl = TEMPLATES[task]
    except KeyError:
        raise ValueError(f"unknown task {task!r}; known: {sorted(TEMPLATES)}") from None
    return tpl.format(s=sentence)


_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def words(text: str) -> list[str]:
    """Lower-cased alphanumeric word tokens (punctuation dropped)."""
    return _WORD.findall(text.lower())


def lexical_overlap(source: str, output: str, tokenize=words) -> dict[str, float]:
    """Token overlap between ``source`` and ``output``.

    Returns
      ``out_in_src``  fraction of output tokens (multiset) that also occur in the source
                      (1.0 = every output word is copied);
      ``src_in_out``  fraction of source tokens (multiset) that occur in the output;
      ``exact``       1.0 if the token sequences are identical, else 0.0;
      ``bigram_out_in_src``  same as ``out_in_src`` for word bigrams (order-sensitive copying).
    ``tokenize`` maps a string to a token list (default: lower-cased words; pass e.g.
    ``tokenizer.tokenize`` for subword overlap). Empty output gives NaN fractions.
    """
    s, o = tokenize(source), tokenize(output)
    cs, co = Counter(s), Counter(o)
    inter = sum((cs & co).values())
    sb, ob = Counter(zip(s, s[1:])), Counter(zip(o, o[1:]))
    nan = float("nan")
    return {
        "out_in_src": inter / len(o) if o else nan,
        "src_in_out": inter / len(s) if s else nan,
        "exact": float(s == o),
        "bigram_out_in_src": sum((sb & ob).values()) / sum(ob.values()) if ob else nan,
    }

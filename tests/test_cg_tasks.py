"""codebook_geometry.tasks: prompts, deterministic sentence sampling, lexical overlap."""
import math

import pytest

from codebook_geometry import tasks
from codebook_geometry.tasks import TEMPLATES, format_prompt, lexical_overlap, load_sentences


def test_format_prompt_defaults():
    assert format_prompt("paraphrase", "A b.") == "Paraphrase the following sentence: A b."
    assert format_prompt("correct", "A b.") == "Correct the sentence: A b."
    assert "{s}" in TEMPLATES["paraphrase_reword"]
    with pytest.raises(ValueError):
        format_prompt("nope", "x")


def test_templates_are_mutable(monkeypatch):
    monkeypatch.setitem(TEMPLATES, "paraphrase", "P: {s}")
    assert format_prompt("paraphrase", "x") == "P: x"


def test_load_sentences_deterministic_prefix(tmp_path):
    pool = [f"Sentence number {i} is here." for i in range(100)]
    (tmp_path / "english_n50000_seed0.txt").write_text("\n".join(pool), encoding="utf-8")
    a = load_sentences(10, seed=3, data_dir=tmp_path)
    b = load_sentences(20, seed=3, data_dir=tmp_path)
    c = load_sentences(10, seed=4, data_dir=tmp_path)
    assert a == b[:10] and a != c and len(set(a)) == 10 and set(a) <= set(pool)
    with pytest.raises(ValueError):
        load_sentences(101, data_dir=tmp_path)


def test_default_data_dir_absolute():
    assert tasks.DEFAULT_DATA_DIR.is_absolute()


def test_lexical_overlap():
    o = lexical_overlap("The cat sat on the mat.", "The cat sat on the mat.")
    assert o == {"out_in_src": 1.0, "src_in_out": 1.0, "exact": 1.0, "bigram_out_in_src": 1.0}
    o = lexical_overlap("The cat sat on the mat.", "A dog lay on a rug.")
    assert o["exact"] == 0.0 and o["out_in_src"] == pytest.approx(1 / 6) and o["bigram_out_in_src"] == 0.0
    o = lexical_overlap("the the cat", "the cat cat")          # multiset counts
    assert o["out_in_src"] == pytest.approx(2 / 3) and o["src_in_out"] == pytest.approx(2 / 3)
    assert math.isnan(lexical_overlap("a b", "")["out_in_src"])

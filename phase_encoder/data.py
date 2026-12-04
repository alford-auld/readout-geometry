"""Corpus, tokenizer and span datasets (spec §7).

Pipeline (``uv run python -m phase_encoder.data prepare``), each stage skipped when its output exists:

1. fetch      Stream the ``text`` column of one FineWeb-Edu ``sample-10BT`` parquet shard over HTTP
              (row-group range reads, nothing lands in the HF cache) into ``data/raw/part_XXX.parquet``.
              More parts are fetched on demand until all three datasets are full.
2. tokenizer  BPE 16k on a ~10M-token prefix of the corpus (documents of ``train_10m``) -> ``data/tokenizer.json``.
3. datasets   Sentence-split, tokenize, pack into spans of <= 128 tokens, and write, in document order,
              ``train_10m`` then ``train_100m`` then ``heldout_1m`` (disjoint at the document level).
4. cleanup    Delete ``data/raw`` and any fineweb-edu entries in the HF cache.
5. tables     Typo and synonym tables (``phase_encoder.noise``).

Dataset format: ``<name>.bin`` flat uint16 token ids, ``<name>.idx.npy`` uint64 span start offsets
with a final entry equal to the total length.

Pre-tokenization (why word-initial pieces are distinguishable): text is normalized (NFKC, every
whitespace run -> one space), then a Metaspace step replaces spaces by U+2581 "▁" and prepends one
to the text, and a regex split cuts it into pre-tokens ``▁?letters | ▁?digits{1,3} | ▁?punct+``.
A space is therefore always glued to the *front* of the following pre-token, BPE cannot merge across
pre-tokens, and so every vocabulary piece either starts with "▁" (it begins a word that follows a
space) or does not (a continuation piece, or a word glued to preceding punctuation such as ``(word``).
The class is a property of the token string alone, which the noise tables need. The encoding is
lossless up to whitespace normalization, and the Metaspace decoder restores the text.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from .config import CLS_ID, MASK_ID, PAD_ID, SEP_ID, UNK_ID

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[MASK]", "[CLS]", "[SEP]"]
assert [PAD_ID, UNK_ID, MASK_ID, CLS_ID, SEP_ID] == list(range(5))
WORD_PREFIX = "▁"  # "▁"
MAX_SPAN = 128
MIN_SPAN = 8

HF_REPO = "HuggingFaceFW/fineweb-edu"
HF_SHARDS = [f"sample/10BT/{i:03d}_00000.parquet" for i in range(14)]
PART_CHARS = 100_000_000          # characters per fetched part (~20-25M tokens)
TOKENIZER_TRAIN_TOKENS = 10_000_000
DATASETS = [("train_10m", 10_000_000), ("train_100m", 100_000_000), ("heldout_1m", 1_000_000)]

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------------------------

PRETOKEN_REGEX = r"▁?\p{L}+|▁?\p{N}{1,3}|▁?[^\s\p{L}\p{N}▁]+|▁"


def new_tokenizer():
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.Replace(Regex(r"\s+"), " "),
        normalizers.Strip(),
    ])
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Metaspace(replacement=WORD_PREFIX, prepend_scheme="always", split=False),
        pre_tokenizers.Split(Regex(PRETOKEN_REGEX), behavior="isolated"),
    ])
    tok.decoder = decoders.Metaspace(replacement=WORD_PREFIX, prepend_scheme="always", split=False)
    return tok


def train_tokenizer(texts, vocab_size: int = 16000, path: Path | None = None):
    from tokenizers import trainers

    tok = new_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        limit_alphabet=400,
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    for i, s in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(s) == i, (s, tok.token_to_id(s))
    if path is not None:
        tok.save(str(path))
    return tok


def load_tokenizer(data_dir: Path | str = DEFAULT_DATA_DIR):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(data_dir) / "tokenizer.json"))


def token_classes(vocab: list[str]) -> np.ndarray:
    """True for word-initial pieces (start with '▁')."""
    return np.array([t.startswith(WORD_PREFIX) for t in vocab], dtype=bool)


# --------------------------------------------------------------------------------------------
# Sentence splitting and span packing
# --------------------------------------------------------------------------------------------

# A sentence ends at . ! ? (optionally followed by closing quotes/brackets) followed by whitespace
# and a likely sentence start; paragraph breaks (newlines) are always boundaries.
_SENT_RE = re.compile(r"(?<=[.!?])[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9])")
_PARA_RE = re.compile(r"\s*\n\s*")


def split_sentences(doc: str) -> list[str]:
    out = []
    for para in _PARA_RE.split(doc):
        para = para.strip()
        if not para:
            continue
        start = 0
        for m in _SENT_RE.finditer(para):
            # keep closing quotes/brackets with the sentence they close
            sep = m.group(0)
            end = m.start() + len(sep) - len(sep.lstrip("\"'”’)]"))
            out.append(para[start:end])
            start = m.end()
        out.append(para[start:])
    return [s for s in out if s.strip()]


def pack_spans(sentences: list[list[int]], max_len: int = MAX_SPAN, min_len: int = MIN_SPAN) -> list[list[int]]:
    """Greedily pack consecutive token sentences of one document into spans of <= max_len tokens.

    A sentence longer than max_len is cut hard into max_len chunks; its tail is treated as a sentence.
    Spans shorter than min_len are dropped.
    """
    spans: list[list[int]] = []
    cur: list[int] = []
    for s in sentences:
        while len(s) > max_len:
            if cur:
                spans.append(cur)
                cur = []
            spans.append(list(s[:max_len]))
            s = s[max_len:]
        if not s:
            continue
        if len(cur) + len(s) > max_len:
            spans.append(cur)
            cur = []
        cur = cur + list(s)
    if cur:
        spans.append(cur)
    return [sp for sp in spans if len(sp) >= min_len]


def doc_to_spans(tok, docs: list[str]) -> list[list[list[int]]]:
    """Tokenize a batch of documents into per-document span lists."""
    sents, owner = [], []
    for d, doc in enumerate(docs):
        ss = split_sentences(doc)
        sents.extend(ss)
        owner.extend([d] * len(ss))
    encs = tok.encode_batch_fast(sents, add_special_tokens=False) if hasattr(tok, "encode_batch_fast") \
        else tok.encode_batch(sents, add_special_tokens=False)
    per_doc: list[list[list[int]]] = [[] for _ in docs]
    for o, e in zip(owner, encs):
        per_doc[o].append(e.ids)
    return [pack_spans(s) for s in per_doc]


# --------------------------------------------------------------------------------------------
# Dataset files
# --------------------------------------------------------------------------------------------

class SpanWriter:
    """Appends spans to <prefix>.bin.tmp; finalize() writes the idx and renames atomically."""

    def __init__(self, prefix: Path | str):
        self.prefix = Path(prefix)
        self.tmp_bin = Path(str(self.prefix) + ".bin.tmp")
        self.f = open(self.tmp_bin, "wb")
        self.offsets = [0]
        self.n_tokens = 0

    def add(self, span) -> None:
        a = np.asarray(span, dtype=np.uint16)
        self.f.write(a.tobytes())
        self.n_tokens += len(a)
        self.offsets.append(self.n_tokens)

    def finalize(self) -> None:
        self.f.close()
        np.save(str(self.prefix) + ".idx.npy.tmp.npy", np.asarray(self.offsets, dtype=np.uint64))
        os.replace(str(self.prefix) + ".idx.npy.tmp.npy", str(self.prefix) + ".idx.npy")
        os.replace(self.tmp_bin, str(self.prefix) + ".bin")


def write_spans(prefix: Path | str, spans) -> None:
    w = SpanWriter(prefix)
    for s in spans:
        w.add(s)
    w.finalize()


class SpanDataset:
    def __init__(self, path_prefix: Path | str):
        p = str(path_prefix)
        self.offsets = np.load(p + ".idx.npy").astype(np.int64)
        self.tokens = np.memmap(p + ".bin", dtype=np.uint16, mode="r")
        assert self.offsets[-1] == len(self.tokens), "idx/bin length mismatch"
        self.starts = self.offsets[:-1]
        self.lengths = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def n_tokens(self) -> int:
        return int(self.offsets[-1])

    def span(self, i: int) -> np.ndarray:
        return np.asarray(self.tokens[self.offsets[i]:self.offsets[i + 1]])

    def get_batch(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        starts = self.starts[idx]
        lens = np.minimum(self.lengths[idx], MAX_SPAN)
        L = int(lens.max()) if len(idx) else 0
        ar = np.arange(L)
        pad_mask = ar[None, :] < lens[:, None]
        pos = np.where(pad_mask, starts[:, None] + ar[None, :], 0)
        ids = np.where(pad_mask, self.tokens[pos], PAD_ID).astype(np.int32)
        return ids, pad_mask

    def batches(self, batch_size: int, seed: int = 0, shuffle: bool = True, drop_last: bool = True,
                epochs: int | None = None):
        rng = np.random.default_rng(seed)
        n = len(self)
        ep = 0
        while epochs is None or ep < epochs:
            order = rng.permutation(n) if shuffle else np.arange(n)
            stop = n - n % batch_size if drop_last else n
            if stop == 0:
                return
            for b in range(0, stop, batch_size):
                yield self.get_batch(order[b:b + batch_size])
            ep += 1


# --------------------------------------------------------------------------------------------
# Fetch
# --------------------------------------------------------------------------------------------

def _hf_env() -> None:
    # Never send the user's HF token or anything identifying; the dataset is public.
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


class RawCorpus:
    """Resumable on-demand fetch of FineWeb-Edu text into data/raw/part_XXX.parquet."""

    def __init__(self, raw_dir: Path):
        self.dir = raw_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
        else:
            self.state = {"shard": 0, "row_group": 0, "parts": []}
        self._pf = None
        self._pf_shard = None

    def _parquet(self, shard: int):
        if self._pf is None or self._pf_shard != shard:
            _hf_env()
            import pyarrow.parquet as pq
            from huggingface_hub import HfFileSystem

            fs = HfFileSystem(token=False)
            f = fs.open(f"datasets/{HF_REPO}/{HF_SHARDS[shard]}", "rb", block_size=16 * 2**20)
            self._pf = pq.ParquetFile(f)
            self._pf_shard = shard
        return self._pf

    def fetch_part(self) -> Path:
        import pyarrow as pa
        import pyarrow.parquet as pq

        k = len(self.state["parts"])
        path = self.dir / f"part_{k:03d}.parquet"
        texts, n_chars = [], 0
        t0 = time.time()
        while n_chars < PART_CHARS:
            pf = self._parquet(self.state["shard"])
            rg = self.state["row_group"]
            if rg >= pf.num_row_groups:
                self.state["shard"] += 1
                self.state["row_group"] = 0
                continue
            col = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            texts.extend(col)
            n_chars += sum(len(t) for t in col)
            self.state["row_group"] = rg + 1
            log(f"  fetch part {k}: shard {self.state['shard']} row group {rg + 1}/{pf.num_row_groups}, "
                f"{len(texts)} docs, {n_chars / 1e6:.0f}M chars, {time.time() - t0:.0f}s")
        pq.write_table(pa.table({"text": texts}), str(path) + ".tmp", compression="zstd")
        os.replace(str(path) + ".tmp", path)
        self.state["parts"].append({"file": path.name, "docs": len(texts), "chars": n_chars})
        self.state_path.write_text(json.dumps(self.state, indent=1))
        return path

    def iter_docs(self, batch_docs: int = 2000):
        """Yields lists of documents, fetching new parts as needed (forever)."""
        import pyarrow.parquet as pq

        k = 0
        while True:
            if k >= len(self.state["parts"]):
                self.fetch_part()
            texts = pq.read_table(self.dir / self.state["parts"][k]["file"]).column("text").to_pylist()
            for i in range(0, len(texts), batch_docs):
                yield texts[i:i + batch_docs]
            k += 1


# --------------------------------------------------------------------------------------------
# Prepare
# --------------------------------------------------------------------------------------------

def _stage_tokenizer(data_dir: Path, raw: RawCorpus) -> None:
    path = data_dir / "tokenizer.json"
    if path.exists():
        log("tokenizer: exists, skipping")
        return
    # ~10M tokens at ~4.5 chars/token: take the first 45M characters (the start of train_10m).
    budget = int(TOKENIZER_TRAIN_TOKENS * 4.5)
    texts, n = [], 0
    for docs in raw.iter_docs():
        for d in docs:
            texts.append(d)
            n += len(d)
            if n >= budget:
                break
        if n >= budget:
            break
    log(f"tokenizer: training BPE 16k on {len(texts)} docs, {n / 1e6:.0f}M chars")
    t0 = time.time()
    tok = train_tokenizer(texts, 16000, path)
    n_tok = sum(len(e.ids) for e in tok.encode_batch(texts[:2000]))
    ratio = sum(len(t) for t in texts[:2000]) / max(n_tok, 1)
    log(f"tokenizer: done in {time.time() - t0:.0f}s, vocab {tok.get_vocab_size()}, "
        f"{ratio:.2f} chars/token -> training subset ~{n / ratio / 1e6:.1f}M tokens")
    (data_dir / "tokenizer_meta.json").write_text(json.dumps(
        {"train_docs": len(texts), "train_chars": n, "train_tokens_est": int(n / ratio)}, indent=1))


def _stage_datasets(data_dir: Path, raw: RawCorpus) -> None:
    if all((data_dir / f"{name}.idx.npy").exists() for name, _ in DATASETS):
        log("datasets: exist, skipping")
        return
    tok = load_tokenizer(data_dir)
    t0 = time.time()
    stats = {}
    doc_counter = 0
    it = raw.iter_docs(batch_docs=2000)
    pending: list[list[list[int]]] = []
    for name, target in DATASETS:
        w = SpanWriter(data_dir / name)
        first_doc = doc_counter
        while w.n_tokens < target:
            if not pending:
                docs = next(it)
                pending = doc_to_spans(tok, docs)
                pending.reverse()
            spans = pending.pop()
            doc_counter += 1
            for s in spans:
                w.add(s)
            if doc_counter % 20000 == 0:
                log(f"  {name}: {w.n_tokens / 1e6:.1f}M / {target / 1e6:.0f}M tokens, "
                    f"{doc_counter} docs total, {time.time() - t0:.0f}s")
        w.finalize()
        stats[name] = {"tokens": w.n_tokens, "spans": len(w.offsets) - 1,
                       "docs": [first_doc, doc_counter]}
        log(f"datasets: {name} done: {w.n_tokens} tokens, {len(w.offsets) - 1} spans, "
            f"docs [{first_doc}, {doc_counter})")
    (data_dir / "datasets_meta.json").write_text(json.dumps(stats, indent=1))


def _hf_cache_fineweb_dirs() -> list[Path]:
    out = []
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        hub = Path(HF_HUB_CACHE)
    except Exception:
        hub = Path.home() / ".cache" / "huggingface" / "hub"
    out += list(hub.glob("datasets--HuggingFaceFW--fineweb-edu*"))
    ds = Path(os.environ.get("HF_DATASETS_CACHE", Path.home() / ".cache" / "huggingface" / "datasets"))
    out += list(ds.glob("HuggingFaceFW___fineweb-edu*"))
    return out


def _du(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _stage_cleanup(data_dir: Path, keep_raw: bool) -> None:
    raw_dir = data_dir / "raw"
    if raw_dir.exists() and not keep_raw:
        log(f"cleanup: removing {raw_dir} ({_du(raw_dir) / 1e6:.0f} MB)")
        shutil.rmtree(raw_dir)
    for d in _hf_cache_fineweb_dirs():
        log(f"cleanup: removing HF cache entry {d} ({_du(d) / 1e6:.0f} MB)")
        shutil.rmtree(d, ignore_errors=True)


def prepare(data_dir: Path | str = DEFAULT_DATA_DIR, keep_raw: bool = False, tables: bool = True) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    done_datasets = all((data_dir / f"{n}.idx.npy").exists() for n, _ in DATASETS)
    if not ((data_dir / "tokenizer.json").exists() and done_datasets):
        raw = RawCorpus(data_dir / "raw")
        _stage_tokenizer(data_dir, raw)
        _stage_datasets(data_dir, raw)
    else:
        log("tokenizer and datasets exist, skipping")
    _stage_cleanup(data_dir, keep_raw)
    if tables:
        from . import noise
        noise.build_tables(data_dir)
    for name, _ in DATASETS:
        ds = SpanDataset(data_dir / name)
        log(f"{name}: {ds.n_tokens} tokens, {len(ds)} spans, mean span {ds.n_tokens / len(ds):.1f}")
    log(f"disk used under {data_dir}: {_du(data_dir) / 1e6:.0f} MB")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m phase_encoder.data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--no-tables", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.data_dir, keep_raw=a.keep_raw, tables=not a.no_tables)


if __name__ == "__main__":
    main(sys.argv[1:])

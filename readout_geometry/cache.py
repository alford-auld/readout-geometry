"""On-disk store for per-position arrays (hidden states, top-K predictions, scalars).

Layout of a store directory ``path``::

    meta.json         {"n", "fields": {name: {"shape": [...], "dtype": str}}, "model", "condition",
                       "K", "seed", "extra": {...}, "created", "complete"}
    <name>.npy        one ``.npy`` file per field, shape (n, *shape_tail), memory-mapped
    _written.npy      uint8 (n,), 1 where a row has been written (all fields at once)

Usage::

    st = PositionStore("data/rg/cache/bert_masked")
    st.create(n, {"h": ((768,), "float16"), "topk_idx": ((256,), "int32"), "entropy": ((), "float32")},
              model="bert-base-uncased", condition="masked", K=256, seed=0)
    for batch in ...:
        st.write(batch["row"], h=..., topk_idx=..., entropy=...)   # rows: slice start, slice, or index array
    st.finalize()                                                  # checks every row was written

    st = PositionStore.open("data/rg/cache/bert_masked")
    h = st.get("h", slice(0, 1000))        # float16 on disk -> float32 copy
    st.meta["model"]

Floating fields may be stored as float16; ``get`` (and ``as_fp32``) return float32 copies.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

TYPICAL_FIELDS = {
    # name: (shape_tail, dtype); d and K are filled in by ``typical_fields``
    "h": (("d",), "float16"),
    "topk_idx": (("K",), "int32"),
    "topk_logp": (("K",), "float16"),
    "entropy": ((), "float32"),
    "dropped": ((), "float32"),
    "pos": ((), "int16"),
    "sent_id": ((), "int32"),
    "orig_id": ((), "int32"),
}


def typical_fields(d: int = 768, K: int = 256, names=None) -> dict:
    """The usual field spec ``{name: (shape_tail, dtype)}`` with hidden size ``d`` and top-``K``:
    h (d,) float16, topk_idx (K,) int32, topk_logp (K,) float16, entropy/dropped float32 scalars,
    pos int16, sent_id int32, orig_id int32. ``names`` selects a subset."""
    out = {}
    for k, (tail, dt) in TYPICAL_FIELDS.items():
        if names is not None and k not in names:
            continue
        out[k] = (tuple({"d": d, "K": K}.get(t, t) for t in tail), dt)
    return out


def as_fp32(a) -> np.ndarray:
    """Return a float32 numpy copy of a floating array (fp16/bf16/fp64 memmap or array); non-floating
    arrays are returned as a plain numpy array unchanged in dtype."""
    a = np.asarray(a)
    if np.issubdtype(a.dtype, np.floating):
        return a.astype(np.float32)
    return np.array(a)


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):  # torch tensor
        x = x.detach().cpu()
        if str(x.dtype) == "torch.bfloat16":
            x = x.float()
        x = x.numpy()
    return np.asarray(x)


class PositionStore:
    """Memmap-backed per-position arrays with a JSON metadata sidecar. See the module docstring."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta: dict = {}
        self._arrays: dict[str, np.memmap] = {}
        self._written: np.memmap | None = None
        self._cursor = 0
        self._writable = False

    # ---------------------------------------------------------------- create / open
    def create(self, n: int, fields: dict, model: str | None = None, condition: str | None = None,
               K: int | None = None, seed: int | None = None, extra: dict | None = None,
               overwrite: bool = False) -> "PositionStore":
        """Allocate ``n`` rows for each field. ``fields``: ``{name: (shape_tail, dtype)}``, e.g.
        ``{"h": ((768,), "float16"), "entropy": ((), "float32")}``. Files are created zero-filled
        (sparse on APFS). Raises ``FileExistsError`` if a store exists at ``path`` unless ``overwrite``.
        Returns ``self`` opened for writing."""
        if (self.path / "meta.json").exists() and not overwrite:
            raise FileExistsError(f"store exists: {self.path}")
        self.path.mkdir(parents=True, exist_ok=True)
        for f in self.path.glob("*.npy"):
            f.unlink()
        spec = {}
        for name, (tail, dt) in fields.items():
            if name.startswith("_"):
                raise ValueError(f"field names may not start with '_': {name}")
            tail = tuple(int(t) for t in (tail if isinstance(tail, (tuple, list)) else (tail,)))
            spec[name] = {"shape": list(tail), "dtype": np.dtype(dt).name}
            self._arrays[name] = np.lib.format.open_memmap(
                self.path / f"{name}.npy", mode="w+", dtype=np.dtype(dt), shape=(n, *tail))
        self._written = np.lib.format.open_memmap(self.path / "_written.npy", mode="w+",
                                                  dtype=np.uint8, shape=(n,))
        self.meta = {"n": int(n), "fields": spec, "model": model, "condition": condition,
                     "K": K, "seed": seed, "extra": extra or {},
                     "created": time.strftime("%Y-%m-%d %H:%M:%S"), "complete": False}
        self._save_meta()
        self._cursor = 0
        self._writable = True
        return self

    @classmethod
    def open(cls, path: str | Path, mode: str = "r") -> "PositionStore":
        """Open an existing store; ``mode`` "r" (read-only memmaps) or "r+" (writable, e.g. to resume;
        ``append`` then continues after the last written row)."""
        st = cls(path)
        st.meta = json.loads((st.path / "meta.json").read_text())
        for name in st.meta["fields"]:
            st._arrays[name] = np.load(st.path / f"{name}.npy", mmap_mode=mode)
        st._written = np.load(st.path / "_written.npy", mmap_mode=mode)
        st._writable = mode != "r"
        w = np.flatnonzero(st._written)
        st._cursor = int(w[-1]) + 1 if len(w) else 0
        return st

    def _save_meta(self) -> None:
        tmp = self.path / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1))
        os.replace(tmp, self.path / "meta.json")

    # ---------------------------------------------------------------- write
    def write(self, rows, **arrays) -> None:
        """Write rows of several fields at once. ``rows``: an int start (writes ``len(array)`` rows
        from there), a ``slice``, or an index array/tensor (e.g. ``batch["row"]``). Arrays may be numpy
        or torch (any device); they are cast to the field dtype. Fields not given keep their values,
        but the rows are still marked written: pass every field you need in the same call."""
        if not self._writable:
            raise PermissionError("store opened read-only")
        if not arrays:
            return
        unknown = set(arrays) - set(self._arrays)
        if unknown:
            raise KeyError(f"unknown fields {sorted(unknown)}")
        vals = {k: _np(v) for k, v in arrays.items()}
        m = len(next(iter(vals.values())))
        if isinstance(rows, (int, np.integer)):
            idx = slice(int(rows), int(rows) + m)
            if idx.stop > self.meta["n"]:
                raise IndexError(f"rows {idx.start}:{idx.stop} beyond n={self.meta['n']}")
        elif isinstance(rows, slice):
            idx = rows
        else:
            idx = _np(rows).astype(np.int64)
        for k, v in vals.items():
            if len(v) != m:
                raise ValueError("all arrays in one write must have the same length")
            a = self._arrays[k]
            a[idx] = v.astype(a.dtype, copy=False).reshape((m, *a.shape[1:]))
        self._written[idx] = 1
        last = idx.stop if isinstance(idx, slice) else (int(idx.max()) + 1 if len(idx) else 0)
        self._cursor = max(self._cursor, last or 0)

    def append(self, **arrays) -> None:
        """Write at the cursor (one past the highest row written so far) and advance it."""
        self.write(self._cursor, **arrays)

    def flush(self) -> None:
        for a in self._arrays.values():
            if isinstance(a, np.memmap):
                a.flush()
        if isinstance(self._written, np.memmap):
            self._written.flush()

    def finalize(self, require_complete: bool = True) -> int:
        """Flush, run ``check``, mark the store complete in ``meta.json``. Returns ``n_written``."""
        self.flush()
        nw = self.check(require_complete)
        self.meta["complete"] = nw == self.meta["n"]
        self._save_meta()
        return nw

    # ---------------------------------------------------------------- read
    @property
    def n(self) -> int:
        return int(self.meta["n"])

    @property
    def n_written(self) -> int:
        """Number of rows marked written."""
        return int(np.asarray(self._written).sum())

    def written_mask(self) -> np.ndarray:
        return np.asarray(self._written).astype(bool)

    def check(self, require_complete: bool = True) -> int:
        """Integrity check: every field file has shape (n, *tail) and the recorded dtype; with
        ``require_complete`` every row is written. Raises ``ValueError`` on failure; returns
        ``n_written``."""
        for name, spec in self.meta["fields"].items():
            a = self._arrays[name]
            if a.shape != (self.n, *spec["shape"]) or a.dtype.name != spec["dtype"]:
                raise ValueError(f"field {name}: {a.shape} {a.dtype} != meta {spec}")
        nw = self.n_written
        if require_complete and nw != self.n:
            missing = np.flatnonzero(~self.written_mask())[:10]
            raise ValueError(f"{self.path}: {nw}/{self.n} rows written; first missing {missing.tolist()}")
        return nw

    def fields(self) -> list[str]:
        return list(self.meta["fields"])

    def __getitem__(self, name: str) -> np.memmap:
        """The raw memmap of a field (on-disk dtype, no copy)."""
        return self._arrays[name]

    def get(self, name: str, idx=None, fp32: bool = True) -> np.ndarray:
        """Copy of field ``name`` at rows ``idx`` (default all); floating fields as float32 when
        ``fp32`` (see ``as_fp32``)."""
        a = self._arrays[name] if idx is None else self._arrays[name][idx]
        return as_fp32(a) if fp32 else np.array(a)

    def __repr__(self) -> str:
        return (f"PositionStore({str(self.path)!r}, n={self.meta.get('n')}, "
                f"fields={list(self.meta.get('fields', {}))})")

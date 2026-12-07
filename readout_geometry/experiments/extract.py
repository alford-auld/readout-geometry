"""Stage ``extract``: position sets and cached last-layer hidden states.

Position sets (written once to ``<out>/positions/``; row order is sentence-major):

``uniform``   ``cfg.uniform_n`` positions drawn uniformly over all non-special token positions of
              the corpus, at most ``cfg.uniform_cap`` per sentence.
``types``     every token type (special ids excluded) with at least ``cfg.types_min_count``
              occurrences over all non-special positions; ``cfg.types_per_type`` of its
              occurrences drawn at random (all if fewer). ``types_meta.parquet``: type id, token,
              count, n_sampled, class (word / continuation / other).
``shuffled``  the ``types`` rows with host sentence/position from ``data.shuffled_context_plan``
              (visible condition only).
``wic``       first subword of both target occurrences of every usable WiC train + validation
              pair (``wic_pairs.parquet``: pair metadata, rows ``2j, 2j+1`` belong to pair j).

Studied position and read position: row i studies the token at ``pos[i]`` (its identity, type,
frequency and word-initial flag are those of that token); the hidden state is read at
``pos[i] + read_offset`` (0 for MLM encoders, -1 for causal LMs and MNTP models, see
``readout_geometry.models``). With ``cfg.min_pos = 2`` every studied position has ``pos >= 2``, so the
read position is never ``[CLS]``. Conditions: ``masked`` (token at ``pos`` replaced by the mask
token), ``visible`` (input intact) and ``next`` (input intact; the name used for causal models,
where masking ``pos`` could not change the state at ``pos - 1``).

For each variant (``trained``, ``init``), set and condition, the last-layer hidden state at the
read position is written to a :class:`readout_geometry.cache.PositionStore` at
``<out>/cache/<variant>/<set>_<cond>/`` with one field ``h`` (float16). Row i of a store is row i
of the corresponding positions file. Later stages recompute logits, p and the Fisher from the
cached h (as float32), never from the live forward pass.

Forward passes sort sequences by length (less padding) and run each sentence only once in the
visible condition (all its studied positions are gathered from one pass). A store is resumable at
batch granularity: completed batches are skipped on restart.

Read-offset check (``cfg.offset_check``): on the first ``cfg.offset_check_rows`` rows of the
``uniform`` set, every condition, the HF logits (unmodified forward pass) give the top-1 accuracy for the
studied token at the configured read position and at the other offset, and the split-head logits
(``rm.logits(rm.hidden(.))``) are compared with the HF logits on all real tokens. For the trained
model the primary condition must be far more accurate at the configured offset (guards against a wrong
``read_offset``) and the head split must match; results in ``<out>/extract/offset_check.json``.

Consistency check: for the first ``cfg.consistency_rows`` rows of every store, p from the live
fp32 h and p from the fp16-rounded h are compared (KL, top-1 agreement, PR of F_h); results go to
``<out>/extract/consistency.json``.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .. import data as D
from .. import fisher as fz
from ..cache import PositionStore
from . import common as C

SETS_CONDS = (("uniform", "masked"), ("uniform", "visible"), ("types", "masked"), ("types", "visible"),
              ("shuffled", "visible"), ("wic", "masked"), ("wic", "visible"))   # M1


def sets_conds(cfg: C.Config) -> tuple:
    """(set, condition) pairs extracted for ``cfg`` (equal to ``SETS_CONDS`` for the M1 config)."""
    out = [(s, c) for c in cfg.conditions for s in ("uniform", "types")]
    if tuple(cfg.conditions) == ("masked", "visible"):
        out = [("uniform", "masked"), ("uniform", "visible"), ("types", "masked"), ("types", "visible")]
    if cfg.e2_shuffled:
        out.append(("shuffled", "visible"))
    if cfg.with_wic:
        out += [("wic", "masked"), ("wic", "visible")]
    return tuple(out)


# --------------------------------------------------------------------------------------------
# position sets (pure functions, unit-tested)


def _flat_tokens(encoded: D.Encoded, min_pos: int = 0):
    """All non-special token positions with ``pos >= min_pos``: (sent_id, pos, token_id,
    word_initial) flat arrays."""
    S, P, T, W = [], [], [], []
    for i, s in enumerate(encoded.sentences):
        idx = np.flatnonzero(~s.special)
        if min_pos > 0:
            idx = idx[idx >= min_pos]
        S.append(np.full(len(idx), i, dtype=np.int32))
        P.append(idx.astype(np.int32))
        T.append(s.input_ids[idx].astype(np.int32))
        W.append(s.word_initial[idx])
    return np.concatenate(S), np.concatenate(P), np.concatenate(T), np.concatenate(W)


def _positions_from_flat(flat, sel: np.ndarray) -> D.Positions:
    s, p, t, w = flat
    sel = np.asarray(sel, dtype=np.int64)
    order = np.lexsort((p[sel], s[sel]))                     # sentence-major, ascending pos
    sel = sel[order]
    return D.Positions(s[sel].copy(), p[sel].copy(), t[sel].copy(), w[sel].copy())


def candidate_counts(encoded: D.Encoded, min_pos: int = 0, vocab_size: int | None = None) -> np.ndarray:
    """Token counts over the candidate positions (non-special, ``pos >= min_pos``); equal to
    ``data.token_counts(encoded)`` for ``min_pos <= 1``."""
    V = vocab_size or encoded.vocab_size
    return np.bincount(_flat_tokens(encoded, min_pos)[2], minlength=V)[:V].astype(np.int64)


def sample_uniform(encoded: D.Encoded, n: int, cap: int, seed: int, min_pos: int = 0) -> D.Positions:
    """``n`` positions uniformly over all non-special positions with ``pos >= min_pos``, at most
    ``cap`` per sentence.

    Draws a uniform random order of all positions and keeps them in that order unless their
    sentence already has ``cap`` kept positions; stops at ``n``. Result is sentence-major."""
    flat = _flat_tokens(encoded, min_pos)
    s = flat[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(s))
    sp = s[perm]
    o = np.argsort(sp, kind="stable")                        # group by sentence, keep perm order
    starts = np.r_[0, np.flatnonzero(np.diff(sp[o])) + 1]
    grp_start = np.repeat(starts, np.diff(np.r_[starts, len(o)]))
    rank = np.empty(len(o), dtype=np.int64)
    rank[o] = np.arange(len(o)) - grp_start                  # occurrence rank within the sentence
    keep = perm[rank < cap][:n]
    if len(keep) < n:
        raise ValueError(f"only {len(keep)} positions available under cap={cap}")
    return _positions_from_flat(flat, keep)


def sample_types(encoded: D.Encoded, counts: np.ndarray, min_count: int, per_type: int, seed: int,
                 exclude_ids=(), max_types: int | None = None, min_pos: int = 0):
    """Token types with ``counts >= min_count`` (minus ``exclude_ids``; optionally a random subset
    of ``max_types``), and for each a random sample of ``per_type`` occurrences (all if fewer),
    occurrences restricted to ``pos >= min_pos``.

    Returns ``(positions, type_ids, n_sampled)``; positions are sentence-major, type_ids ascending.
    ``counts`` must be ``candidate_counts(encoded, min_pos)`` (checked; for ``min_pos <= 1`` that is
    ``data.token_counts(encoded)``)."""
    flat = _flat_tokens(encoded, min_pos)
    tok = flat[2]
    if not np.array_equal(np.bincount(tok, minlength=len(counts))[: len(counts)], counts):
        raise ValueError("counts do not match the encoded corpus")
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(counts >= min_count)
    eligible = np.setdiff1d(eligible, np.asarray(list(exclude_ids), dtype=np.int64))
    if max_types is not None and len(eligible) > max_types:
        eligible = np.sort(rng.choice(eligible, max_types, replace=False))
    order = np.argsort(tok, kind="stable")
    starts = np.searchsorted(tok[order], eligible, side="left")
    ends = np.searchsorted(tok[order], eligible, side="right")
    sel, n_sampled = [], np.zeros(len(eligible), dtype=np.int64)
    for j, (a, b) in enumerate(zip(starts, ends)):
        occ = order[a:b]
        k = min(per_type, len(occ))
        sel.append(rng.choice(occ, size=k, replace=False))
        n_sampled[j] = k
    sel = np.concatenate(sel) if sel else np.zeros(0, dtype=np.int64)
    return _positions_from_flat(flat, sel), eligible, n_sampled


def save_positions(path: Path, pos: D.Positions, **extra) -> None:
    C.save_npz(path, sent_id=pos.sent_id, pos=pos.pos, orig_id=pos.orig_id,
               word_initial=pos.word_initial, **extra)


def load_positions(path: Path) -> tuple[D.Positions, dict]:
    z = np.load(path)
    pos = D.Positions(z["sent_id"], z["pos"], z["orig_id"], z["word_initial"])
    extra = {k: z[k] for k in z.files if k not in ("sent_id", "pos", "orig_id", "word_initial")}
    return pos, extra


# --------------------------------------------------------------------------------------------
# WiC


def wic_records(cfg: C.Config) -> tuple[list[dict], np.ndarray]:
    tr = D.load_wic("train", data_dir=cfg.data_dir)
    va = D.load_wic("validation", data_dir=cfg.data_dir)
    if cfg.wic_max_train is not None:
        tr = tr[: cfg.wic_max_train]
    if cfg.wic_max_val is not None:
        va = va[: cfg.wic_max_val]
    split = np.array(["train"] * len(tr) + ["validation"] * len(va))
    return tr + va, split


def build_wic(cfg: C.Config, tokenizer):
    recs, split = wic_records(cfg)
    wic = D.wic_token_positions(tokenizer, recs, max_len=cfg.max_len)
    return recs, split, wic


# --------------------------------------------------------------------------------------------
# position-set construction


def _positions_files(cfg: C.Config) -> tuple:
    f = ["uniform.npz", "types.npz", "shuffled.npz", "types_meta.parquet", "counts.npy"]
    if cfg.with_wic:
        f += ["wic.npz", "wic_pairs.parquet"]
    return tuple(f)


def _positions_setup(cfg: C.Config, tokenizer) -> dict:
    """What the shared position sets depend on (checked when a set is reused by another model)."""
    return {"min_pos": int(cfg.min_pos), "seed": int(cfg.seed), "n_sentences": int(cfg.n_sentences),
            "max_len": int(cfg.max_len), "uniform_n": int(cfg.uniform_n), "uniform_cap": int(cfg.uniform_cap),
            "types_min_count": int(cfg.types_min_count), "types_per_type": int(cfg.types_per_type),
            "types_max": cfg.types_max, "vocab_size": int(len(tokenizer)),
            "mask_id": int(tokenizer.mask_token_id), "special_ids": sorted(int(i) for i in tokenizer.all_special_ids)}


def build_positions(cfg: C.Config, tokenizer) -> None:
    import pandas as pd
    pdir = cfg.pdir
    setup = _positions_setup(cfg, tokenizer)
    done = all((pdir / f).exists() for f in _positions_files(cfg))
    if done:
        sp = pdir / "positions_setup.json"
        if sp.exists():
            have = C.read_json(sp)
            if have != C._clean(setup):
                raise ValueError(f"{pdir} was built with a different setup: {have} != {setup}")
        C.log(f"positions: already built ({pdir})")
        return
    t0 = time.time()
    _, enc = C.load_corpus(cfg, tokenizer)
    counts = D.token_counts(enc)
    cand = candidate_counts(enc, cfg.min_pos)
    pdir.mkdir(parents=True, exist_ok=True)
    np.save(pdir / "counts.npy", counts)
    n_ns = int(counts.sum())
    C.log(f"corpus: {len(enc)} sentences, {n_ns} non-special tokens ({int(cand.sum())} at pos >= {cfg.min_pos}), "
          f"{sum(s.truncated for s in enc.sentences)} truncated at {cfg.max_len}")

    uni = sample_uniform(enc, cfg.uniform_n, cfg.uniform_cap, C.subseed(cfg.seed, "uniform"), min_pos=cfg.min_pos)
    save_positions(pdir / "uniform.npz", uni)

    special = tokenizer.all_special_ids
    typ, type_ids, n_samp = sample_types(enc, cand, cfg.types_min_count, cfg.types_per_type,
                                         C.subseed(cfg.seed, "types"), exclude_ids=special,
                                         max_types=cfg.types_max, min_pos=cfg.min_pos)
    save_positions(pdir / "types.npz", typ)
    toks = tokenizer.convert_ids_to_tokens(type_ids.tolist())
    scheme = D.subword_scheme(tokenizer)
    flat = _flat_tokens(enc, cfg.min_pos)
    wi_count = np.bincount(flat[2][flat[3]], minlength=len(cand))[: len(cand)]
    wi_share = wi_count[type_ids] / np.maximum(cand[type_ids], 1)
    meta = pd.DataFrame({"type_id": type_ids, "token": toks, "count": counts[type_ids],
                         "n_sampled": n_samp,
                         "cls": [C.token_class(t, scheme, w) for t, w in zip(toks, wi_share)]})
    if cfg.min_pos > 1 or scheme != "wordpiece":
        meta["count_eligible"] = cand[type_ids]
        meta["word_initial_share"] = wi_share
    C.write_parquet(pdir / "types_meta.parquet", meta)

    hs, hp = D.shuffled_context_plan(enc, typ, seed=C.subseed(cfg.seed, "shuffled"))
    save_positions(pdir / "shuffled.npz", typ, host_sent_id=hs, host_pos=hp)
    summary = {
        "n_sentences": len(enc), "n_nonspecial_tokens": n_ns, "min_pos": int(cfg.min_pos),
        "n_candidate_tokens": int(cand.sum()), "subword_scheme": scheme,
        "uniform": {"n": len(uni), "n_sentences": int(len(np.unique(uni.sent_id))),
                    "max_per_sentence": int(np.bincount(uni.sent_id).max())},
        "types": {"n_types": int(len(type_ids)), "n_positions": len(typ),
                  "n_types_eligible_note": f"count >= {cfg.types_min_count} at pos >= {cfg.min_pos}, specials excluded",
                  "by_class": meta["cls"].value_counts().to_dict(),
                  "n_types_fewer_than_per_type": int((n_samp < cfg.types_per_type).sum())},
    }
    if not cfg.with_wic:
        summary["seconds"] = time.time() - t0
        C.write_json(pdir / "positions_summary.json", summary)
        C.write_json(pdir / "positions_setup.json", setup)
        C.log(f"positions: uniform {len(uni)}, types {len(type_ids)} types / {len(typ)} positions "
              f"({time.time() - t0:.1f}s)")
        return

    recs, split, wic = build_wic(cfg, tokenizer)
    pairs = np.flatnonzero(wic.ok)
    wpos = wic.positions(pairs)
    save_positions(pdir / "wic.npz", wpos, pair_index=np.repeat(pairs, 2))
    wp = pd.DataFrame({
        "pair": pairs, "split": split[pairs], "word": [wic.word[k] for k in pairs],
        "label": wic.label[pairs], "same_surface": wic.same_surface[pairs],
        "nsub1": wic.n_subwords[pairs, 0], "nsub2": wic.n_subwords[pairs, 1],
        "surface1": [wic.surface[k][0] for k in pairs], "surface2": [wic.surface[k][1] for k in pairs],
    })
    C.write_parquet(pdir / "wic_pairs.parquet", wp)
    summary = {
        "n_sentences": len(enc), "n_nonspecial_tokens": n_ns,
        "uniform": {"n": len(uni), "n_sentences": int(len(np.unique(uni.sent_id))),
                    "max_per_sentence": int(np.bincount(uni.sent_id).max())},
        "types": {"n_types": int(len(type_ids)), "n_positions": len(typ),
                  "n_types_eligible_note": f"count >= {cfg.types_min_count}, specials excluded",
                  "by_class": meta["cls"].value_counts().to_dict(),
                  "n_types_fewer_than_per_type": int((n_samp < cfg.types_per_type).sum())},
        "wic": {"n_records": len(recs), "n_ok": int(len(pairs)),
                "n_excluded": int(len(recs) - len(pairs)),
                "n_ok_train": int((split[pairs] == "train").sum()),
                "n_ok_validation": int((split[pairs] == "validation").sum()),
                "n_single_subword": int(((wic.n_subwords[pairs] == 1).all(1)).sum()),
                "n_same_surface": int(wic.same_surface[pairs].sum())},
        "seconds": time.time() - t0,
    }
    C.write_json(cfg.out / "extract" / "positions_summary.json", summary)
    C.log(f"positions: uniform {len(uni)}, types {len(type_ids)} types / {len(typ)} positions, "
          f"wic {len(pairs)}/{len(recs)} pairs ok ({time.time() - t0:.1f}s)")


# --------------------------------------------------------------------------------------------
# forward passes


class Jobs:
    """One input sequence per job: sentence ``sent``, with token ``mod_tok`` written at ``mod_pos``
    (-1: unmodified); the hidden states of rows ``rows[ptr[j]:ptr[j+1]]`` are gathered at
    ``gpos[ptr[j]:ptr[j+1]]``."""

    def __init__(self, encoded: D.Encoded, positions: D.Positions, mode: str,
                 host: tuple[np.ndarray, np.ndarray] | None = None, read_offset: int = 0):
        n = len(positions)
        rows = np.arange(n)
        if mode == "next":
            mode = "visible"          # causal next-token condition: intact input, read at pos - 1
        if read_offset and (np.asarray(positions.pos) + read_offset < 1).any():
            raise ValueError("read position would be [CLS] or outside the sequence; use min_pos >= 2")
        if mode == "shuffled" and read_offset:
            raise ValueError("the shuffled-context control is defined for read_offset 0 only")
        if mode in ("masked", "visible"):
            for r in range(n):  # integrity check, as in data._batches
                if encoded.sentences[positions.sent_id[r]].input_ids[positions.pos[r]] != positions.orig_id[r]:
                    raise ValueError(f"row {r}: positions do not match encoded")
        if mode == "visible":
            o = np.argsort(positions.sent_id, kind="stable")
            sid = positions.sent_id[o]
            starts = np.r_[0, np.flatnonzero(np.diff(sid)) + 1]
            self.sent = sid[starts].astype(np.int64)
            self.mod_pos = np.full(len(starts), -1, dtype=np.int64)
            self.mod_tok = np.zeros(len(starts), dtype=np.int64)
            self.ptr = np.r_[starts, n].astype(np.int64)
            self.rows = rows[o]
            self.gpos = positions.pos[o].astype(np.int64)
        elif mode == "masked":
            self.sent = positions.sent_id.astype(np.int64)
            self.mod_pos = positions.pos.astype(np.int64)
            self.mod_tok = np.full(n, encoded.mask_id, dtype=np.int64)
            self.ptr = np.arange(n + 1, dtype=np.int64)
            self.rows, self.gpos = rows, positions.pos.astype(np.int64)
        elif mode == "shuffled":
            hs, hp = host
            self.sent = hs.astype(np.int64)
            self.mod_pos = hp.astype(np.int64)
            self.mod_tok = positions.orig_id.astype(np.int64)
            self.ptr = np.arange(n + 1, dtype=np.int64)
            self.rows, self.gpos = rows, hp.astype(np.int64)
        else:
            raise ValueError(mode)
        self.gpos = self.gpos + int(read_offset)
        self.encoded = encoded
        self.length = np.array([len(encoded.sentences[s]) for s in self.sent])

    def __len__(self):
        return len(self.sent)

    def batches(self, batch_size: int) -> list[np.ndarray]:
        order = np.argsort(-self.length, kind="stable")
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]

    def make(self, jobs: np.ndarray):
        seqs = []
        for j in jobs:
            ids = self.encoded.sentences[self.sent[j]].input_ids.astype(np.int64).copy()
            if self.mod_pos[j] >= 0:
                ids[self.mod_pos[j]] = self.mod_tok[j]
            seqs.append(ids)
        input_ids, am = D.pad_batch(seqs, self.encoded.pad_id)
        bidx, rows, gpos = [], [], []
        for b, j in enumerate(jobs):
            a, e = self.ptr[j], self.ptr[j + 1]
            bidx.append(np.full(e - a, b))
            rows.append(self.rows[a:e])
            gpos.append(self.gpos[a:e])
        return input_ids, am, np.concatenate(bidx), np.concatenate(rows), np.concatenate(gpos)


@torch.no_grad()
def _consistency(rm, h: torch.Tensor, K: int) -> dict:
    """Compare p, top-1 and PR(F_h) between live fp32 h and its fp16 rounding."""
    h32 = h.float()
    h16 = h32.half().float()
    lp32 = torch.log_softmax(rm.logits(h32), -1)
    lp16 = torch.log_softmax(rm.logits(h16), -1)
    kl = (lp32.exp() * (lp32 - lp16)).sum(-1).clamp_min(0)
    top = (lp32.argmax(-1) == lp16.argmax(-1)).float()
    n_pr = min(len(h), 128)
    out = {"kl": kl.cpu().numpy(), "top1": top.cpu().numpy(),
           "max_abs_dlogp_top1": (lp32.max(-1).values - lp16.gather(-1, lp32.argmax(-1, keepdim=True)).squeeze(-1)).abs().cpu().numpy()}
    prs = []
    for hh in (h32[:n_pr], h16[:n_pr]):
        f = fz.fisher_factors(rm, hh, K=K, space="h")
        prs.append(C.pr_from_factor(f["M"])[1])
    rel = ((prs[0] - prs[1]).abs() / prs[0].clamp_min(1e-30)).cpu().numpy()
    out["pr_rel"] = rel
    return out


def run_store(cfg: C.Config, rm, variant: str, set_name: str, cond: str, encoded: D.Encoded,
              positions: D.Positions, host=None) -> dict | None:
    """Fill one PositionStore (resumable). Returns the consistency record if computed now."""
    path = C.store_path(cfg, variant, set_name, cond)
    n, d = len(positions), rm.d
    if (path / "meta.json").exists():
        st = PositionStore.open(path, mode="r+")
        if st.meta.get("complete"):
            C.log(f"{variant}/{set_name}_{cond}: complete ({n} rows), skipping")
            return None
        if st.n != n:
            raise ValueError(f"{path}: store has {st.n} rows, positions have {n}")
    else:
        extra = {"variant": variant, "set": set_name, "max_len": cfg.max_len}
        if rm.read_offset or cfg.min_pos:
            extra.update(read_offset=int(rm.read_offset), min_pos=int(cfg.min_pos))
        st = PositionStore(path).create(n, {"h": ((d,), "float16")}, model=cfg.model_name,
                                        condition=cond, K=None, seed=cfg.seed, extra=extra)
    if int(st.meta["extra"].get("read_offset", 0)) != rm.read_offset:
        raise ValueError(f"{path}: store has read_offset {st.meta['extra'].get('read_offset', 0)}, "
                         f"model has {rm.read_offset}")
    mode = "shuffled" if set_name == "shuffled" else cond
    jobs = Jobs(encoded, positions, mode, host, read_offset=rm.read_offset)
    batches = jobs.batches(cfg.fwd_batch)
    written = st.written_mask()
    n_done = int(written.sum())
    prog = C.Progress(n, f"forward {variant}/{set_name}_{cond}", done=n_done)
    cons, cons_rows = [], 0
    t0, n_seq = time.time(), 0
    for bi, jb in enumerate(batches):
        a, e = jobs.ptr[jb], jobs.ptr[jb + 1]
        rows_b = np.concatenate([jobs.rows[x:y] for x, y in zip(a, e)])
        if written[rows_b].all():
            continue
        n_new = int((~written[rows_b]).sum())
        input_ids, am, bidx, rows, gpos = jobs.make(jb)
        h = rm.hidden(input_ids, am)                                  # (B, L, d) fp32
        hb = h[torch.from_numpy(bidx).to(h.device), torch.from_numpy(gpos).to(h.device)]
        st.write(rows, h=hb.half())
        n_seq += len(jb)
        if cons_rows < cfg.consistency_rows:
            cons.append(_consistency(rm, hb, cfg.K))
            cons_rows += len(hb)
        prog.update(n_new)
        if bi % 50 == 0:
            st.flush()
    st.finalize()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    dt = time.time() - t0
    C.log(f"{variant}/{set_name}_{cond}: {n_seq} sequences in {dt:.1f}s "
          f"({n_seq / max(dt, 1e-9):.0f} seq/s)")
    if not cons:
        return None
    cat = {k: np.concatenate([c[k] for c in cons]) for k in cons[0]}
    return {"n_rows": int(len(cat["kl"])), "kl_mean": float(cat["kl"].mean()),
            "kl_median": float(np.median(cat["kl"])), "kl_max": float(cat["kl"].max()),
            "top1_agreement": float(cat["top1"].mean()),
            "max_abs_dlogp_top1": float(cat["max_abs_dlogp_top1"].max()),
            "pr_h_rel_diff_median": float(np.median(cat["pr_rel"])),
            "pr_h_rel_diff_max": float(cat["pr_rel"].max()),
            "n_pr_rows": int(len(cat["pr_rel"])),
            "seq_per_s": n_seq / max(dt, 1e-9), "seconds": dt}


@torch.no_grad()
def offset_check(cfg: C.Config, rm, encoded: D.Encoded, positions: D.Positions) -> dict:
    """Read-offset and head-split check on the first ``cfg.offset_check_rows`` rows of ``positions``
    for every condition of ``cfg`` (see module docstring). Returns a JSON-able dict; does not assert."""
    n = min(cfg.offset_check_rows, len(positions))
    pos = positions.subset(np.arange(n))
    wrong = -1 if rm.read_offset == 0 else 0
    out = {"read_offset": int(rm.read_offset), "wrong_offset": wrong, "n_rows": int(n), "conditions": {}}
    max_diff, max_scale = 0.0, 0.0
    for cond in cfg.conditions:
        jobs = Jobs(encoded, pos, cond, read_offset=0)       # gpos = studied position
        hit = {0: 0, 1: 0}
        nll, cnt = 0.0, 0
        for jb in jobs.batches(32):                           # full (B, L, V) logits: keep B small
            input_ids, am, bidx, rows, gpos = jobs.make(jb)
            ref = rm.hf_logits(input_ids, am)
            split = rm.logits(rm.hidden(input_ids, am))
            m = am.to(ref.device).bool()
            max_diff = max(max_diff, float((split - ref)[m].abs().max()))
            max_scale = max(max_scale, float(ref[m].abs().max()))
            tgt = torch.as_tensor(pos.orig_id[rows], dtype=torch.long, device=ref.device)
            b = torch.as_tensor(bidx, device=ref.device)
            for k, off in ((0, rm.read_offset), (1, wrong)):
                g = torch.as_tensor(gpos + off, device=ref.device)
                lg = ref[b, g]
                hit[k] += int((lg.argmax(-1) == tgt).sum())
                if k == 0:
                    nll += float(-torch.log_softmax(lg, -1).gather(-1, tgt[:, None]).sum())
            cnt += len(rows)
        out["conditions"][cond] = {"acc_read_offset": hit[0] / cnt, "acc_wrong_offset": hit[1] / cnt,
                                   "nll_read_offset": nll / cnt}
    out["max_abs_logit_diff_split_vs_hf"] = max_diff
    out["max_abs_logit"] = max_scale
    prim = out["conditions"][cfg.primary]
    out["head_split_ok"] = bool(max_diff <= 1e-4 * max(max_scale, 1.0))
    out["offset_ok"] = bool(prim["acc_read_offset"] >= max(2 * prim["acc_wrong_offset"], prim["acc_wrong_offset"] + 0.1))
    return out


def run(cfg: C.Config) -> None:
    with C.StageTimer(cfg, "extract"):
        C.set_seeds(cfg.seed)
        tok = C.load_tokenizer(cfg)
        build_positions(cfg, tok)
        pdir = cfg.pdir
        if (pdir / "positions_summary.json").exists() and not (cfg.out / "extract" / "positions_summary.json").exists():
            C.write_json(cfg.out / "extract" / "positions_summary.json", C.read_json(pdir / "positions_summary.json"))
        sc = sets_conds(cfg)
        stores_done = all(
            (C.store_path(cfg, v, s, c) / "meta.json").exists()
            and C.read_json(C.store_path(cfg, v, s, c) / "meta.json").get("complete")
            for v in cfg.variants for s, c in sc)
        ocheck_path = cfg.out / "extract" / "offset_check.json"
        ocheck = C.read_json(ocheck_path) if ocheck_path.exists() else {}
        need_check = cfg.offset_check and any(v not in ocheck for v in cfg.variants)
        if stores_done and not need_check:
            C.log("all stores complete")
        else:
            _, enc = C.load_corpus(cfg, tok)
            wic = build_wic(cfg, tok)[2] if cfg.with_wic else None
            sets = {}
            for s in {x for x, _ in sc}:
                sets[s] = load_positions(pdir / f"{s}.npz")
            if (sets["uniform"][0].pos < cfg.min_pos).any():
                raise ValueError(f"positions in {pdir} violate min_pos = {cfg.min_pos}")
            cons_path = cfg.out / "extract" / "consistency.json"
            cons = C.read_json(cons_path) if cons_path.exists() else {}
            for variant in cfg.variants:
                rm = C.load_variant(cfg, variant)
                if rm.read_offset and cfg.min_pos < 2:
                    raise ValueError(f"read_offset {rm.read_offset} needs min_pos >= 2")
                if rm.causal != ("next" in cfg.conditions) or (rm.causal and tuple(cfg.conditions) != ("next",)):
                    raise ValueError(f"conditions {cfg.conditions} do not fit a {'causal' if rm.causal else 'bidirectional'} model")
                if cfg.offset_check and variant not in ocheck:
                    oc = offset_check(cfg, rm, enc, sets["uniform"][0])
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    ocheck[variant] = oc
                    C.write_json(ocheck_path, ocheck)
                    prim = oc["conditions"][cfg.primary]
                    C.log(f"offset check {variant}: {cfg.primary} acc at offset {oc['read_offset']} "
                          f"{prim['acc_read_offset']:.3f}, at offset {oc['wrong_offset']} {prim['acc_wrong_offset']:.3f}; "
                          f"head split max |dlogit| {oc['max_abs_logit_diff_split_vs_hf']:.2e}")
                    if not oc["head_split_ok"]:
                        raise AssertionError(f"split head does not reproduce HF logits: {oc}")
                    if variant == "trained" and not oc["offset_ok"]:
                        raise AssertionError(f"read offset {rm.read_offset} is not clearly better than "
                                             f"{oc['wrong_offset']}: {oc['conditions']}")
                for set_name, cond in sc:
                    pos, extra = sets[set_name]
                    encoded = wic.encoded if set_name == "wic" else enc
                    host = (extra["host_sent_id"], extra["host_pos"]) if set_name == "shuffled" else None
                    rec = run_store(cfg, rm, variant, set_name, cond, encoded, pos, host)
                    if rec is not None:
                        cons[f"{variant}/{set_name}_{cond}"] = rec
                        C.write_json(cons_path, cons)
                del rm
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
        sizes = {f"{v}/{s}_{c}": C.dir_size(C.store_path(cfg, v, s, c)) for v in cfg.variants for s, c in sc}
        C.write_json(cfg.out / "extract" / "disk.json",
                     {"bytes_per_store": sizes, "total_bytes": sum(sizes.values()),
                      "positions_bytes": C.dir_size(pdir)})
        C.log(f"cache size on disk: {sum(sizes.values()) / 2 ** 30:.2f} GiB")

"""Follow-up analyses of the Ettin 17M run (see ``readout_geometry.run_followup``).

* :func:`shuffle_diag` (part A2): the output distribution at the read position for the
  shuffled-context rows (studied token written into a foreign host sentence at a slot with the same
  word-initial flag, read there), the ``visible`` and ``masked`` type rows, and a within-sentence
  baseline (studied token written at another slot of its OWN sentence, same word-initial flag;
  computed live on a subsample). Statistics per row: top-1 = studied token, p(studied token),
  H(p), p(the token originally at the slot) (host token; for visible/masked rows the slot holds
  the studied token itself).
* :func:`entropy_tables` (part C) and :func:`trace_h2` (part D) from the stored E1 / E2 /
  e2_pairs outputs.
"""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import numpy as np
import torch

from .. import fisher as fz
from ..cache import PositionStore
from . import common as C
from .extract import Jobs, load_positions

#: fixed absolute entropy bin edges (nats), shared by all models
H_EDGES = (0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, float("inf"))
#: coarser edges for type-level (mean H over a type's positions) binning
H_EDGES_TYPES = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, float("inf"))


def bin_labels(edges) -> list[str]:
    def f(x):
        return "inf" if not np.isfinite(x) else (f"{x:g}")
    return [f"[{f(a)}, {f(b)})" for a, b in zip(edges[:-1], edges[1:])]


def bin_index(x, edges) -> np.ndarray:
    """Bin of each value for half-open bins [e_k, e_{k+1}); -1 for NaN or values below e_0."""
    x = np.asarray(x, dtype=np.float64)
    b = np.searchsorted(np.asarray(edges, dtype=np.float64), x, side="right") - 1
    b[~np.isfinite(x) | (x < edges[0])] = -1
    b[b >= len(edges) - 1] = len(edges) - 2
    return b


# --------------------------------------------------------------------------------------------
# A2: output distribution on shuffled-context rows


@torch.no_grad()
def dist_stats(rm, h: torch.Tensor, target: np.ndarray, slot_tok: np.ndarray | None = None,
               batch: int = 256) -> dict:
    """Per row of states ``h`` (n, d): top-1 == target, p(target), H(p) (nats), p(slot_tok)."""
    out = {"top1": [], "p_target": [], "H": [], "p_slot": []}
    for a in range(0, len(h), batch):
        hb = h[a:a + batch].to(rm.device, torch.float32)
        logp = torch.log_softmax(rm.logits(hb), -1)
        t = torch.as_tensor(target[a:a + batch], dtype=torch.long, device=logp.device)
        out["top1"].append((logp.argmax(-1) == t).cpu().numpy())
        out["p_target"].append(logp.gather(-1, t[:, None]).squeeze(-1).exp().cpu().double().numpy())
        out["H"].append(fz.entropy_from_logprobs(logp).cpu().double().numpy())
        if slot_tok is not None:
            s = torch.as_tensor(slot_tok[a:a + batch], dtype=torch.long, device=logp.device)
            out["p_slot"].append(logp.gather(-1, s[:, None]).squeeze(-1).exp().cpu().double().numpy())
        del logp
    return {k: np.concatenate(v) if v else None for k, v in out.items()}


def within_sentence_plan(encoded, positions, seed: int, min_pos: int = 1) -> np.ndarray:
    """For each row, another non-special slot (>= min_pos) of its own sentence with the same
    word-initial flag (any other non-special slot if none); -1 if the sentence has no other slot."""
    rng = np.random.default_rng(seed)
    out = np.full(len(positions), -1, dtype=np.int64)
    for i in range(len(positions)):
        s = encoded.sentences[int(positions.sent_id[i])]
        p = int(positions.pos[i])
        ok = ~s.special
        ok[:min_pos] = False
        ok[p] = False
        same = ok & (s.word_initial == bool(positions.word_initial[i]))
        cand = np.flatnonzero(same) if same.any() else np.flatnonzero(ok)
        if len(cand):
            out[i] = cand[rng.integers(len(cand))]
    return out


@torch.no_grad()
def live_states(cfg, rm, encoded, positions, host_sent, host_pos, batch: int = 64) -> torch.Tensor:
    """Hidden state at ``host_pos`` (+ read offset) of host sentence with the studied token written
    at ``host_pos`` (the shuffled-context construction), fp32 CPU (n, d)."""
    jobs = Jobs(encoded, positions, "shuffled", (np.asarray(host_sent), np.asarray(host_pos)),
                read_offset=rm.read_offset)
    H = torch.zeros(len(positions), rm.d)
    for jb in jobs.batches(batch):
        input_ids, am, bidx, rows, gpos = jobs.make(jb)
        h = rm.hidden(input_ids, am)
        H[torch.from_numpy(rows)] = h[torch.from_numpy(bidx).to(h.device),
                                      torch.from_numpy(gpos).to(h.device)].float().cpu()
    return H


def _summ(st: dict, type_of_row: np.ndarray | None = None) -> dict:
    o = {"n": int(len(st["H"])),
         "top1_is_studied": float(np.mean(st["top1"])),
         "p_studied_median": float(np.median(st["p_target"])), "p_studied_mean": float(np.mean(st["p_target"])),
         "H_median": float(np.median(st["H"])), "H_mean": float(np.mean(st["H"]))}
    if st.get("p_slot") is not None:
        o["p_slot_token_median"] = float(np.median(st["p_slot"]))
        o["p_slot_token_mean"] = float(np.mean(st["p_slot"]))
    if type_of_row is not None:
        import pandas as pd
        g = pd.DataFrame({"t": type_of_row, "top1": st["top1"].astype(float), "H": st["H"]}).groupby("t").mean()
        o["types_median_top1_rate"] = float(g["top1"].median())
        o["types_median_mean_H"] = float(g["H"].median())
    return o


def shuffle_diag(cfg: C.Config, out_json: Path, n_within: int = 16000) -> dict:
    """Part A2 for one model (trained variant). ``cfg`` must have the shuffled store."""
    t0 = time.time()
    tok = C.load_tokenizer(cfg)
    _, enc = C.load_corpus(cfg, tok)
    tpos, _ = load_positions(cfg.pdir / "types.npz")
    spos, extra = load_positions(cfg.pdir / "shuffled.npz")
    assert np.array_equal(tpos.orig_id, spos.orig_id) and np.array_equal(tpos.pos, spos.pos)
    hs, hp = extra["host_sent_id"].astype(np.int64), extra["host_pos"].astype(np.int64)
    host_tok = np.array([enc.sentences[s].input_ids[p] for s, p in zip(hs, hp)], dtype=np.int64)
    rm = C.load_variant(cfg, "trained")
    res = {"model": cfg.model_name, "read_offset": int(rm.read_offset), "n_rows": int(len(tpos))}
    # marker / word-initial bookkeeping (BPE: does the inserted token's form fit the slot?)
    host_wi = np.array([enc.sentences[s].word_initial[p] for s, p in zip(hs, hp)])
    res["slot_word_initial_matches"] = float(np.mean(host_wi == tpos.word_initial))
    res["inserted_equals_host_token"] = float(np.mean(host_tok == tpos.orig_id))
    toks = np.asarray(tok.convert_ids_to_tokens(list(range(len(tok)))), dtype=object)
    if any(str(t).startswith("Ġ") for t in toks[:5000]):
        marked = np.array([str(t).startswith("Ġ") for t in toks])
        res["bpe_marker_matches_host_token"] = float(np.mean(marked[tpos.orig_id] == marked[host_tok]))
        res["bpe_inserted_marked"] = float(np.mean(marked[tpos.orig_id]))
    sets = {}
    for name, set_name, cond, slot in (("visible", "types", "visible", None), ("masked", "types", "masked", None),
                                       ("shuffled", "shuffled", "visible", host_tok)):
        p = C.store_path(cfg, "trained", set_name, cond)
        if not (p / "meta.json").exists():
            continue
        h = torch.from_numpy(PositionStore.open(p).get("h"))
        st = dist_stats(rm, h, tpos.orig_id.astype(np.int64), slot)
        if slot is None:
            st["p_slot"] = st["p_target"]
        sets[name] = st
        res[name] = _summ(st, tpos.orig_id)
        if name == "shuffled" and "bpe_marker_matches_host_token" in res:
            mm = marked[tpos.orig_id] == marked[host_tok]
            res["shuffled_bpe_marker_matched"] = _summ({k: v[mm] for k, v in st.items()}, tpos.orig_id[mm])
            res["shuffled_bpe_marker_mismatched"] = _summ({k: v[~mm] for k, v in st.items()}, tpos.orig_id[~mm])
    # within-sentence baseline on a subsample (live forward passes)
    rng = C.np_rng(cfg.seed, "shuffle_diag_within")
    sub = np.sort(rng.choice(len(tpos), min(n_within, len(tpos)), replace=False))
    psub = tpos.subset(sub)
    wp = within_sentence_plan(enc, psub, C.subseed(cfg.seed, "within_plan"), min_pos=max(1, cfg.min_pos))
    ok = wp >= 0
    psub, sub, wp = psub.subset(np.flatnonzero(ok)), sub[ok], wp[ok]
    Hw = live_states(cfg, rm, enc, psub, psub.sent_id.astype(np.int64), wp)
    slot_w = np.array([enc.sentences[s].input_ids[p] for s, p in zip(psub.sent_id, wp)], dtype=np.int64)
    stw = dist_stats(rm, Hw, psub.orig_id.astype(np.int64), slot_w)
    res["within_sentence"] = _summ(stw, psub.orig_id)
    res["within_sentence"]["slot_word_initial_matches"] = float(np.mean(
        np.array([enc.sentences[s].word_initial[p] for s, p in zip(psub.sent_id, wp)]) == psub.word_initial))
    # the same subsample for the cached sets, so the baseline is compared on identical rows
    res["subsample"] = {name: _summ({k: (v[sub] if v is not None else None) for k, v in st.items()}, psub.orig_id)
                        for name, st in sets.items()}
    res["subsample"]["within_sentence"] = res["within_sentence"]
    res["n_within"] = int(len(sub))
    res["seconds"] = time.time() - t0
    del rm
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    C.write_json(out_json, res)
    C.log(f"shuffle_diag {cfg.model_name}: {time.time() - t0:.1f}s -> {out_json}")
    return res


# --------------------------------------------------------------------------------------------
# configs of the follow-up stages


def ettin_cfg(model: str, size: str = "17m", smoke: bool = False, out=None) -> C.Config:
    return C.get_ettin_config(model, size, smoke, out)


def e2_shufpool_configs(size="17m", smoke=False, out=None) -> list:
    """E2 with Cov_all from the pooled rows of the processed set (visible types / shuffled rows):
    Ettin encoder (exact) and BERT M1 (top-K, from the recheck clone)."""
    from ..run_followup import m1_recheck_config
    enc = dataclasses.replace(ettin_cfg("ettin-encoder", size, smoke, out), variants=("trained",),
                              conditions=("visible",), e2_shuffled=True, e2_dir="e2_shufpool",
                              e2_cov_all="pooled", exact_batch=192)   # parts of 50 types (resumable)
    bert = dataclasses.replace(m1_recheck_config(), conditions=("visible",), e2_shuffled=True,
                               e2_dir="e2_shufpool", e2_cov_all="pooled")
    return [enc, bert]


def e2_topk_config(model: str, size="17m", smoke=False, out=None) -> C.Config:
    """Part E: the M1 top-K path (K = 256) on the trained primary condition (+ encoder visible)."""
    cfg = ettin_cfg(model, size, smoke, out)
    conds = cfg.conditions if model == "ettin-encoder" else cfg.conditions[:1]
    return dataclasses.replace(cfg, variants=("trained",), conditions=tuple(conds), e2_shuffled=False,
                               fisher_mode="topk", e2_dir="e2_topk", e2_part_types=25)


def root_of(size="17m", smoke=False, out=None) -> Path:
    root = Path(out) if out is not None else Path(f"runs/rg/ettin{size}")
    return root.with_name(root.name + "_smoke") if smoke else root


def main_stage(a) -> None:
    models = list(C.ETTIN_ORDER) if not a.models else [
        m if m.startswith("ettin-") else f"ettin-{m}" for m in a.models.split(",")]
    root = root_of(a.size, a.smoke, a.out)
    fdir = root / "followup"
    if a.stage == "shuffle_diag":
        from ..run_followup import m1_recheck_config
        cfgs = {"bert-base-uncased": m1_recheck_config(),
                "ettin-encoder": ettin_cfg("ettin-encoder", a.size, a.smoke, a.out)}
        for name, cfg in cfgs.items():
            if a.models and name not in models:
                continue
            cfg.device = a.device
            f = fdir / f"shuffle_diag_{name}.json"
            if not f.exists():
                shuffle_diag(cfg, f)
        from . import e2_context
        for cfg in e2_shufpool_configs(a.size, a.smoke, a.out):
            cfg.device = a.device
            C.log(f"##### {cfg.model_name}: e2 with pooled Cov_all -> {cfg.out / cfg.e2_dir}")
            e2_context.run(cfg)
    elif a.stage == "e2_topk":
        from . import e2_context
        for m in models:
            cfg = e2_topk_config(m, a.size, a.smoke, a.out)
            cfg.device = a.device
            C.log(f"##### {cfg.model_name}: e2 top-K -> {cfg.out / cfg.e2_dir}")
            e2_context.run(cfg)
    elif a.stage == "e2_pairs":
        from . import e2_pairs
        e2_pairs.run_all(models, a.size, a.smoke, a.out, device=a.device, with_bert=not a.models or "bert" in a.models)
    elif a.stage == "tables":
        from . import followup_tables
        followup_tables.run(models, root)
    elif a.stage == "report":
        from . import report_ettin
        report_ettin.run(a.size, a.smoke, a.out)


# --------------------------------------------------------------------------------------------
# radial-direction probe (caveat for part B)


@torch.no_grad()
def radial_probe(cfg, variant: str, cond: str, n: int = 64, seed: int = 0) -> dict:
    """Normalised curvature q(x) = (x^T F(h) x / ||x||²) / (tr F / d) of the exact F_h at ``n`` random
    ``types`` positions along: the position's own direction h, another position's direction, the mean
    of the states, and the centred state h - mean. q = 1 is the average direction."""
    rm = C.load_variant(cfg, variant)
    st = PositionStore.open(C.store_path(cfg, variant, "types", cond))
    rows = np.sort(C.np_rng(seed, "radial_probe").choice(st.n, n, replace=False))
    H = torch.from_numpy(st.get("h")[rows].astype(np.float32))
    out = {"own": [], "other": [], "mean": [], "centred": []}
    mu = H.double().mean(0, keepdim=True)
    ef = fz.ExactFisher(rm.W, k_head=cfg.exact_k_head)
    for a in range(0, n, 32):
        h = H[a:a + 32].to(rm.device)
        p = torch.softmax(rm.logits(h), -1)
        F_ = fz.pullback_matrix(ef.fg(p), rm.head.head_u(h), rm.head).cpu().double()
        d = F_.shape[-1]
        tr = torch.diagonal(F_, dim1=1, dim2=2).sum(-1)
        Hd = H[a:a + 32].double()

        def q(x):
            return ((torch.einsum("nd,nde,ne->n", x, F_, x) / x.square().sum(-1)) / (tr / d)).numpy()
        out["own"].append(q(Hd))
        out["other"].append(q(H.double()[(np.arange(a, a + len(Hd)) + 1) % n]))
        out["mean"].append(q(mu.expand_as(Hd)))
        out["centred"].append(q(Hd - mu))
        del p, F_
    del rm
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return {k: float(np.median(np.concatenate(v))) for k, v in out.items()} | {"n": n}

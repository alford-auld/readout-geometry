"""S5 (milestone M1): learned pairings in attention (spec sections 2.4, 5 S5, 6 H6, 7).

Run::

    .venv/bin/python -m codebook_geometry.experiments.s5_pairings \
        [--model google/flan-t5-base] [--out runs/cg/s5] [--n-sentences 32] \
        [--matched-layers 0,6,11] [--n-sentences-matched 12] [--m 4] [--parts 1,2,3]

Part 1 (weights only). ||Omega||_F / ||S||_F per head for B = W_Q^T W_K, for encoder self-,
    decoder self- and cross-attention; trained model, a random-init model of the same config, and
    the Monte-Carlo / analytic value for independent Gaussian W_Q, W_K of the same shape.
    Two coordinate conventions ("variants"):
      ``raw``    B on the layer-normed stream as HF feeds it (g * x / rms(x));
      ``folded`` the sub-layer's T5LayerNorm gain g is folded into the weights (W diag(g)), so B
                 acts on x / rms(x), i.e. on residual-stream coordinates. Self-attention: gain of
                 ``layer[0].layer_norm`` on both Q and K. Cross-attention: decoder
                 ``layer[1].layer_norm`` gain on Q only; K reads the encoder output H, which already
                 is final-normed (gain included), so K is left as is.
    Both are congruent (B' = D_q B D_k), so the S / Omega split is defined in both, but the norms
    and the Darboux pairs differ. ``folded`` is the primary convention (it is the space of the
    Fisher pull-back used in Part 3).
Part 2 (weights only). Darboux strengths omega_k per head: participation ratio of omega^2, top-pair
    shares, gaps omega_m / omega_{m+1}; consistency of top-m pair subspaces across the heads of a
    layer (mean cos^2 of principal angles) against the Haar baseline 2m/d and against the stricter
    "own span" baseline E = 2m tr(P_A P_B) / (r_A r_B) (each head's 2m-subspace Haar-random inside
    its own span[W_Q^T, W_K^T]).
Part 3 (straddle test, exploratory). Local visible subspaces (95% trace) of the accumulated
    teacher-forced Fisher at each encoder position under paraphrase decoding, cached per
    sentence. Plane-level straddle score of the top-m Darboux pairs (primary) and the
    basis-dependent raw score (secondary), against random pairs (unrestricted and within the
    head's own span; omega-weighted and unweighted). Spaces:
      ``cross``          cross-attention pairs vs the Fisher about H (final encoder output): the
                         space W_K reads; the Q side is decoder space (the split is formal);
      ``enc_matched``    encoder self-attention of block l vs the Fisher about the input of block l
                         (layer=l pull-back): the space that block's Q and K read;
      ``enc_mismatched`` encoder self-attention of every block vs the Fisher about H: MISMATCHED
                         space (layer-l heads do not read H); reported only as a labelled contrast.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..pairing import DarbouxResult, darboux_pairs, form_norms, straddle_scores
from ..stats import bootstrap_ci, empirical_pvalue
from ..subspace import as_np64, orthonormal_rows, principal_angles, rank_at_threshold

KINDS = (("encoder", "self"), ("decoder", "self"), ("decoder", "cross"))
VARIANTS = ("raw", "folded")
MS = (1, 2, 4, 8)
STATS = ("score", "straddle", "raw_score", "raw_straddle", "lam1", "lam2")
# observed, null in R^d, null within the head's span, null re-pairing the head's own top-2m vectors
SOURCES = ("obs", "nall", "nwin", "nshuf")
WEIGHTINGS = ("u", "w")                    # unweighted, omega-weighted
COLS = [f"{s}_{w}_{k}" for s in SOURCES for w in WEIGHTINGS for k in STATS] + ["kvis", "qvis", "r", "rd"]
POS_TYPES = {0: "source", 1: "prefix", 2: "special"}
THRESHOLDS = (0.90, 0.95, 0.99)

def _show_path(p) -> str:
    """Path as printed in reports: relative to the repository root, never absolute."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(Path(__file__).resolve().parents[2]))
    except ValueError:
        return p.name



def kind_tag(stack: str, kind: str) -> str:
    return {"encoder/self": "enc_self", "decoder/self": "dec_self", "decoder/cross": "cross"}[f"{stack}/{kind}"]


# ============================================================================================
# weights


def module_gains(cm, stack: str, kind: str, layer: int):
    """(g_q, g_k) T5LayerNorm gains to fold into W_Q / W_K (numpy (d,) or None)."""
    blk = getattr(cm.model, stack).block[layer]
    if kind == "self":
        g = as_np64(blk.layer[0].layer_norm.weight)
        return g, g
    return as_np64(blk.layer[1].layer_norm.weight), None


def head_weights(cm, stack: str, kind: str, layer: int, variant: str, zero_cols=None):
    """(Wq, Wk) each (n_heads, d_kv, d) float64 for one attention module and variant.
    ``zero_cols``: residual coordinates to project out (columns set to zero)."""
    aw = cm.attention_weights(stack, kind, layer)
    H, k = aw.n_heads, aw.d_kv
    Wq = as_np64(aw.q).reshape(H, k, -1) * aw.scaling
    Wk = as_np64(aw.k).reshape(H, k, -1)
    if variant == "folded":
        gq, gk = module_gains(cm, stack, kind, layer)
        if gq is not None:
            Wq = Wq * gq
        if gk is not None:
            Wk = Wk * gk
    elif variant != "raw":
        raise ValueError(variant)
    if zero_cols is not None and len(zero_cols):
        Wq, Wk = Wq.copy(), Wk.copy()
        Wq[..., zero_cols] = 0.0
        Wk[..., zero_cols] = 0.0
    return Wq, Wk


def modules(cm):
    for stack, kind in KINDS:
        n = cm.n_enc_layers if stack == "encoder" else cm.n_dec_layers
        for layer in range(n):
            yield stack, kind, layer


# ============================================================================================
# Part 1


def gaussian_ratio(d_kv: int, d: int, n_mc: int = 200, seed: int = 0) -> dict:
    """||Omega||/||S|| for B = W_Q^T W_K with i.i.d. N(0,1) W_Q, W_K (d_kv, d).

    Analytic: E||B||^2 = d_kv d^2, E tr(B^2) = d_kv d (per unit variance), so
    E||Omega||^2 / E||S||^2 = (d - 1)/(d + 1) and the ratio is ~ sqrt((d - 1)/(d + 1))."""
    rng = np.random.default_rng(seed)
    r = np.array([form_norms(rng.standard_normal((d_kv, d)), rng.standard_normal((d_kv, d)))["ratio"]
                  for _ in range(n_mc)])
    return {"analytic": float(np.sqrt((d - 1) / (d + 1))), "mc_mean": float(r.mean()),
            "mc_sd": float(r.std(ddof=1)), "mc_min": float(r.min()), "mc_max": float(r.max()),
            "n_mc": n_mc, "d_kv": d_kv, "d": d}


def part1(cm, label: str) -> list[dict]:
    """Per-head form norms for every module and variant."""
    rows = []
    for stack, kind, layer in modules(cm):
        for variant in VARIANTS:
            Wq, Wk = head_weights(cm, stack, kind, layer, variant)
            for h in range(Wq.shape[0]):
                fn = form_norms(Wq[h], Wk[h])
                rows.append({"model": label, "type": kind_tag(stack, kind), "layer": layer, "head": h,
                             "variant": variant, **fn})
    return rows


# ============================================================================================
# Part 2


def omega_stats(omega, ms=MS) -> dict:
    """Concentration of a Darboux spectrum (omega descending)."""
    w2 = np.asarray(omega, dtype=np.float64) ** 2
    tot = w2.sum()
    out = {"n_pairs": int(len(w2)), "pr": float(tot ** 2 / np.sum(w2 ** 2)) if tot > 0 else float("nan"),
           "omega1": float(np.sqrt(w2[0])) if len(w2) else float("nan")}
    for m in ms:
        out[f"share_{m}"] = float(w2[:m].sum() / tot) if tot > 0 else float("nan")
        om = np.sqrt(w2)
        out[f"gap_{m}"] = float(om[m - 1] / om[m]) if len(om) > m and om[m] > 0 else float("nan")
    return out


def span_baseline(res_a: DarbouxResult, res_b: DarbouxResult, m: int) -> float:
    """E mean_cos2 when each head's top-m pair subspace (2m dims) is Haar-random inside its own
    span: 2m tr(P_A P_B) / (r_A r_B)."""
    A, B = res_a.basis, res_b.basis
    return float(2 * m * np.sum((A @ B.T) ** 2) / (A.shape[0] * B.shape[0]))


def layer_consistency(results: list[DarbouxResult], ms=MS) -> dict:
    """Pairwise (over heads) principal-angle consistency of top-m pair subspaces, per m."""
    H = len(results)
    d = results[0].basis.shape[1]
    out = {}
    for m in ms:
        if any(len(r.omega) < m for r in results):
            continue
        obs, span = [], []
        S = [r.pair_subspace(m) for r in results]
        for i in range(H):
            for j in range(i + 1, H):
                obs.append(principal_angles(S[i], S[j])["mean_cos2"])
                span.append(span_baseline(results[i], results[j], m))
        gaps = [r.omega[m - 1] / r.omega[m] if len(r.omega) > m and r.omega[m] > 0 else np.nan
                for r in results]
        obs, span = np.array(obs), np.array(span)
        out[m] = {"mean_cos2": float(obs.mean()), "max_cos2": float(obs.max()),
                  "random": 2 * m / d, "span": float(span.mean()),
                  "ratio_random": float(obs.mean() / (2 * m / d)), "ratio_span": float(obs.mean() / span.mean()),
                  "median_gap": float(np.nanmedian(gaps)), "min_gap": float(np.nanmin(gaps)),
                  "frac_gap_gt_1.1": float(np.mean(np.array(gaps) > 1.1))}
    return out


def gaussian_darboux(d_kv: int, d: int, n_mc: int = 20, seed: int = 1, ms=MS) -> dict:
    """Spectrum statistics and top-m consistency for i.i.d. Gaussian heads (MC)."""
    rng = np.random.default_rng(seed)
    res = [darboux_pairs(rng.standard_normal((d_kv, d)), rng.standard_normal((d_kv, d))) for _ in range(n_mc)]
    st = [omega_stats(r.omega, ms) for r in res]
    out = {k: float(np.nanmean([s[k] for s in st])) for k in st[0]}
    cons = layer_consistency(res[: min(n_mc, 12)], ms)
    out["consistency"] = {str(m): v for m, v in cons.items()}
    return out


def part2(cm, label: str, variants=VARIANTS, ms=MS, keep: str | None = "folded", zero_cols=None):
    """Darboux spectra and layer consistency. Returns (rows, consistency, spectra, darboux) where
    ``darboux[(type, layer)]`` is the list of per-head results for variant ``keep``."""
    rows, cons, spectra, keepd = [], [], {}, {}
    for stack, kind, layer in modules(cm):
        tag = kind_tag(stack, kind)
        for variant in variants:
            Wq, Wk = head_weights(cm, stack, kind, layer, variant, zero_cols)
            res = [darboux_pairs(Wq[h], Wk[h]) for h in range(Wq.shape[0])]
            for h, r in enumerate(res):
                rows.append({"model": label, "type": tag, "layer": layer, "head": h, "variant": variant,
                             **omega_stats(r.omega, ms)})
            spectra[f"{label}/{variant}/{tag}/{layer}"] = np.stack([r.omega for r in res])
            for m, v in layer_consistency(res, ms).items():
                cons.append({"model": label, "type": tag, "layer": layer, "variant": variant, "m": m, **v})
            if variant == keep:
                for r, wq, wk in zip(res, Wq, Wk):
                    r.Wq, r.Wk = wq, wk          # keep the (folded) weights for Part 3
                keepd[(tag, layer)] = res
    return rows, cons, spectra, keepd


# ============================================================================================
# outlier coordinates


def _robust_z(x):
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return (x - med) / mad


def outlier_coords(cm, sentences, prompt_fn, share: float = 0.02) -> dict:
    """Massive-activation coordinates of the encoder residual stream.

    For each encoder state x (input of every block and the last block's output, i.e. ``layer``
    1..n; layer 0 = embeddings excluded) the per-coordinate share x_i^2 / ||x||^2 is averaged over
    positions and ``sentences`` (prompted with ``prompt_fn``); a coordinate is an outlier if its
    share averaged over layers exceeds ``share`` (uniform would be 1/d). Also returns weight-based
    diagnostics: robust z of log per-coordinate energy of the folded W_Q, W_K (summed over heads
    and layers, per attention type) and of the mean |gain| over all T5LayerNorms."""
    d = cm.d
    acc = None
    n = 0
    for s in sentences:
        tok = cm.tokenize(prompt_fn(s))
        with torch.no_grad():
            st = cm.encoder_states(tok["input_ids"], tok["attention_mask"])
        x = torch.stack([h[0] for h in st[1:]]).double().cpu()            # (n_layers, L, d)
        sh = (x ** 2 / (x ** 2).sum(-1, keepdim=True)).mean(1)             # (n_layers, d)
        acc = sh if acc is None else acc + sh
        n += 1
    sh = (acc / n).numpy()
    mean_share = sh.mean(0)
    coords = np.flatnonzero(mean_share > share)
    coords = coords[np.argsort(-mean_share[coords])]
    diag = {}
    for t in ("enc_self", "dec_self", "cross"):
        e = np.zeros(d)
        for st_, k, l in modules(cm):
            if kind_tag(st_, k) == t:
                Wq, Wk = head_weights(cm, st_, k, l, "folded")
                e += (Wq ** 2).sum((0, 1)) + (Wk ** 2).sum((0, 1))
        z = _robust_z(np.log(e))
        diag[f"weight_energy_{t}_z_gt6"] = np.flatnonzero(z > 6).tolist()
        diag[f"weight_energy_{t}_at_outliers_rel_median"] = (e[coords] / np.median(e)).round(3).tolist()
    gains = []
    for stack in ("encoder", "decoder"):
        for blk in getattr(cm.model, stack).block:
            for lay in blk.layer:
                if hasattr(lay, "layer_norm"):
                    gains.append(as_np64(lay.layer_norm.weight))
    g = np.abs(np.stack(gains)).mean(0)
    diag["gain_z_gt6"] = np.flatnonzero(np.abs(_robust_z(np.log(g))) > 6).tolist()
    diag["gain_at_outliers_rel_median"] = (g[coords] / np.median(g)).round(3).tolist()
    return {"coords": coords.tolist(), "share_threshold": share, "n_sentences": n,
            "mean_share": mean_share[coords].round(4).tolist(),
            "total_share": float(mean_share[coords].sum()),
            "share_by_layer": sh[:, coords].round(4).tolist(), "diagnostics": diag}


# ============================================================================================
# Part 3: inputs and Fisher cache


def position_types(tokenizer, prompt: str, sentence: str, input_ids) -> np.ndarray:
    """Per source token: 0 = sentence token, 1 = instruction prefix, 2 = special (EOS).
    Uses the fast tokenizer's character offsets; a token is a sentence token if its span overlaps
    the sentence's character span in the prompt."""
    enc = tokenizer(prompt, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"])
    if not np.array_equal(ids, np.asarray(input_ids).ravel()):
        raise ValueError("offset tokenization does not match the model input")
    start = prompt.rfind(sentence)
    if start < 0:
        raise ValueError("sentence not found in prompt")
    end = start + len(sentence)
    out = np.empty(len(ids), dtype=np.int8)
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        out[i] = 2 if b <= a else (0 if (b > start and a < end) else 1)
    return out


def get_sentences(n: int, seed: int = 0, task: str = "paraphrase"):
    """(sentences, format_prompt, lexical_overlap, source) with a local fallback for tasks.py."""
    try:
        from ..tasks import format_prompt, lexical_overlap, load_sentences
        return load_sentences(n, seed), (lambda s: format_prompt(task, s)), lexical_overlap, "tasks"
    except ImportError:
        from readout_geometry.data import english_sentences

        rng = np.random.default_rng(seed)
        pool = english_sentences(50_000, seed=0)
        sents = [pool[i] for i in rng.permutation(len(pool))[:n]]

        def overlap(src, out):
            a, b = src.lower().split(), out.lower().split()
            inter = len(set(a) & set(b))
            return {"out_in_src": inter / max(len(set(b)), 1), "exact": float(a == b)}

        return sents, (lambda s: f"Paraphrase the following sentence: {s}"), overlap, "fallback"


def _is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return "out of memory" in s or "mps backend out of memory" in s or "failed to allocate" in s


def fisher_visible(cm, input_ids, attention_mask, decoder_input_ids, layer, K: int = 128,
                   threshold: float = 0.95, head_rank_tol=None, strategy: str = "auto") -> dict:
    """Accumulated teacher-forced Fisher about encoder states at ``layer`` (None = H); per position
    the top eigenvectors carrying the largest of ``THRESHOLDS`` (and ``threshold``) of the trace.
    Returns numpy arrays: ``lam`` (L, R) eigenvalues, ``rank`` (L,) stored rank (largest
    threshold), ``rank_<pct>`` (L,) rank at each threshold (a prefix of the stored vectors),
    ``vecs`` (sum rank, d) float16, ``offsets`` (L+1,),
    ``trace`` (L,), ``dropped`` (T,), ``entropy`` (T,)."""
    from ..fisher import leaf_states, step_fisher

    leaf = leaf_states(cm, input_ids, attention_mask, layer)
    sf = step_fisher(cm, leaf, decoder_input_ids, attention_mask, K=K, layer=layer, strategy=strategy,
                     head_rank_tol=head_rank_tol)
    dropped, entropy = sf.dropped.detach().cpu().double().numpy(), sf.entropy.detach().cpu().double().numpy()
    acc = sf.accumulate()
    del sf
    F = acc.dense()                                            # (L, d, d) float64 CPU
    del acc
    F = 0.5 * (F + F.transpose(1, 2))
    ev, Q = torch.linalg.eigh(F)
    del F
    ev, Q = ev.flip(-1).clamp_min(0).numpy(), Q.flip(-1).numpy()
    L = ev.shape[0]
    ths = sorted(set(THRESHOLDS) | {threshold})
    rk = {t: np.array([rank_at_threshold(ev[j], t) for j in range(L)]) for t in ths}
    ranks = rk[max(ths)]
    vecs = np.concatenate([Q[j, :, : ranks[j]].T for j in range(L)], 0).astype(np.float16)
    offsets = np.concatenate([[0], np.cumsum(ranks)])
    out = {"lam": ev.astype(np.float32), "rank": ranks, "vecs": vecs, "offsets": offsets,
           "trace": ev.sum(1), "dropped": dropped, "entropy": entropy, "thresholds": np.array(ths)}
    out.update({f"rank_{int(round(t * 100))}": r for t, r in rk.items()})
    return out


def layer_tag(layer) -> str:
    return "H" if layer is None else f"L{layer:02d}"


def decode_item(cm, item: dict, cache: Path, max_new_tokens: int) -> dict:
    """Greedy paraphrase (cached): adds ``decoder_input_ids``, ``targets``, ``output``."""
    path = cache / "decode" / f"s{item['idx']:04d}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["prompt"]) == item["prompt"]:
            item.update(decoder_input_ids=torch.as_tensor(z["dec"]), targets=torch.as_tensor(z["tgt"]),
                        output=str(z["output"]))
            return item
    ids = torch.as_tensor(item["input_ids"])[None]
    out = cm.greedy(ids, None, max_new_tokens=max_new_tokens)
    dec, tgt = cm.teacher_forcing(out)
    dec, tgt = dec.cpu(), tgt.cpu()
    text = cm.tokenizer.decode(tgt[0], skip_special_tokens=True) if cm.tokenizer is not None else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, prompt=item["prompt"], dec=dec.numpy(), tgt=tgt.numpy(), output=text)
    item.update(decoder_input_ids=dec, targets=tgt, output=text)
    return item


def fisher_item(cm, item: dict, layer, cache: Path, K: int, threshold: float, head_rank_tol=None) -> dict:
    """Cached :func:`fisher_visible` for one sentence and layer; falls back to CPU on MPS OOM."""
    path = cache / layer_tag(layer) / f"s{item['idx']:04d}.npz"
    if path.exists():
        z = dict(np.load(path, allow_pickle=False))
        if str(z["prompt"]) == item["prompt"]:
            return z
    ids = torch.as_tensor(item["input_ids"])[None]
    t0 = time.time()
    try:
        fv = fisher_visible(cm, ids, None, item["decoder_input_ids"], layer, K, threshold, head_rank_tol)
    except RuntimeError as e:
        if not (_is_oom(e) and cm.device.type == "mps"):
            raise
        print(f"  MPS OOM ({e.__class__.__name__}); moving model to CPU", flush=True)
        torch.mps.empty_cache()
        cm.to("cpu")
        fv = fisher_visible(cm, ids, None, item["decoder_input_ids"], layer, K, threshold, head_rank_tol)
    fv.update(prompt=item["prompt"], seconds=time.time() - t0, device=str(cm.device),
              threshold=threshold, K=K)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **fv)
    if cm.device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    return dict(np.load(path, allow_pickle=False))


# ============================================================================================
# Part 3: straddle statistics


def _haar_frames(n: int, k: int, c: int, rng) -> np.ndarray:
    """n independent Haar c-frames in R^k: (n, c, k) orthonormal rows (batched QR)."""
    G = rng.standard_normal((n, k, c))
    Q, R = np.linalg.qr(G)
    Q = Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
    return np.swapaxes(Q, 1, 2)


def _summ(sc: dict, w: np.ndarray, m: int) -> np.ndarray:
    """Per-group summary (n_groups, 2 weightings, len(STATS)) of straddle_scores over groups of m pairs."""
    vals = np.stack([sc[k].astype(np.float64).reshape(-1, m) for k in STATS], -1)     # (g, m, S)
    w = w.reshape(-1, m)
    uw = vals.mean(1)
    ww = (vals * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    return np.stack([uw, ww], 1)


def null_scores(vis: np.ndarray, n: int, m: int, rng, ambient=None, hi: float = 0.5, lo: float = 0.5) -> dict:
    """:func:`straddle_scores` of n groups of m mutually orthonormal Haar pairs (in R^d or in
    span(ambient)) against ``vis``."""
    d = vis.shape[1]
    if ambient is None:
        F = _haar_frames(n, d, 2 * m, rng)
    else:
        F = _haar_frames(n, ambient.shape[0], 2 * m, rng) @ ambient
    return straddle_scores(F[:, :m].reshape(-1, d), F[:, m:].reshape(-1, d), vis, hi, lo)


def shuffled_pairing_null(U, V, w, H: int, m: int, vis, nd: int, rng, hi: float = 0.5, lo: float = 0.5):
    """Pairing null: per head, the 2m vectors of the top-m Darboux planes (all mutually
    orthonormal) are re-paired by a uniformly random perfect matching, so every direction keeps
    its own visible energy and only the pairing is random. Each new pair gets weight
    (omega_i + omega_j) / 2 (each vector inherits its plane's omega). Returns (H, 2, len(STATS))
    averaged over ``nd`` matchings. Tests whether the *learned pairing* joins visible and
    invisible directions more than pairing the same directions at random would."""
    Wv = np.concatenate([U.reshape(H, m, -1), V.reshape(H, m, -1)], 1)          # (H, 2m, d)
    om = np.concatenate([w.reshape(H, m), w.reshape(H, m)], 1)                  # (H, 2m)
    P = Wv @ vis.T                                                              # (H, 2m, r)
    G = P @ np.swapaxes(P, 1, 2)                                                # (H, 2m, 2m)
    acc = np.zeros((H, 2, len(STATS)))
    for _ in range(nd):
        perm = np.stack([rng.permutation(2 * m) for _ in range(H)])             # (H, 2m)
        i, j = perm[:, 0::2], perm[:, 1::2]                                     # (H, m)
        hh = np.arange(H)[:, None]
        a, b, c = G[hh, i, i], G[hh, j, j], G[hh, i, j]
        half = np.sqrt(((a - b) / 2) ** 2 + c ** 2)
        lam1, lam2 = (a + b) / 2 + half, np.clip((a + b) / 2 - half, 0.0, None)
        sc = {"score": 2 * half, "straddle": (lam1 > hi) & (lam2 < lo), "raw_score": np.abs(a - b),
              "raw_straddle": (np.maximum(a, b) > hi) & (np.minimum(a, b) < lo), "lam1": lam1, "lam2": lam2}
        ww = (om[hh, i] + om[hh, j]) / 2
        acc += _summ({k: v.reshape(-1) for k, v in sc.items()}, ww.reshape(-1), m)
    return acc / nd


def straddle_module(res: list[DarbouxResult], vis: np.ndarray, m: int, nd: int, rng,
                    hi: float = 0.5, lo: float = 0.5, ambient: np.ndarray | None = None,
                    nall_sc: dict | None = None) -> np.ndarray:
    """Straddle statistics of the top-m pairs of every head against one visible subspace ``vis``
    (r, d). Returns (n_heads, len(COLS)) float64: for each source (observed, null in R^d, null
    within the head's span) and weighting (unweighted, omega-weighted) the means over the m pairs
    of ``STATS`` (nulls additionally averaged over ``nd`` draws), then kvis, qvis
    (visible fraction of ||W_K||_F^2 / ||W_Q||_F^2, if the weights are attached), r, r/d.

    The nulls are the per-draw quantities of :func:`codebook_geometry.pairing.straddle_baseline`
    (m mutually orthonormal Haar pairs, in R^d or inside ``res[h].basis``, summarised with the same
    omega weights), drawn in one batch. ``ambient`` (k, d) orthonormal rows: draw the unrestricted
    null inside span(ambient) instead of R^d (used when outlier coordinates are projected out), and
    report r / k instead of r / d. ``nall_sc``: precomputed :func:`straddle_scores` of nd * H * m
    unrestricted null pairs against ``vis`` (from :func:`null_scores`); the unrestricted null does
    not depend on the head, so one set of draws can be shared by all modules at a position."""
    H, d = len(res), vis.shape[1]
    U = np.concatenate([r.U[:m] for r in res])                 # (H m, d)
    V = np.concatenate([r.V[:m] for r in res])
    w = np.concatenate([r.omega[:m] for r in res])            # (H m,)
    out = np.empty((H, len(COLS)))
    obs = _summ(straddle_scores(U, V, vis, hi, lo), w, m)       # (H, 2, S)
    # null in R^d
    sc = nall_sc if nall_sc is not None else null_scores(vis, nd * H, m, rng, ambient, hi, lo)
    nall = _summ(sc, np.tile(w.reshape(H, m), (nd, 1)), m).reshape(nd, H, 2, -1).mean(0)
    # null inside each head's own span
    k = {r.basis.shape[0] for r in res}
    if len(k) == 1:
        B = np.stack([r.basis for r in res])                   # (H, k, d)
        Fk = _haar_frames(nd * H, B.shape[1], 2 * m, rng).reshape(nd, H, 2 * m, -1)
        Fw = np.matmul(Fk, B[None]).reshape(nd * H, 2 * m, d)       # BLAS (einsum here is unoptimised)
    else:
        Fw = np.stack([_haar_frames(1, r.basis.shape[0], 2 * m, rng)[0] @ r.basis
                       for _ in range(nd) for r in res])
    sc = straddle_scores(Fw[:, :m].reshape(-1, d), Fw[:, m:].reshape(-1, d), vis, hi, lo)
    nwin = _summ(sc, np.tile(w.reshape(H, m), (nd, 1)), m).reshape(nd, H, 2, -1).mean(0)
    nshuf = shuffled_pairing_null(U, V, w, H, m, vis, nd, rng, hi, lo)
    out[:, : len(SOURCES) * 2 * len(STATS)] = np.stack([obs, nall, nwin, nshuf], 1).reshape(H, -1)
    kv, qv = [], []
    for r in res:
        Wk, Wq = getattr(r, "Wk", None), getattr(r, "Wq", None)
        kv.append(np.sum((Wk @ vis.T) ** 2) / np.sum(Wk ** 2) if Wk is not None else np.nan)
        qv.append(np.sum((Wq @ vis.T) ** 2) / np.sum(Wq ** 2) if Wq is not None else np.nan)
    out[:, -4] = kv
    out[:, -3] = qv
    out[:, -2] = vis.shape[0]
    out[:, -1] = vis.shape[0] / (d if ambient is None else ambient.shape[0])
    return out


def visible_ranks(fv: dict, threshold: float):
    """Per-position rank at ``threshold`` from a cached Fisher (None if the cache did not store
    enough eigenvectors for it; old caches stored 95% only)."""
    key = f"rank_{int(round(threshold * 100))}"
    if key in fv:
        return np.asarray(fv[key])
    lam = np.asarray(fv["lam"], dtype=np.float64)
    r = np.array([rank_at_threshold(lam[j], threshold) for j in range(len(lam))])
    return r if np.all(r <= np.asarray(fv["rank"])) else None


def straddle_sentence(fv: dict, pos_type: np.ndarray, mods: dict, m: int, nd: int, rng,
                      positions: str = "all", threshold: float = 0.95,
                      outliers=None) -> tuple[np.ndarray, np.ndarray]:
    """All (position, module, head) records of one sentence for one Fisher space.
    ``mods``: {(type, layer): [DarbouxResult per head]}; ``threshold`` selects the visible rank
    (prefix of the stored eigenvectors). ``outliers`` (index array): project those coordinates
    out of the visible subspace (re-orthonormalised) and draw the unrestricted null in their
    complement; ``mods`` should then come from weights with those columns zeroed.
    Returns (meta (N, 4) int: position, pos_type, layer, head; vals (N, len(COLS)))."""
    metas, vals = [], []
    off = fv["offsets"]
    ranks = visible_ranks(fv, threshold)
    if ranks is None:
        return np.zeros((0, 4), int), np.zeros((0, len(COLS)))
    d = fv["vecs"].shape[1]
    amb = None
    if outliers is not None and len(outliers):
        keep = np.setdiff1d(np.arange(d), outliers)
        amb = np.eye(d)[keep]
    for j in range(len(ranks)):
        if ranks[j] == 0 or (positions == "source" and pos_type[j] != 0):
            continue
        vis = as_np64(fv["vecs"][off[j]: off[j] + ranks[j]])
        if amb is not None:
            vis = vis.copy()
            vis[:, outliers] = 0.0
            vis = orthonormal_rows(vis, tol=1e-6)
            if len(vis) == 0:
                continue
        H = {len(r) for r in mods.values()}
        shared = null_scores(vis, nd * H.pop(), m, rng, amb) if len(H) == 1 else None
        for (tag, layer), res in mods.items():
            v = straddle_module(res, vis, m, nd, rng, ambient=amb, nall_sc=shared)
            vals.append(v)
            metas.append(np.array([[j, pos_type[j], layer, h] for h in range(len(res))]))
    if not vals:
        return np.zeros((0, 4), int), np.zeros((0, len(COLS)))
    return np.concatenate(metas), np.concatenate(vals)


# ============================================================================================
# Part 3: aggregation


def aggregate(records: dict, n_boot: int = 2000, seed: int = 0, strata=None) -> list[dict]:
    """Per (space, layer or 'all', pos_type) summaries with bootstrap 95% CIs over sentences.

    ``records[space]`` = (sent (N,), meta (N, 4), vals (N, C)). Within a sentence, records are
    averaged over positions, heads and pairs (equal weight per record); the sentence means are
    the bootstrap units (equivalent to a cluster bootstrap over sentences with equal sentence
    weights). ``strata``: optional {name: set of sentence ids} restricting the sentences."""
    ci = COLS.index
    out = []
    strata = strata or {"all": None}
    for space, (sent, meta, vals) in records.items():
        layers = sorted(set(meta[:, 2].tolist()))
        for sname, sset in strata.items():
            for pt in (0, 1):
                for lay in ["all"] + layers:
                    sel = meta[:, 1] == pt
                    if lay != "all":
                        sel &= meta[:, 2] == lay
                    if sset is not None:
                        sel &= np.isin(sent, list(sset))
                    if not sel.any():
                        continue
                    s_ids = np.unique(sent[sel])
                    per = np.stack([vals[sel & (sent == s)].mean(0) for s in s_ids])     # (n_s, C)
                    row = {"space": space, "layer": lay, "pos_type": POS_TYPES[pt], "stratum": sname,
                           "n_sentences": int(len(s_ids)), "n_records": int(sel.sum()),
                           "median_r": float(np.median(vals[sel, ci("r")]))}
                    for w in WEIGHTINGS:
                        for k in ("score", "straddle", "raw_score", "raw_straddle"):
                            o = per[:, ci(f"obs_{w}_{k}")]
                            c = bootstrap_ci(o, np.mean, n_boot, seed=seed) if len(o) > 1 else (o.mean(),) * 3
                            row[f"obs_{w}_{k}"] = list(map(float, c))
                            for nl in ("nall", "nwin", "nshuf"):
                                nv = per[:, ci(f"{nl}_{w}_{k}")]
                                diff = o - nv
                                cd = bootstrap_ci(diff, np.mean, n_boot, seed=seed) if len(o) > 1 else (diff.mean(),) * 3
                                row[f"{nl}_{w}_{k}"] = float(nv.mean())
                                row[f"diff_{nl}_{w}_{k}"] = list(map(float, cd))
                    for k in ("kvis", "qvis", "rd"):
                        x = per[:, ci(k)]
                        if np.all(np.isfinite(x)):
                            c = bootstrap_ci(x, np.mean, n_boot, seed=seed) if len(x) > 1 else (x.mean(),) * 3
                            row[k] = list(map(float, c))
                    out.append(row)
    return out


# ============================================================================================
# driver


def _json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=1, default=default))


def run_weights(cm, label: str, out: Path, ms=MS, outliers=None) -> tuple[dict, dict]:
    """Parts 1-2 for one model; writes ``part1_<label>.json``, ``part2_<label>.json``,
    ``spectra_<label>.npz``. With ``outliers`` (coordinate indices) also the head consistency
    with those columns zeroed (``consistency_noout``). Returns (summary, darboux of the folded
    variant)."""
    t0 = time.time()
    p1 = part1(cm, label)
    rows, cons, spectra, keepd = part2(cm, label, ms=ms)
    cons_no = part2(cm, label, ms=ms, zero_cols=outliers)[1] if outliers is not None and len(outliers) else []
    _json({"part1": p1}, out / f"part1_{label}.json")
    _json({"spectra_stats": rows, "consistency": cons, "consistency_noout": cons_no,
           "outlier_coords": None if outliers is None else list(map(int, outliers))},
          out / f"part2_{label}.json")
    np.savez_compressed(out / f"spectra_{label}.npz", **{k.replace("/", "__"): v for k, v in spectra.items()})
    print(f"[{label}] parts 1-2: {time.time() - t0:.1f}s", flush=True)
    return {"part1": p1, "spectra_stats": rows, "consistency": cons}, keepd


def get_outliers(cm, a, out: Path) -> dict:
    """Outlier coordinates (cached in ``outliers.json``), from sentences disjoint in seed from the
    Part 3 sample (seed + 1) under the paraphrase_reword-or-given task prompt."""
    path = out / "outliers.json"
    if path.exists():
        return json.loads(path.read_text())
    sents, prompt_fn, _, _ = get_sentences(a.n_outlier_sentences, a.seed + 1, a.task)
    oc = outlier_coords(cm, sents, prompt_fn, a.outlier_share)
    oc["task"] = a.task
    _json(oc, path)
    print(f"outlier coords {oc['coords']} (share {oc['total_share']:.3f})", flush=True)
    return oc


def build_items(cm, sentences, prompt_fn) -> list[dict]:
    items = []
    for i, s in enumerate(sentences):
        p = prompt_fn(s)
        ids = cm.tokenizer(p, return_tensors="np")["input_ids"][0]
        items.append({"idx": i, "sentence": s, "prompt": p, "input_ids": ids,
                      "pos_type": position_types(cm.tokenizer, p, s, ids)})
    return items


def space_name(base: str, threshold: float, noout: bool = False) -> str:
    """Record key, e.g. ``cross@95`` or ``enc_matched@95/noout``."""
    return f"{base}@{int(round(threshold * 100))}" + ("/noout" if noout else "")


def run_straddle(cm, items: list[dict], darb: dict, cache: Path, matched_layers, n_matched: int,
                 m: int = 4, nd: int = 8, K: int = 128, threshold: float = 0.95, max_new_tokens: int = 64,
                 head_rank_tol=None, seed: int = 0, overlap_fn=None, mismatched: bool = True,
                 time_budget: float | None = None, thresholds=THRESHOLDS, darb_noout: dict | None = None,
                 outliers=None, cached_only: bool = False) -> tuple[dict, list[dict]]:
    """Part 3 over ``items``. Returns (records {space: (sent, meta, vals)}, per-sentence info).

    Spaces: ``cross@t``, ``enc_mismatched@t`` (every sentence) and ``enc_matched@t`` (first
    ``n_matched`` processed sentences) for every t in ``thresholds``; with ``darb_noout`` /
    ``outliers`` also the same at ``threshold`` with the outlier coordinates projected out
    (suffix ``/noout``; mismatched space skipped). ``cached_only``: skip sentences whose H Fisher
    is not cached (re-analysis of an earlier run without new Fisher computations)."""
    rng = np.random.default_rng(seed)
    sel = lambda dd, t: {k: v for k, v in dd.items() if k[0] == t}
    cross, enc = sel(darb, "cross"), sel(darb, "enc_self")
    recs: dict[str, list] = {}
    info = []
    t_start = time.time()
    for pos, it in enumerate(items):
        if time_budget is not None and time.time() - t_start > time_budget and info:
            print(f"  time budget reached after {len(info)} sentences", flush=True)
            break
        if cached_only and not (cache / layer_tag(None) / f"s{it['idx']:04d}.npz").exists():
            continue
        t0 = time.time()
        decode_item(cm, it, cache, max_new_tokens)
        fvH = fisher_item(cm, it, None, cache, K, threshold, head_rank_tol)
        r95 = visible_ranks(fvH, 0.95)
        inf = {"idx": it["idx"], "sentence": it["sentence"], "output": it["output"],
               "L": int(len(it["input_ids"])), "T": int(it["decoder_input_ids"].shape[1]),
               "n_source": int((it["pos_type"] == 0).sum()), "n_prefix": int((it["pos_type"] == 1).sum()),
               "fisher_seconds_H": float(fvH["seconds"]), "fisher_device_H": str(fvH["device"]),
               "dropped_mean": float(np.mean(fvH["dropped"])),
               "rank95_median_source": float(np.median(r95[it["pos_type"] == 0])),
               "rank95_median_prefix": float(np.median(r95[it["pos_type"] == 1]))
               if (it["pos_type"] == 1).any() else float("nan")}
        for t in thresholds:
            r = visible_ranks(fvH, t)
            inf[f"rank{int(round(t * 100))}_median_source"] = (float(np.median(r[it["pos_type"] == 0]))
                                                              if r is not None else float("nan"))
        if overlap_fn is not None:
            inf.update({f"overlap_{k}": float(v) for k, v in overlap_fn(it["sentence"], it["output"]).items()})
        fvs = [("cross", fvH, cross, sel(darb_noout or {}, "cross"))]
        if mismatched:
            fvs.append(("enc_mismatched", fvH, enc, None))
        if pos < n_matched and not (cached_only and not all(
                (cache / layer_tag(l) / f"s{it['idx']:04d}.npz").exists() for l in matched_layers)):
            for lay in matched_layers:
                fv = fisher_item(cm, it, lay, cache, K, threshold, head_rank_tol)
                inf[f"fisher_seconds_L{lay}"] = float(fv["seconds"])
                key = ("enc_self", lay)
                fvs.append(("enc_matched", fv, {key: enc[key]},
                            {key: darb_noout[key]} if darb_noout else None))
        for base, fv, mods, mods_no in fvs:
            for t in (thresholds if base != "enc_mismatched" else (threshold,)):
                meta, vals = straddle_sentence(fv, it["pos_type"], mods, m, nd, rng, threshold=t)
                if len(meta):
                    recs.setdefault(space_name(base, t), []).append((np.full(len(meta), it["idx"]), meta, vals))
            if mods_no and outliers is not None:
                meta, vals = straddle_sentence(fv, it["pos_type"], mods_no, m, nd, rng, threshold=threshold,
                                               outliers=outliers)
                if len(meta):
                    recs.setdefault(space_name(base, threshold, True), []).append(
                        (np.full(len(meta), it["idx"]), meta, vals))
        inf["seconds_total"] = time.time() - t0
        info.append(inf)
        print(f"  s{it['idx']:04d} L={inf['L']} T={inf['T']} {inf['seconds_total']:.1f}s "
              f"(H Fisher {inf['fisher_seconds_H']:.1f}s) overlap={inf.get('overlap_out_in_src', float('nan')):.2f}",
              flush=True)
    records = {space: tuple(np.concatenate(x) for x in zip(*lst)) for space, lst in recs.items() if lst}
    return records, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--out", default="runs/cg/s5")
    ap.add_argument("--report", default="report/cg/S5-results.md")
    ap.add_argument("--parts", default="1,2,3")
    ap.add_argument("--n-sentences", type=int, default=32)
    ap.add_argument("--n-sentences-matched", type=int, default=12,
                    help="sentences (first n processed) that also get layer-l Fisher for --matched-layers")
    ap.add_argument("--matched-layers", default="0,6,11")
    ap.add_argument("--m", type=int, default=4, help="top-m Darboux pairs per head in Part 3")
    ap.add_argument("--n-draws", type=int, default=8, help="null draws per (position, module, head)")
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--head-rank-tol", type=float, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--time-budget", type=float, default=None, help="seconds for Part 3 sentences")
    ap.add_argument("--max-src-tokens", type=int, default=None,
                    help="skip prompts longer than this many tokens (cost control; reported)")
    ap.add_argument("--task", default="paraphrase", help="template key of codebook_geometry.tasks.TEMPLATES")
    ap.add_argument("--cached-only", action="store_true",
                    help="Part 3 only on sentences whose Fisher is already cached for --task")
    ap.add_argument("--outlier-share", type=float, default=0.02)
    ap.add_argument("--n-outlier-sentences", type=int, default=64)
    ap.add_argument("--no-mismatched", action="store_true")
    ap.add_argument("--no-random-init", action="store_true")
    a = ap.parse_args(argv)

    from ..models import load_t5

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = {int(x) for x in a.parts.split(",")}
    tag = a.model.replace("/", "__")
    config = {k: v for k, v in vars(a).items()}
    summary = {"config": config}

    if parts & {1, 2}:
        d_info = {}
        if not a.no_random_init:
            cmr = load_t5(a.model, random_init=True, seed=a.seed, device="cpu", local_files_only=True,
                          load_tokenizer=False)
            run_weights(cmr, "random_init", out)
            d_info = {"d": cmr.d, "d_kv": cmr.d_kv}
            del cmr
            gc.collect()
        cm = load_t5(a.model, device="cpu", local_files_only=True)
        oc = get_outliers(cm, a, out)
        run_weights(cm, "trained", out, outliers=oc["coords"])
        d, dkv = cm.d, cm.d_kv
        del cm
        gc.collect()
        g = {"ratio": gaussian_ratio(dkv, d, seed=a.seed), "darboux": gaussian_darboux(dkv, d, seed=a.seed + 1)}
        _json(g, out / "gaussian.json")
        print(f"gaussian: {g['ratio']}", flush=True)

    if 3 in parts:
        cm = load_t5(a.model, device=a.device, local_files_only=True)
        oc = get_outliers(cm, a, out)
        darb = part2(cm, "trained", variants=("folded",), ms=(a.m,))[3]
        darb_no = part2(cm, "trained", variants=("folded",), ms=(a.m,), zero_cols=oc["coords"])[3]
        sentences, prompt_fn, overlap_fn, src = get_sentences(a.n_sentences, a.seed, a.task)
        print(f"sentences from {src}; device {cm.device}", flush=True)
        items = build_items(cm, sentences, prompt_fn)
        n_all = len(items)
        if a.max_src_tokens is not None:
            items = [it for it in items if len(it["input_ids"]) <= a.max_src_tokens]
        print(f"{len(items)} of {n_all} prompts within --max-src-tokens", flush=True)
        matched = [int(x) for x in a.matched_layers.split(",") if x.strip()]
        records, info = run_straddle(cm, items, darb, out / "fisher" / tag / a.task, matched, a.n_sentences_matched,
                                     m=a.m, nd=a.n_draws, K=a.K, threshold=a.threshold,
                                     max_new_tokens=a.max_new_tokens, head_rank_tol=a.head_rank_tol,
                                     seed=a.seed, overlap_fn=overlap_fn, mismatched=not a.no_mismatched,
                                     time_budget=a.time_budget, darb_noout=darb_no,
                                     outliers=np.asarray(oc["coords"]), cached_only=a.cached_only)
        np.savez_compressed(out / f"part3_records_{a.task}.npz", cols=np.array(COLS),
                            **{f"{s}__{n}": x for s, v in records.items() for n, x in zip(("sent", "meta", "vals"), v)})
        copy = {i["idx"] for i in info if i.get("overlap_exact", 0) == 1.0}
        strata = {"all": None}
        if 3 <= len(copy) <= len(info) - 3:
            strata.update(exact_copy=copy, not_copy={i["idx"] for i in info} - copy)
        agg = aggregate(records, n_boot=a.n_boot, seed=a.seed, strata=strata)
        _json({"config": config, "task": a.task, "prompt_template": prompt_fn("{s}"), "sentence_source": src,
               "n_candidates": n_all, "n_within_length": len(items), "device": str(cm.device),
               "outlier_coords": oc["coords"], "n_exact_copy": len(copy), "sentences": info,
               "summary": agg, "cols": COLS}, out / f"part3_{a.task}.json")
        print(f"part 3: {len(info)} sentences", flush=True)
    write_report(out, Path(a.report), a)


# ============================================================================================
# report


def _f(x, nd=3):
    if isinstance(x, (list, tuple)):
        return f"{x[0]:.{nd}f} [{x[1]:.{nd}f}, {x[2]:.{nd}f}]"
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def write_report(out: Path, report: Path, a) -> None:
    """Tables of all parts (generated). Interpretation is written by hand below the tables."""
    L = [f"# S5 learned pairings in attention: generated tables ({a.model})", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `codebook_geometry/experiments/s5_pairings.py` "
         f"from `{_show_path(out)}`.", ""]
    g = _load(out / "gaussian.json")
    p1 = {lab: _load(out / f"part1_{lab}.json") for lab in ("trained", "random_init")}
    if p1["trained"]:
        L += ["## Part 1: ||Omega||_F / ||S||_F per head", ""]
        if g:
            r = g["ratio"]
            L += [f"Gaussian i.i.d. W_Q, W_K ({r['d_kv']} x {r['d']}): analytic sqrt((d-1)/(d+1)) = "
                  f"{r['analytic']:.4f}; MC mean {r['mc_mean']:.4f} (sd {r['mc_sd']:.4f}, range "
                  f"{r['mc_min']:.4f}-{r['mc_max']:.4f}, n = {r['n_mc']}).", ""]
        L += ["| model | type | variant | median | q10 | q90 | min | max | median / Gaussian |",
              "|---|---|---|---|---|---|---|---|---|"]
        for lab, p in p1.items():
            if not p:
                continue
            rows = p["part1"]
            for t in ("enc_self", "dec_self", "cross"):
                for v in VARIANTS:
                    x = np.array([r["ratio"] for r in rows if r["type"] == t and r["variant"] == v])
                    ref = g["ratio"]["mc_mean"] if g else np.nan
                    L.append(f"| {lab} | {t} | {v} | {np.median(x):.3f} | {np.quantile(x, .1):.3f} | "
                             f"{np.quantile(x, .9):.3f} | {x.min():.3f} | {x.max():.3f} | {np.median(x) / ref:.3f} |")
        L += ["", "Per layer (trained, median over 12 heads; raw / folded):", "",
              "| layer | enc_self | dec_self | cross |", "|---|---|---|---|"]
        rows = p1["trained"]["part1"]
        nl = max(r["layer"] for r in rows) + 1
        for lay in range(nl):
            cells = []
            for t in ("enc_self", "dec_self", "cross"):
                v = [np.median([r["ratio"] for r in rows if r["type"] == t and r["layer"] == lay and r["variant"] == vv])
                     for vv in VARIANTS]
                cells.append(f"{v[0]:.3f} / {v[1]:.3f}")
            L.append(f"| {lay} | " + " | ".join(cells) + " |")
        L.append("")
    p2 = {lab: _load(out / f"part2_{lab}.json") for lab in ("trained", "random_init")}
    if p2["trained"]:
        L += ["## Part 2: Darboux spectra and head consistency", "",
              "Spectrum concentration per head (median over heads; folded variant unless noted). "
              "PR = (sum w^2)^2 / sum w^4 of omega (max = number of pairs, 64); share_m = top-m share "
              "of sum omega^2; gap_m = omega_m / omega_{m+1}.", "",
              "| model | type | variant | PR | share_1 | share_4 | share_8 | gap_1 | gap_2 | gap_4 | gap_8 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, p in p2.items():
            if not p:
                continue
            for t in ("enc_self", "dec_self", "cross"):
                for v in VARIANTS:
                    rs = [r for r in p["spectra_stats"] if r["type"] == t and r["variant"] == v]
                    med = lambda k: float(np.nanmedian([r[k] for r in rs]))
                    L.append(f"| {lab} | {t} | {v} | {med('pr'):.1f} | {med('share_1'):.3f} | {med('share_4'):.3f} | "
                             f"{med('share_8'):.3f} | {med('gap_1'):.2f} | {med('gap_2'):.2f} | {med('gap_4'):.2f} | {med('gap_8'):.2f} |")
        if g:
            gd = g["darboux"]
            L.append(f"| Gaussian | - | - | {gd['pr']:.1f} | {gd['share_1']:.3f} | {gd['share_4']:.3f} | "
                     f"{gd['share_8']:.3f} | {gd['gap_1']:.2f} | {gd['gap_2']:.2f} | {gd['gap_4']:.2f} | {gd['gap_8']:.2f} |")
        L += ["", "Consistency of top-m pair subspaces across the 12 heads of a layer: mean over the 66 head "
              "pairs of mean cos^2 of principal angles (`obs`), Haar baseline 2m/d (`rand`), own-span baseline "
              "(`span`); median and min gap omega_m/omega_{m+1} over heads. Averaged over layers (median) here; "
              "per-layer values in `part2_*.json`.", "",
              "| model | type | variant | m | obs | rand | span | obs/rand | obs/span | max pair | median gap | min gap |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, p in p2.items():
            if not p:
                continue
            for t in ("enc_self", "dec_self", "cross"):
                for v in VARIANTS:
                    for m in MS:
                        rs = [r for r in p["consistency"] if r["type"] == t and r["variant"] == v and r["m"] == m]
                        if not rs:
                            continue
                        med = lambda k: float(np.median([r[k] for r in rs]))
                        L.append(f"| {lab} | {t} | {v} | {m} | {med('mean_cos2'):.4f} | {med('random'):.4f} | "
                                 f"{med('span'):.4f} | {med('ratio_random'):.2f} | {med('ratio_span'):.2f} | "
                                 f"{float(np.max([r['max_cos2'] for r in rs])):.3f} | {med('median_gap'):.2f} | "
                                 f"{float(np.min([r['min_gap'] for r in rs])):.3f} |")
        L += ["", "Per layer (trained, folded, m = 4): obs / span baseline, median gap_4.", "",
              "| layer | enc_self obs | enc_self span | enc gap | dec_self obs | dec_self span | dec gap | cross obs | cross span | cross gap |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        cons = p2["trained"]["consistency"]
        nl = max(r["layer"] for r in cons) + 1
        for lay in range(nl):
            cells = []
            for t in ("enc_self", "dec_self", "cross"):
                r = [r for r in cons if r["type"] == t and r["layer"] == lay and r["variant"] == "folded" and r["m"] == 4]
                cells += [f"{r[0]['mean_cos2']:.4f}", f"{r[0]['span']:.4f}", f"{r[0]['median_gap']:.2f}"] if r else ["-"] * 3
            L.append(f"| {lay} | " + " | ".join(cells) + " |")
        L.append("")
    oc = _load(out / "outliers.json")
    if oc:
        L += ["## Outlier coordinates", "",
              f"Encoder residual-stream coordinates with mean share x_i^2/||x||^2 > {oc['share_threshold']} "
              f"(averaged over encoder layers 1..n and positions of {oc['n_sentences']} '{oc.get('task')}' prompts): "
              f"{oc['coords']} (shares {oc['mean_share']}, total {oc['total_share']:.3f}). "
              f"Weight diagnostics: {oc['diagnostics']}", ""]
    if p2["trained"] and p2["trained"].get("consistency_noout"):
        L += ["### Head consistency with outlier coordinates projected out (trained, median over layers)", "",
              "| type | variant | m | obs | obs no-outlier | span | span no-outlier |", "|---|---|---|---|---|---|---|"]
        c0, c1 = p2["trained"]["consistency"], p2["trained"]["consistency_noout"]
        for t in ("enc_self", "dec_self", "cross"):
            for v in VARIANTS:
                for m in MS:
                    r0 = [r for r in c0 if r["type"] == t and r["variant"] == v and r["m"] == m]
                    r1 = [r for r in c1 if r["type"] == t and r["variant"] == v and r["m"] == m]
                    if r0 and r1:
                        med = lambda rs, k: float(np.median([r[k] for r in rs]))
                        L.append(f"| {t} | {v} | {m} | {med(r0, 'mean_cos2'):.4f} | {med(r1, 'mean_cos2'):.4f} | "
                                 f"{med(r0, 'span'):.4f} | {med(r1, 'span'):.4f} |")
        L.append("")
    for p3path in sorted(out.glob("part3_*.json")):
        p3 = _load(p3path)
        info = p3["sentences"]
        n = len(info)
        L += [f"## Part 3: straddle test (exploratory), task `{p3.get('task')}`", "",
              f"Prompt `{p3.get('prompt_template')}`; n = {n} sentences (of {p3.get('n_candidates')} drawn; "
              f"source {p3['sentence_source']}); device {p3['device']}; K = {p3['config']['K']}, top m = "
              f"{p3['config']['m']} pairs per head (folded weights), {p3['config']['n_draws']} null draws per "
              "(position, module, head). Space names: `<space>@<threshold %>`, `/noout` = outlier coordinates "
              "projected out. `enc_mismatched` = encoder self-attention of every layer against the Fisher about H "
              "(MISMATCHED space). Bootstrap 95% CIs over sentences (sentence means as units).", ""]
        ov = [i.get("overlap_out_in_src", np.nan) for i in info]
        ex = [i.get("overlap_exact", np.nan) for i in info]
        L += [f"Copying: mean out_in_src {np.nanmean(ov):.3f}, exact copies {int(np.nansum(ex))}/{n}. "
              f"Median visible rank at source positions: 90% {np.nanmedian([i.get('rank90_median_source', np.nan) for i in info]):.0f}, "
              f"95% {np.nanmedian([i['rank95_median_source'] for i in info]):.0f}, "
              f"99% {np.nanmedian([i.get('rank99_median_source', np.nan) for i in info]):.0f}. "
              f"Mean dropped top-K mass {np.mean([i['dropped_mean'] for i in info]):.4f}. "
              f"H Fisher: median {np.median([i['fisher_seconds_H'] for i in info]):.1f} s / sentence.", ""]
        for w, wname in (("w", "omega-weighted"), ("u", "unweighted")):
            for k, kname in (("straddle", "plane-level straddle fraction"), ("score", "plane-level score lam1 - lam2"),
                             ("raw_straddle", "raw (basis-dependent) straddle fraction")):
                if w == "u" and k.startswith("raw"):
                    continue
                L += [f"### {kname}, {wname} (layer = all)", "",
                      "| space | positions | stratum | n sent | median r | observed [CI] | null R^d | obs - null R^d [CI] | null own span | obs - null span [CI] | null re-pairing | obs - null re-pairing [CI] |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
                for r in p3["summary"]:
                    if r["layer"] != "all":
                        continue
                    L.append(f"| {r['space']} | {r['pos_type']} | {r['stratum']} | {r['n_sentences']} | {r['median_r']:.0f} | "
                             f"{_f(r[f'obs_{w}_{k}'])} | {_f(r[f'nall_{w}_{k}'])} | {_f(r[f'diff_nall_{w}_{k}'])} | "
                             f"{_f(r[f'nwin_{w}_{k}'])} | {_f(r[f'diff_nwin_{w}_{k}'])} | "
                             f"{_f(r.get(f'nshuf_{w}_{k}', np.nan))} | {_f(r.get(f'diff_nshuf_{w}_{k}', np.nan))} |")
                L.append("")
        L += ["### Per layer, threshold 95%, source positions, all sentences (omega-weighted)", "",
              "| space | layer | straddle obs [CI] | obs - null span [CI] | score obs [CI] | obs - null span [CI] |",
              "|---|---|---|---|---|---|"]
        for r in p3["summary"]:
            if r["layer"] != "all" and r["space"].endswith("@95") and r["pos_type"] == "source" and r["stratum"] == "all":
                L.append(f"| {r['space']} | {r['layer']} | {_f(r['obs_w_straddle'])} | {_f(r['diff_nwin_w_straddle'])} | "
                         f"{_f(r['obs_w_score'])} | {_f(r['diff_nwin_w_score'])} |")
        L += ["", "### Visible fraction of key / query row space (source positions, layer = all, all sentences)", "",
              "| space | kvis [CI] | qvis [CI] | r/d [CI] |", "|---|---|---|---|"]
        for r in p3["summary"]:
            if r["stratum"] == "all" and r["pos_type"] == "source" and r["layer"] == "all":
                L.append(f"| {r['space']} | {_f(r.get('kvis', np.nan))} | {_f(r.get('qvis', np.nan))} | {_f(r.get('rd', np.nan))} |")
        L += ["", "Per sentence:", "", "| idx | L | T | out_in_src | exact | rank95 src | output |", "|---|---|---|---|---|---|---|"]
        for i in info:
            o = i["output"].replace("|", "/")
            L.append(f"| {i['idx']} | {i['L']} | {i['T']} | {_f(i.get('overlap_out_in_src', np.nan), 2)} | "
                     f"{int(i.get('overlap_exact', 0))} | {i['rank95_median_source']:.0f} | {o[:90]} |")
        L.append("")
    report.parent.mkdir(parents=True, exist_ok=True)
    gen = report.with_name(report.stem + "-tables.md")
    gen.write_text("\n".join(L) + "\n")
    print(f"tables -> {gen}", flush=True)


if __name__ == "__main__":
    main()

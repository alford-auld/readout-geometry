"""S1: readout duality with untied embeddings (spec section 5 S1, hypothesis H1).

Run::

    .venv/bin/python -m codebook_geometry.experiments.s1_duality \
        [--model google/flan-t5-base] [--out runs/cg/s1] [--n-sentences 200] \
        [--tasks paraphrase correct] [--parts copy s11 s12 control]

Parts
-----
copy     paraphrase-prompt copy-rate check (spec section 10, risk 7) on ``--copy-n`` sentences.
s11      input-output correspondence E ~ W_U M (pairing.fit_correspondence) for
         method x centring x row subset x output coordinates, with out-of-sample R^2, permuted-row
         baselines, map_report(M), the reverse fit W_U ~ E N and row-wise cosines.
s12      soft-input test: at decoder position i replace only the input embedding (normally
         E[y_i], y_i = argmax p_{i-1}) by a soft input built from p_{i-1} / z_{i-1}; compare the
         predictions at positions i..i+3 with the hard reference (R1) and the expected-over-tokens
         reference (R2), stratified by the entropy of p_{i-1}.
control  s11 on a random-init model (load_t5(random_init=True)), loaded after the trained model
         has been released (one model in memory at a time).

Indexing (S1.2). Teacher forcing on the greedy output: decoder inputs D = [start, y_1, ..., y_{T-1}],
position i reads D_{<=i} and predicts q_i = p(. | D_{<=i}). For i >= 1, D_i = y_i = argmax q_{i-1}
(greedy), so "p_{t-1}" of the spec is q_{i-1} and z_{t-1} is the final decoder state at i - 1.
Outputs: ``<out>/s11.json``, ``<out>/s12_rows.csv.gz`` (one row per position x condition x offset),
``<out>/s12_steps.csv.gz`` (one row per position), ``<out>/s12_summary.json``, ``<out>/tables.md``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .. import stats as S
from ..pairing import METHODS, fit_correspondence, map_report, permuted_baseline

REPO_ROOT = Path(__file__).resolve().parents[2]

# soft-input conditions, in table order. "d_hard" is the greedy token's embedding (= top-1 of (a)).
CONDITIONS = ("d_hard", "a_mix", "a_top4", "a_top16", "b_eta", "b_eta_sorth", "b_eta_inv",
              "c_latent", "c_latent_rescaled", "e_sample", "f_rand_freq", "g_unigram_mean")
COND_LABEL = {
    "d_hard": "(d) hard greedy token E[y]",
    "a_mix": "(a) E^T p",
    "a_top4": "(a) top-4 E^T p",
    "a_top16": "(a) top-16 E^T p",
    "b_eta": "(b) M^T(eta-mu_W)+mu_E, lstsq",
    "b_eta_sorth": "(b) same, scaled-orth M",
    "b_eta_inv": "(b') literal M^-1, lstsq",
    "c_latent": "(c) z_{t-1} raw",
    "c_latent_rescaled": "(c') z_{t-1} rescaled",
    "e_sample": "(e) E[u], u~p",
    "f_rand_freq": "(f) random frequent token",
    "g_unigram_mean": "(g) unigram-mean embedding",
}
N_OFF = 4  # offsets 0..3 (prediction at i, and persistence at i+1..i+3 with later inputs hard)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


# ============================================================================================
# model helpers
# ============================================================================================


def decode_embeds(cm, H: torch.Tensor, attention_mask, inputs_embeds: torch.Tensor,
                  prefix_cache=None, prefix_len: int = 0, return_cache: bool = False):
    """Final decoder states z (B, T, d) for decoder input EMBEDDINGS (B, T, d) instead of ids.

    HF T5Stack (transformers 5.x) takes ``inputs_embeds`` and uses them as the residual stream
    directly (``embed_tokens`` is only applied to ids; no scaling); with ``inputs_embeds =
    E[ids]`` this reproduces ``cm.decode(H, mask, ids)`` exactly (tests/test_cg_s1.py).
    ``H`` (1 or B, L, d) and ``attention_mask`` (1 or B, L) are broadcast to the batch.

    ``prefix_cache``: a decoder self-attention ``DynamicCache`` of a batch-1 pass over at least
    ``prefix_len`` positions; ``inputs_embeds`` are then positions ``prefix_len..`` and attend to
    the first ``prefix_len`` cached positions (keys/values cropped and broadcast to the batch).
    ``return_cache``: also return the ``EncoderDecoderCache`` of this pass.
    """
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    B = inputs_embeds.shape[0]
    if H.shape[0] != B:
        H = H.expand(B, -1, -1)
    if attention_mask is not None and attention_mask.shape[0] != B:
        attention_mask = attention_mask.expand(B, -1)
    cache = None
    if prefix_cache is not None and prefix_len > 0:
        sc = DynamicCache()
        for l, lay in enumerate(prefix_cache.layers):
            sc.update(lay.keys[:, :, :prefix_len].expand(B, -1, -1, -1).contiguous(),
                      lay.values[:, :, :prefix_len].expand(B, -1, -1, -1).contiguous(), l)
        cache = EncoderDecoderCache(sc, DynamicCache())
    elif return_cache:
        cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    out = cm.model.decoder(inputs_embeds=inputs_embeds, encoder_hidden_states=H,
                           encoder_attention_mask=attention_mask, cache=cache,
                           use_cache=cache is not None)
    if return_cache:
        return out.last_hidden_state, cache
    return out.last_hidden_state


def final_norm_gain(cm) -> torch.Tensor:
    """g (d,): weight of the decoder's final T5LayerNorm (z = g * x / rms(x); W_U reads z)."""
    return cm.model.decoder.final_layer_norm.weight


def first_decoder_norm_gain(cm) -> torch.Tensor:
    """Gain of the first decoder block's self-attention pre-norm (what the first decoder layer
    multiplies the input embedding by, after RMS normalisation)."""
    return cm.model.decoder.block[0].layer[0].layer_norm.weight


def token_counts(tokenizer, sentences, vocab_size: int, batch: int = 2000) -> np.ndarray:
    """(vocab_size,) occurrence counts of token ids in ``sentences`` (no special tokens)."""
    c = np.zeros(vocab_size, dtype=np.int64)
    for i in range(0, len(sentences), batch):
        enc = tokenizer(sentences[i:i + batch], add_special_tokens=False)["input_ids"]
        for ids in enc:
            np.add.at(c, np.asarray(ids, dtype=np.int64), 1)
    return c


def frequent_rows(counts: np.ndarray, min_count: int, exclude=()) -> np.ndarray:
    """Sorted ids with ``counts >= min_count``, minus ``exclude``."""
    keep = counts >= min_count
    keep[list(exclude)] = False
    return np.flatnonzero(keep)


# ============================================================================================
# S1.1  correspondence
# ============================================================================================


def _quantiles(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"mean": float(x.mean()), "q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4],
            "n": int(len(x))}


def _rowcos(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    return np.sum(A * B, axis=1) / np.maximum(na * nb, 1e-30)


def s11_correspondence(E, W_U, g_out, rows_sets: dict, g_in=None, n_perm: int = 3,
                       test_frac: float = 0.1, seed: int = 0, reverse: bool = True,
                       methods=METHODS, keep_fits=()) -> dict:
    """All S1.1 fits. ``E``, ``W_U`` (V, d) numpy; ``g_out`` final decoder norm gain (d,);
    ``g_in`` optional first-decoder-block norm gain (for the "gain_both" coordinates);
    ``rows_sets`` name -> row index array (None = all rows).

    Coordinates: raw (E vs W_U), gain_out (E vs W_U diag(g_out): the head acting on the
    RMS-normalised, pre-gain residual), gain_both (E diag(g_in) vs W_U diag(g_out)).
    Returns {"fits": [...], "cosines": {...}, "kept": {key: CorrespondenceFit}}.
    """
    E = np.asarray(E, np.float64)
    W = np.asarray(W_U, np.float64)
    coords = {"raw": (E, W), "gain_out": (E, W * np.asarray(g_out)[None, :])}
    if g_in is not None:
        coords["gain_both"] = (E * np.asarray(g_in)[None, :], coords["gain_out"][1])
    fits, kept = [], {}
    for rname, rows in rows_sets.items():
        for cname, (Y, X) in coords.items():
            for center in (True, False):
                for method in methods:
                    t0 = time.time()
                    f = fit_correspondence(Y, X, method=method, center=center, rows=rows,
                                           test_frac=test_frac, seed=seed)
                    pb = permuted_baseline(Y, X, n_perm=n_perm, seed=seed, method=method,
                                           center=center, rows=rows, test_frac=test_frac)
                    rep = map_report(f.M)
                    rec = {"direction": "E~W_U M", "rows": rname, "coords": cname, "center": center,
                           "method": method, **f.metrics, "scale": f.scale,
                           "perm_r2_test_mean": pb["r2_test_mean"],
                           "perm_r2_test": pb["r2_test"], "perm_r2_train_mean": pb["r2_train_mean"],
                           "map": {k: v for k, v in rep.items() if k != "sv"},
                           "sv": rep["sv"], "secs": time.time() - t0}
                    fits.append(rec)
                    key = (rname, cname, center, method)
                    if key in keep_fits:
                        kept[key] = f
                    log(f"  S1.1 {rname:>5} {cname:>9} c={int(center)} {method:>17}: "
                        f"R2 test {f.metrics['r2_test']:.3f} (perm {pb['r2_test_mean']:.3f}) "
                        f"dist_sI {rep['dist_scaled_identity']:.3f} dist_diag {rep['dist_diagonal']:.3f}")
                    if reverse and cname != "gain_both":
                        fr = fit_correspondence(X, Y, method=method, center=center, rows=rows,
                                                test_frac=test_frac, seed=seed)
                        rr = map_report(fr.M)
                        fits.append({"direction": "W_U~E N", "rows": rname, "coords": cname,
                                     "center": center, "method": method, **fr.metrics,
                                     "scale": fr.scale, "map": {k: v for k, v in rr.items() if k != "sv"},
                                     "sv": rr["sv"]})
    # row-wise cosines
    cos = {}
    rng = np.random.default_rng(seed)
    for rname, rows in rows_sets.items():
        idx = np.arange(E.shape[0]) if rows is None else np.asarray(rows)
        for cname, (Y, X) in coords.items():
            c = _rowcos(Y[idx], X[idx])
            cperm = _rowcos(Y[idx], X[idx][rng.permutation(len(idx))])
            cos[f"{rname}/{cname}/raw_rows"] = _quantiles(c)
            cos[f"{rname}/{cname}/permuted_rows"] = _quantiles(cperm)
            for method in methods:
                f = fit_correspondence(Y, X, method=method, center=True, rows=rows,
                                       test_frac=test_frac, seed=seed)
                te = f.test_idx
                cos[f"{rname}/{cname}/after_{method}_centred_test"] = _quantiles(
                    _rowcos(Y[te] - f.mu_y, f.predict(X[te]) - f.mu_y))
    return {"fits": fits, "cosines": cos, "kept": kept}


# ============================================================================================
# S1.2  soft-input test
# ============================================================================================


class SoftInputBuilder:
    """Builds the soft-input conditions for a set of positions.

    ``E``, ``W_U`` (V, d) device tensors; ``fit_lstsq`` / ``fit_sorth``: CorrespondenceFit of
    E ~ W_U M on raw coordinates (used for (b), (b'), (b sorth)); ``freq_rows`` index array of
    frequent tokens (for (f)); ``unigram`` (V,) probabilities (for (g)); ``target_norm``: the
    mean embedding-row norm used for (c').
    """

    def __init__(self, E, W_U, fit_lstsq, fit_sorth, freq_rows, unigram, target_norm: float):
        dev, dt = E.device, E.dtype
        self.E, self.W = E, W_U
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        self.M, self.mx, self.my = t(fit_lstsq.M), t(fit_lstsq.mu_x), t(fit_lstsq.mu_y)
        self.Minv = t(np.linalg.inv(fit_lstsq.M))
        self.Ms, self.msx, self.msy = t(fit_sorth.M), t(fit_sorth.mu_x), t(fit_sorth.mu_y)
        self.freq = torch.as_tensor(np.asarray(freq_rows), dtype=torch.long)
        self.g_mean = t(np.asarray(unigram) @ as_np(E))
        self.target_norm = float(target_norm)

    @staticmethod
    def topk_mix(p: torch.Tensor, E: torch.Tensor, k: int) -> torch.Tensor:
        v, ix = p.topk(k, dim=-1)
        v = v / v.sum(-1, keepdim=True)
        return torch.einsum("nk,nkd->nd", v, E[ix])

    def build(self, p_prev: torch.Tensor, z_prev: torch.Tensor, hard_ids: torch.Tensor,
              gen: torch.Generator) -> dict[str, torch.Tensor]:
        """``p_prev`` (n, V), ``z_prev`` (n, d), ``hard_ids`` (n,) -> condition -> (n, d)."""
        E = self.E
        n = p_prev.shape[0]
        eta = p_prev @ self.W
        zr = z_prev * (self.target_norm / z_prev.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        samp = torch.multinomial(p_prev.detach().cpu().double(), 1, generator=gen)[:, 0].to(E.device)
        rf = self.freq[torch.randint(len(self.freq), (n,), generator=gen)].to(E.device)
        return {
            "d_hard": E[hard_ids],
            "a_mix": p_prev @ E,
            "a_top4": self.topk_mix(p_prev, E, 4),
            "a_top16": self.topk_mix(p_prev, E, 16),
            "b_eta": (eta - self.mx) @ self.M + self.my,
            "b_eta_sorth": (eta - self.msx) @ self.Ms + self.msy,
            "b_eta_inv": (eta - self.mx) @ self.Minv + self.my,
            "c_latent": z_prev,
            "c_latent_rescaled": zr,
            "e_sample": E[samp],
            "f_rand_freq": E[rf],
            "g_unigram_mean": self.g_mean.expand(n, -1),
        }


def as_np(x) -> np.ndarray:
    return x.detach().cpu().double().numpy() if hasattr(x, "detach") else np.asarray(x, np.float64)


def _kl(lp_ref: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
    """KL(ref || q) along the last axis (nats), from log-probabilities."""
    return (lp_ref.exp() * (lp_ref - lp)).sum(-1).clamp_min(0.0)


def _entropy(lp: torch.Tensor) -> torch.Tensor:
    return -(lp.exp() * lp).sum(-1)


@torch.no_grad()
def soft_input_sentence(cm, builder: SoftInputBuilder, input_ids, attention_mask, out_ids,
                        r2_k: int = 16, r2_mass: float = 0.99, max_tokens: int = 6144,  # unused (kept for CLI compatibility)
                        gen: torch.Generator | None = None, conditions=CONDITIONS):
    """S1.2 for one source and its greedy output ``out_ids`` (1, 1+T).

    Returns (steps, rows): ``steps`` list of per-position dicts (i, entropy of p_{i-1}, max prob,
    R2 coverage, KL between references, input norms, cos with (a)); ``rows`` list of
    (i, condition, offset, kl_r1, kl_r1_rev, kl_r2, kl_r2_rev, top1_r1, top1_r2).
    """
    gen = gen or torch.Generator().manual_seed(0)
    dev = cm.device
    E = cm.E
    H = cm.encode(input_ids, attention_mask)
    D, _ = cm.teacher_forcing(out_ids.to(dev))
    T = D.shape[1]
    if T < 2:
        return [], []
    base_emb = E[D[0]]                                           # (T, d)
    z0, base_cache = decode_embeds(cm, H, attention_mask, base_emb[None], return_cache=True)
    z0 = z0[0]                                                   # (T, d)
    lp0 = torch.log_softmax(cm.logits(z0), -1)           # (T, V)
    pos = torch.arange(1, T, device=dev)
    p_prev = lp0[pos - 1].exp()
    soft = builder.build(p_prev, z0[pos - 1], D[0, pos], gen)
    # R2 candidates: top tokens of p_{i-1} until r2_mass or r2_k
    pv, pix = p_prev.topk(r2_k, dim=-1)
    ncand = ((pv.cumsum(-1) - pv) < r2_mass).sum(-1).clamp(1, r2_k)    # (n,)
    # row list: (pos_index j, kind, embedding); kind = condition name or ("cand", r)
    row_j, row_kind, row_emb = [], [], []
    for j in range(T - 1):
        for c in conditions:
            if c == "d_hard":
                continue  # identical to candidate 0 (the greedy token)
            row_j.append(j); row_kind.append(c); row_emb.append(soft[c][j])
        for r in range(int(ncand[j])):
            row_j.append(j); row_kind.append(("cand", r)); row_emb.append(E[pix[j, r]])
    row_j = np.asarray(row_j)
    # One decoder call per position i: the hard prefix D_{<i} is shared by all rows of position i,
    # so its self-attention keys/values are taken from one cached base pass (exact, see
    # tests/test_cg_s1.py) and only positions i..i+3 are run for each row.
    results_lp: dict[int, torch.Tensor] = {}
    steps, rows = [], []
    self_cache = base_cache.self_attention_cache
    for j0 in range(T - 1):
        j1 = j0 + 1
        i = j1
        sel = np.flatnonzero(row_j == j0)
        L = min(i + N_OFF, T)
        X = base_emb[i:L].unsqueeze(0).repeat(len(sel), 1, 1)
        X[:, 0] = torch.stack([row_emb[s] for s in sel])
        z = decode_embeds(cm, H, attention_mask, X, prefix_cache=self_cache, prefix_len=i)
        lp = torch.log_softmax(cm.logits(z), -1)                      # (b, L - i, V)
        for k, s in enumerate(sel):
            results_lp[int(s)] = lp[k]
        # metrics for positions j0..j1-1
        for j in range(j0, j1):
            i = j + 1
            idx = np.flatnonzero(row_j == j)
            kinds = [row_kind[s] for s in idx]
            cand = [results_lp[int(s)] for s, kd in zip(idx, kinds) if isinstance(kd, tuple)]
            cand = torch.stack(cand)                               # (k, 4, V)
            w = pv[j, :len(cand)]
            lw = torch.log(w / w.sum())
            lp_r2 = torch.logsumexp(lw[:, None, None] + cand, 0)    # (4, V)
            offs = [o for o in range(N_OFF) if i + o <= T - 1]
            lp_r1 = lp0[i:i + len(offs)]                           # (n_off, V)
            lp_r2 = lp_r2[:len(offs)]
            cond_lp = {"d_hard": cand[0]}
            for s, kd in zip(idx, kinds):
                if not isinstance(kd, tuple):
                    cond_lp[kd] = results_lp[int(s)]
            C = list(conditions)
            LPc = torch.stack([cond_lp[c][:len(offs)] for c in C])     # (C, n_off, V)
            r1, r2 = lp_r1[None], lp_r2[None]
            met = torch.stack([_kl(r1, LPc), _kl(LPc, r1), _kl(r2, LPc), _kl(LPc, r2),
                               (LPc.argmax(-1) == r1.argmax(-1)).to(LPc.dtype),
                               (LPc.argmax(-1) == r2.argmax(-1)).to(LPc.dtype)], -1)  # (C, n_off, 6)
            Vin = torch.stack([soft[c][j] for c in C])                  # (C, d)
            a = soft["a_mix"][j]
            nrm = Vin.norm(dim=-1)
            cosa = (Vin @ a) / (nrm * a.norm()).clamp_min(1e-30)
            scal = torch.stack([_entropy(lp0[i - 1]), p_prev[j].max(), w.sum(),
                                _kl(lp_r1[0], lp_r2[0]), _kl(lp_r2[0], lp_r1[0]),
                                (lp_r1[0].argmax() == lp_r2[0].argmax()).to(lp0.dtype),
                                (pix[j, 0] == D[0, i]).to(lp0.dtype)])
            met, nrm, cosa, scal = (t.detach().cpu().double().numpy() for t in (met, nrm, cosa, scal))
            st = {"i": i, "T": T, "entropy_prev": scal[0], "pmax_prev": scal[1],
                  "greedy_consistent": scal[6], "r2_k": len(cand), "r2_cover": scal[2],
                  "kl_r1_r2": scal[3], "kl_r2_r1": scal[4], "top1_r1_eq_r2": scal[5]}
            for ci, c in enumerate(C):
                st[f"norm_{c}"] = nrm[ci]
                st[f"cos_a_{c}"] = cosa[ci]
            steps.append({k: (float(v) if not isinstance(v, int) else v) for k, v in st.items()})
            for ci, c in enumerate(C):
                for o in offs:
                    rows.append((i, c, o) + tuple(float(x) for x in met[ci, o]))
        for s in sel:
            results_lp.pop(int(s), None)
        j0 = j1
    return steps, rows


# ============================================================================================
# summaries
# ============================================================================================


def add_strata(steps_df, by="task"):
    """Entropy strata of p_{i-1} within each task: T1/T2/T3 terciles and 'top10' (>= 90th pct)."""
    import pandas as pd

    out = []
    for _, g in steps_df.groupby(by):
        q1, q2, q9 = np.quantile(g["entropy_prev"], [1 / 3, 2 / 3, 0.9])
        st = np.where(g["entropy_prev"] <= q1, "T1", np.where(g["entropy_prev"] <= q2, "T2", "T3"))
        g = g.assign(stratum=st, top10=g["entropy_prev"] >= q9)
        out.append(g)
    return pd.concat(out)


def cluster_mean_ci(values, groups, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> S.CI:
    """Percentile CI of the pooled mean with a cluster bootstrap over ``groups``.

    Same estimator and the same random draws as ``stats.bootstrap_ci(values, np.mean,
    groups=groups, seed=seed)`` (one ``rng.integers(0, G, G)`` per replicate, groups ordered as
    ``np.unique``), evaluated from per-group sums instead of materialised index arrays."""
    v = np.asarray(values, dtype=np.float64)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    inv = inv.reshape(-1)
    G = int(inv.max()) + 1
    gsum = np.bincount(inv, weights=v, minlength=G)
    gcnt = np.bincount(inv, minlength=G).astype(np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, G, (n_boot, G))
    mult = np.zeros((n_boot, G))
    np.add.at(mult, (np.repeat(np.arange(n_boot), G), picks.ravel()), 1.0)
    boot = (mult @ gsum) / (mult @ gcnt)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return S.CI(float(v.mean()), float(lo), float(hi))


STRATA = {"all": lambda d: np.ones(len(d), bool), "T1": lambda d: (d["stratum"] == "T1").values,
          "T2": lambda d: (d["stratum"] == "T2").values, "T3": lambda d: (d["stratum"] == "T3").values,
          "top10": lambda d: d["top10"].values.astype(bool)}


def summarize(rows_df, steps_df, n_boot: int = 1000, seed: int = 0) -> dict:
    """Clustered (by sentence) bootstrap CIs of mean KL / top-1 agreement per task x stratum x
    condition at offset 0, persistence by offset, and paired differences vs (a)."""
    steps_df = add_strata(steps_df)
    key = ["task", "sent", "i"]
    df = rows_df.merge(steps_df[key + ["stratum", "top10"]], on=key)
    res = {"strata": {}, "offset0": [], "persistence": [], "paired": []}
    for task, sg in steps_df.groupby("task"):
        for sname, f in STRATA.items():
            m = f(sg)
            e = sg["entropy_prev"].values[m]
            res["strata"][f"{task}/{sname}"] = {
                "n_steps": int(m.sum()), "n_sent": int(len(set(sg["sent"].values[m]))),
                "entropy_min": float(e.min()), "entropy_max": float(e.max()),
                "entropy_mean": float(e.mean()), "pmax_mean": float(sg["pmax_prev"].values[m].mean()),
                "r2_cover_mean": float(sg["r2_cover"].values[m].mean()),
                "r2_k_mean": float(sg["r2_k"].values[m].mean()),
                "kl_r1_r2_mean": float(sg["kl_r1_r2"].values[m].mean()),
                "top1_r1_eq_r2": float(sg["top1_r1_eq_r2"].values[m].mean())}
    metrics = ["kl_r1", "kl_r1_rev", "kl_r2", "kl_r2_rev", "top1_r1", "top1_r2"]
    for (task, cond, off), g in df.groupby(["task", "cond", "offset"]):
        for sname, f in STRATA.items():
            m = f(g)
            if m.sum() < 2:
                continue
            gs = g[m]
            rec = {"task": task, "cond": cond, "offset": int(off), "stratum": sname, "n": int(m.sum())}
            for met in metrics:
                if off > 0 and met not in ("kl_r1", "top1_r1"):
                    continue
                ci = cluster_mean_ci(gs[met].values, gs["sent"].values, n_boot=n_boot, seed=seed)
                rec[met] = [ci.estimate, ci.lo, ci.hi]
                if off == 0 and met.startswith("kl"):
                    rec[met + "_median"] = float(np.median(gs[met].values))
            (res["offset0"] if off == 0 else res["persistence"]).append(rec)
    # paired differences at offset 0: KL(cond) - KL(a_mix) per step, clustered CI of the mean
    d0 = df[df["offset"] == 0]
    base = steps_df.set_index(key)[["stratum", "top10"]]
    for met in ("kl_r1", "kl_r2"):
        P = d0.pivot_table(index=key, columns="cond", values=met).join(base).reset_index()
        for task, g in P.groupby("task"):
            for sname, f in STRATA.items():
                gs = g[f(g)]
                for cond in ("b_eta", "c_latent", "c_latent_rescaled", "g_unigram_mean"):
                    diff = gs[cond].values - gs["a_mix"].values
                    ci = cluster_mean_ci(diff, gs["sent"].values, n_boot=n_boot, seed=seed)
                    res["paired"].append({"task": task, "stratum": sname, "cond": cond, "metric": met,
                                          "diff_vs_a": [ci.estimate, ci.lo, ci.hi], "n": int(len(gs)),
                                          "frac_cond_worse": float(np.mean(diff > 0))})
    # input geometry per condition (per step)
    geo = {}
    for task, sg in steps_df.groupby("task"):
        for c in CONDITIONS:
            geo[f"{task}/{c}"] = {"norm_mean": float(sg[f"norm_{c}"].mean()),
                                  "cos_a_mean": float(sg[f"cos_a_{c}"].mean()),
                                  "cos_a_T3": float(sg[f"cos_a_{c}"][sg["stratum"] == "T3"].mean())}
    res["input_geometry"] = geo
    return res


# ============================================================================================
# tables
# ============================================================================================


def _f(x, nd=3):
    return "nan" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(v, nd=3):
    return f"{_f(v[0], nd)} [{_f(v[1], nd)}, {_f(v[2], nd)}]"


def s11_tables(s11: dict, title: str) -> str:
    L = [f"### {title}: fits E ~ W_U M (out-of-sample R^2 vs permuted rows)", "",
         "| rows | coords | centred | method | R2 train | R2 test | perm R2 test | dist sI | dist diag | dist orth | dist s-orth | polar-I | antisym/sym | cond |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s11["fits"]:
        if r["direction"] != "E~W_U M":
            continue
        m = r["map"]
        L.append(f"| {r['rows']} | {r['coords']} | {int(r['center'])} | {r['method']} | {_f(r['r2_train'])} | "
                 f"{_f(r['r2_test'])} | {_f(r['perm_r2_test_mean'])} | {_f(m['dist_scaled_identity'])} | "
                 f"{_f(m['dist_diagonal'])} | {_f(m['dist_orthogonal'])} | {_f(m['dist_scaled_orthogonal'])} | "
                 f"{_f(m['polar_dist_identity'])} | {_f(m['antisym_ratio'])} | {_f(m['cond'], 1)} |")
    L += ["", f"### {title}: reverse fits W_U ~ E N", "",
          "| rows | coords | centred | method | R2 train | R2 test | dist sI | dist diag | dist s-orth |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in s11["fits"]:
        if r["direction"] != "W_U~E N":
            continue
        m = r["map"]
        L.append(f"| {r['rows']} | {r['coords']} | {int(r['center'])} | {r['method']} | {_f(r['r2_train'])} | "
                 f"{_f(r['r2_test'])} | {_f(m['dist_scaled_identity'])} | {_f(m['dist_diagonal'])} | "
                 f"{_f(m['dist_scaled_orthogonal'])} |")
    L += ["", f"### {title}: row-wise cosine similarity", "",
          "| rows/coords/comparison | mean | q05 | q50 | q95 | n |", "|---|---|---|---|---|---|"]
    for k, q in s11["cosines"].items():
        L.append(f"| {k} | {_f(q['mean'])} | {_f(q['q05'])} | {_f(q['q50'])} | {_f(q['q95'])} | {q['n']} |")
    return "\n".join(L)


def s12_tables(summ: dict) -> str:
    L = ["### S1.2 strata (entropy of p_{t-1}, nats)", "",
         "| task | stratum | steps | sentences | H range | mean pmax | R2 k | R2 cover | KL(R1‖R2) | top1 R1=R2 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in summ["strata"].items():
        t, s = k.split("/")
        L.append(f"| {t} | {s} | {v['n_steps']} | {v['n_sent']} | {_f(v['entropy_min'], 2)}–{_f(v['entropy_max'], 2)} | "
                 f"{_f(v['pmax_mean'])} | {_f(v['r2_k_mean'], 1)} | {_f(v['r2_cover_mean'])} | "
                 f"{_f(v['kl_r1_r2_mean'])} | {_f(v['top1_r1_eq_r2'])} |")
    tasks = sorted({r["task"] for r in summ["offset0"]})
    for met, name in (("kl_r1", "KL(R1 ‖ soft)"), ("kl_r2", "KL(R2 ‖ soft)"),
                      ("kl_r1_rev", "KL(soft ‖ R1)"), ("kl_r2_rev", "KL(soft ‖ R2)"),
                      ("top1_r1", "top-1 agreement with R1"), ("top1_r2", "top-1 agreement with R2")):
        for t in tasks:
            L += ["", f"### {name}, task {t}, offset 0 (mean, 95% CI clustered by sentence)", "",
                  "| condition | all | T1 (low H) | T2 | T3 (high H) | top 10% H |", "|---|---|---|---|---|---|"]
            for c in CONDITIONS:
                cells = []
                for s in ("all", "T1", "T2", "T3", "top10"):
                    r = [x for x in summ["offset0"] if x["task"] == t and x["cond"] == c and x["stratum"] == s]
                    cells.append(_ci(r[0][met]) if r else "")
                L.append(f"| {COND_LABEL[c]} | " + " | ".join(cells) + " |")
    for t in tasks:
        L += ["", f"### Persistence: KL(R1 ‖ soft) by offset, task {t}, stratum T3 (high H)", "",
              "| condition | +0 | +1 | +2 | +3 |", "|---|---|---|---|---|"]
        for c in CONDITIONS:
            cells = []
            for o in range(N_OFF):
                src = summ["offset0"] if o == 0 else summ["persistence"]
                r = [x for x in src if x["task"] == t and x["cond"] == c and x["stratum"] == "T3"
                     and x["offset"] == o]
                cells.append(_ci(r[0]["kl_r1"]) if r else "")
            L.append(f"| {COND_LABEL[c]} | " + " | ".join(cells) + " |")
    L += ["", "### Paired differences KL(cond) − KL(a), offset 0 (mean, 95% CI clustered by sentence)", "",
          "| task | stratum | condition | ref | diff | frac steps cond worse |", "|---|---|---|---|---|---|"]
    for r in summ["paired"]:
        L.append(f"| {r['task']} | {r['stratum']} | {COND_LABEL[r['cond']]} | {r['metric']} | "
                 f"{_ci(r['diff_vs_a'])} | {_f(r['frac_cond_worse'], 2)} |")
    L += ["", "### Input geometry (per step): norm, cosine with (a)", "",
          "| task | condition | mean norm | mean cos with (a) | mean cos with (a), T3 |", "|---|---|---|---|---|"]
    for k, v in summ["input_geometry"].items():
        t, c = k.split("/")
        L.append(f"| {t} | {COND_LABEL[c]} | {_f(v['norm_mean'], 2)} | {_f(v['cos_a_mean'])} | {_f(v['cos_a_T3'])} |")
    return "\n".join(L)


# ============================================================================================
# copy-rate check
# ============================================================================================


@torch.no_grad()
def greedy_outputs(cm, prompts, max_new_tokens: int, batch: int = 16) -> list[torch.Tensor]:
    """Greedy output ids (1, 1+T) per prompt (batched; each trimmed after EOS)."""
    outs = []
    for k in range(0, len(prompts), batch):
        b = cm.tokenize(prompts[k:k + batch])
        # HF generate with KV cache (greedy); much faster than the cache-free cm.greedy. The greedy
        # property y_i = argmax q_{i-1} is re-checked under teacher forcing ("greedy_consistent").
        ids = cm.model.generate(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                                do_sample=False, num_beams=1, max_new_tokens=max_new_tokens)
        for r in range(ids.shape[0]):
            D, tg = cm.teacher_forcing(ids[r:r + 1])
            outs.append(torch.cat([D, tg[:, -1:]], 1).cpu())
    return outs


def copy_check(cm, sentences, templates: dict, max_new_tokens: int = 80) -> dict:
    from ..tasks import lexical_overlap

    res = {}
    for name, tpl in templates.items():
        ids = greedy_outputs(cm, [tpl.format(s=s) for s in sentences], max_new_tokens)
        texts = [cm.tokenizer.decode(x[0], skip_special_tokens=True) for x in ids]
        ov = [lexical_overlap(s, o) for s, o in zip(sentences, texts)]
        agg = {k: float(np.nanmean([o[k] for o in ov])) for k in ov[0]}
        agg["frac_bigram_gt_0.9"] = float(np.mean([o["bigram_out_in_src"] > 0.9 for o in ov]))
        agg["len_ratio"] = float(np.mean([len(o.split()) / max(len(s.split()), 1)
                                          for s, o in zip(sentences, texts)]))
        res[name] = {"template": tpl, **agg, "examples": list(zip(sentences[:6], texts[:6]))}
        log(f"  copy {name:>13}: exact {agg['exact']:.2f} out_in_src {agg['out_in_src']:.2f} "
            f"bigram {agg['bigram_out_in_src']:.2f} len_ratio {agg['len_ratio']:.2f}")
    return res


# ============================================================================================
# main
# ============================================================================================


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--out", default="runs/cg/s1")
    ap.add_argument("--parts", nargs="+", default=["copy", "s11", "s12", "control"])
    ap.add_argument("--n-sentences", type=int, default=200)
    ap.add_argument("--sentence-seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="+", default=["paraphrase", "correct"])
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--copy-n", type=int, default=30)
    ap.add_argument("--count-sentences", type=int, default=20000,
                    help="sentences used for the token-frequency count (frequent-token subset)")
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--n-perm", type=int, default=3)
    ap.add_argument("--r2-k", type=int, default=16)
    ap.add_argument("--r2-mass", type=float, default=0.99)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=6144, help="rows x length per decoder batch")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import pandas as pd

    from ..models import load_t5
    from ..tasks import PARAPHRASE_VARIANTS, TEMPLATES, format_prompt, lexical_overlap, load_sentences

    out = Path(a.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(a), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t_all = time.time()

    log(f"loading {a.model}")
    cm = load_t5(a.model, local_files_only=True, device=a.device)
    meta["untied"] = cm.untied_info
    meta["device"] = str(cm.device)
    V = cm.vocab_size
    log(f"untied: {cm.untied_info}; V={V} d={cm.d} device={cm.device}")

    # frequent-token subset from a token count over English sentences (disjoint from S1.2 sample
    # not required: only used to pick rows)
    count_sents = load_sentences(a.count_sentences, seed=12345)
    counts = token_counts(cm.tokenizer, count_sents, V)
    special = [cm.config.pad_token_id, cm.eos_token_id, cm.tokenizer.unk_token_id]
    freq = frequent_rows(counts, a.min_count, exclude=special)
    unigram = counts.astype(np.float64)
    unigram[special] = 0
    unigram /= unigram.sum()
    n_tok_vocab = len(cm.tokenizer)
    meta["rows"] = {"V_head": V, "tokenizer_len": n_tok_vocab, "n_freq": int(len(freq)),
                    "min_count": a.min_count, "count_sentences": a.count_sentences,
                    "n_tokens_counted": int(counts.sum()), "n_seen_ge1": int((counts > 0).sum()),
                    "freq_mass": float(counts[freq].sum() / counts.sum())}
    log(f"rows: {meta['rows']}")
    rows_sets = {"all": None, "freq": freq}

    E_np = as_np(cm.E)
    W_np = as_np(cm.W_U)
    g_out = as_np(final_norm_gain(cm))
    g_in = as_np(first_decoder_norm_gain(cm))
    norms_E, norms_W = np.linalg.norm(E_np, axis=1), np.linalg.norm(W_np, axis=1)
    meta["row_norms"] = {f"{n}/{r}": _quantiles(x if r == "all" else x[freq])
                         for n, x in (("E", norms_E), ("W_U", norms_W)) for r in ("all", "freq")}
    meta["gains"] = {"g_out": _quantiles(g_out), "g_in": _quantiles(g_in)}

    if "copy" in a.parts:
        log("copy-rate check")
        cs = load_sentences(a.copy_n, seed=1)
        tpls = dict(PARAPHRASE_VARIANTS)
        tpls["correct"] = TEMPLATES["correct"]
        cr = copy_check(cm, cs, tpls, a.max_new_tokens)
        (out / "copy_check.json").write_text(json.dumps(_jsonable(cr), indent=1))

    fit_lstsq = fit_sorth = None
    if "s11" in a.parts or "s12" in a.parts:
        log("S1.1 correspondence")
        keep = {("freq", "raw", True, "lstsq"), ("freq", "raw", True, "scaled_orthogonal")}
        do_full = "s11" in a.parts
        s11 = s11_correspondence(E_np, W_np, g_out, rows_sets if do_full else {"freq": freq},
                                 g_in=g_in if do_full else None, n_perm=a.n_perm if do_full else 1,
                                 seed=a.seed, reverse=do_full,
                                 methods=METHODS if do_full else ("scaled_orthogonal", "lstsq"),
                                 keep_fits=keep)
        fit_lstsq = s11["kept"][("freq", "raw", True, "lstsq")]
        fit_sorth = s11["kept"][("freq", "raw", True, "scaled_orthogonal")]
        if do_full:
            (out / "s11.json").write_text(json.dumps(_jsonable(
                {"meta": meta, "fits": s11["fits"], "cosines": s11["cosines"]}), indent=1))

    if "s12" in a.parts:
        log("S1.2 soft-input test")
        dev, dt = cm.device, cm.dtype
        target_norm = float(norms_E[freq].mean())
        meta["c_rescaled_target_norm"] = target_norm
        builder = SoftInputBuilder(cm.E, cm.W_U, fit_lstsq, fit_sorth, freq, unigram, target_norm)
        sents = load_sentences(a.n_sentences, seed=a.sentence_seed)
        all_steps, all_rows, outputs = [], [], []
        t0 = time.time()
        for task in a.tasks:
            prompts = [format_prompt(task, s) for s in sents]
            outs = greedy_outputs(cm, prompts, a.max_new_tokens)
            log(f"  {task}: greedy done ({time.time() - t0:.0f}s)")
            for k, (s, pr, oi) in enumerate(zip(sents, prompts, outs)):
                b = cm.tokenize(pr)
                gen = torch.Generator().manual_seed(a.seed * 100003 + k * 7 + (task == "correct"))
                steps, rows = soft_input_sentence(cm, builder, b["input_ids"], b["attention_mask"], oi,
                                                  r2_k=a.r2_k, r2_mass=a.r2_mass, max_tokens=a.max_tokens,
                                                  gen=gen)
                text = cm.tokenizer.decode(oi[0], skip_special_tokens=True)
                outputs.append({"task": task, "sent": k, "source": s, "output": text,
                                **lexical_overlap(s, text)})
                for st in steps:
                    all_steps.append({"task": task, "sent": k, **st})
                for r in rows:
                    all_rows.append((task, k) + r)
                if (k + 1) % 20 == 0:
                    el = time.time() - t0
                    log(f"  {task}: {k + 1}/{len(sents)} sentences, {len(all_steps)} steps, {el:.0f}s")
        steps_df = pd.DataFrame(all_steps)
        rows_df = pd.DataFrame(all_rows, columns=["task", "sent", "i", "cond", "offset", "kl_r1",
                                                  "kl_r1_rev", "kl_r2", "kl_r2_rev", "top1_r1", "top1_r2"])
        steps_df.to_csv(out / "s12_steps.csv.gz", index=False)
        rows_df.to_csv(out / "s12_rows.csv.gz", index=False)
        pd.DataFrame(outputs).to_csv(out / "s12_outputs.csv.gz", index=False)
        meta["s12_secs"] = time.time() - t0
        log(f"  S1.2 forward done in {meta['s12_secs']:.0f}s; summarising")
        summ = summarize(rows_df, steps_df, n_boot=a.n_boot, seed=a.seed)
        od = pd.DataFrame(outputs)
        summ["output_copy"] = {t: {k: float(g[k].mean()) for k in ("exact", "out_in_src", "bigram_out_in_src")}
                               for t, g in od.groupby("task")}
        summ["d_hard_sanity_max_kl_r1"] = float(rows_df.loc[(rows_df.cond == "d_hard") & (rows_df.offset == 0),
                                                            "kl_r1"].max())
        (out / "s12_summary.json").write_text(json.dumps(_jsonable({"meta": meta, **summ}), indent=1))

    # release the trained model before building the random-init control
    del cm
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    if "control" in a.parts:
        log("control: random-init S1.1")
        cr_m = load_t5(a.model, random_init=True, seed=a.seed, local_files_only=True, device="cpu",
                       load_tokenizer=False)
        Er, Wr, gr = as_np(cr_m.E), as_np(cr_m.W_U), as_np(final_norm_gain(cr_m))
        meta["control_untied"] = cr_m.untied_info
        del cr_m
        gc.collect()
        s11c = s11_correspondence(Er, Wr, gr, rows_sets, n_perm=1, seed=a.seed, reverse=False,
                                  methods=("scaled_orthogonal", "lstsq"))
        (out / "s11_control.json").write_text(json.dumps(_jsonable(
            {"fits": s11c["fits"], "cosines": s11c["cosines"]}), indent=1))

    # tables
    T = [f"# S1 tables ({a.model})", ""]
    if (out / "copy_check.json").exists():
        cr = json.loads((out / "copy_check.json").read_text())
        T += ["### Copy-rate check", "", "| variant | template | exact copy | out-in-src | src-in-out | bigram out-in-src | frac bigram>0.9 | len ratio |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in cr.items():
            T.append(f"| {k} | `{v['template']!r}` | {_f(v['exact'], 2)} | {_f(v['out_in_src'], 2)} | "
                     f"{_f(v['src_in_out'], 2)} | {_f(v['bigram_out_in_src'], 2)} | "
                     f"{_f(v['frac_bigram_gt_0.9'], 2)} | {_f(v['len_ratio'], 2)} |")
        T.append("")
    if (out / "s11.json").exists():
        T += [s11_tables(json.loads((out / "s11.json").read_text()), "trained"), ""]
    if (out / "s11_control.json").exists():
        T += [s11_tables(json.loads((out / "s11_control.json").read_text()), "random-init control"), ""]
    if (out / "s12_summary.json").exists():
        T += [s12_tables(json.loads((out / "s12_summary.json").read_text())), ""]
    (out / "tables.md").write_text("\n".join(T))
    meta["total_secs"] = time.time() - t_all
    (out / "meta.json").write_text(json.dumps(_jsonable(meta), indent=1))
    log(f"done in {meta['total_secs']:.0f}s -> {out}")


if __name__ == "__main__":
    main()

"""PSE training loss (spec §8): L = L_tok + alpha * L_sent + gamma * L_rec.

Input: a batch dict from ``baselines.common.make_batch`` (clean ``ids``/``pad_mask`` and two
independently corrupted views ``v1_*``/``v2_*``), optionally extended by :func:`add_readout_index`
with fixed-size (bucketed) gather indices of the loss positions, which keeps the shapes seen by
``mx.compile`` to a handful.

* L_tok  per view: sum(weight * nll(original token)) / sum(loss_mask), POVM readout evaluated only
         at loss positions (``log_probs_at``); mean of the two views.
* L_sent symmetric InfoNCE over the B x B matrix of ``log_kernel`` between the sentence Gaussians of
         view 1 (rows) and view 2 (columns); positives on the diagonal. The kernel keeps its
         log-determinant term (it is the spec's similarity).
* L_rec  z = mu_K + sqrt(Sigma_K) * eps from view 1; mean NLL of the CLEAN tokens over real
         positions under ``rec_log_probs``.

Positions whose clean target is a special token (in practice [UNK], ~2e-4 of the training tokens,
present in ~1% of spans) are excluded from L_tok and L_rec, numerator and denominator: both
readouts give specials log-prob -1e9 by construction, so one such target adds ~1e9 to the loss.
"""
from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from .config import N_SPECIAL
from .state import State

VIEWS = ("v1", "v2")


# --------------------------------------------------------------------------------------------
# Readout index (host side, numpy)
# --------------------------------------------------------------------------------------------

def readout_index(loss_mask: np.ndarray, weight: np.ndarray, bucket: int = 512, offset: int = 0):
    """Flat indices of loss positions padded to a multiple of ``bucket``.

    Returns (idx int32 (N,), w float32 (N,), valid float32 (N,)); padded entries point at flat
    position ``offset`` with weight 0 and valid 0."""
    lm = np.asarray(loss_mask, dtype=bool).reshape(-1)
    pos = np.flatnonzero(lm)
    k = len(pos)
    N = max(bucket, int(math.ceil(k / bucket)) * bucket) if bucket > 0 else max(k, 1)
    idx = np.full(N, offset, dtype=np.int32)
    idx[:k] = pos + offset
    w = np.zeros(N, dtype=np.float32)
    w[:k] = np.asarray(weight, dtype=np.float32).reshape(-1)[pos]
    valid = np.zeros(N, dtype=np.float32)
    valid[:k] = 1.0
    return idx, w, valid


def target_ok(ids) -> mx.array:
    """True where the clean token is a regular (non-special) token, i.e. predictable."""
    return ids >= N_SPECIAL


def add_readout_index(batch: dict, bucket: int = 512) -> dict:
    """Adds ``{v}_idx``, ``{v}_iw``, ``{v}_iv`` (see :func:`readout_index`) and the denominator
    ``{v}_den`` = number of loss positions with a regular target. The view-2 indices are offset
    by B*L so that both views index one concatenated (2B, L) state."""
    B, L = batch["ids"].shape
    ok = np.array(batch["ids"]) >= N_SPECIAL
    out = dict(batch)
    for j, v in enumerate(VIEWS):
        lm = np.array(batch[f"{v}_loss_mask"]) & ok
        idx, w, valid = readout_index(lm, np.array(batch[f"{v}_weight"]), bucket, offset=j * B * L)
        out[f"{v}_idx"], out[f"{v}_iw"], out[f"{v}_iv"] = mx.array(idx), mx.array(w), mx.array(valid)
        out[f"{v}_den"] = mx.array(np.float32(lm.sum()))
    return out


# --------------------------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------------------------

def cat_states(s1: State, s2: State) -> State:
    return State(*(mx.concatenate([x, y], axis=0) for x, y in zip(s1, s2)))


def split_state(s: State, B: int) -> tuple[State, State]:
    return State(*(x[:B] for x in s)), State(*(x[B:] for x in s))


def token_terms(model, state2: State, batch: dict):
    """L_tok from the concatenated (2B, L) state. Returns (loss, nll_unweighted, acc)."""
    if "v1_idx" not in batch:
        batch = add_readout_index(batch, bucket=0)
    B, L = batch["ids"].shape
    idx = mx.concatenate([batch["v1_idx"], batch["v2_idx"]])
    N1 = batch["v1_idx"].shape[0]
    clean = mx.concatenate([batch["ids"], batch["ids"]], axis=0).reshape(-1)
    tgt = clean[idx]
    logp = model.log_probs_at(state2, idx)                               # (N, V)
    nll = -mx.take_along_axis(logp, tgt[:, None], axis=-1)[:, 0]
    hit = (mx.argmax(logp, axis=-1) == tgt).astype(mx.float32)
    loss = nll_u = acc = 0.0
    for v, sl in (("v1", slice(0, N1)), ("v2", slice(N1, None))):
        w, valid = batch[f"{v}_iw"], batch[f"{v}_iv"]
        den = mx.maximum(batch[f"{v}_den"], 1.0)
        loss = loss + (w * nll[sl]).sum() / den
        nll_u = nll_u + (valid * nll[sl]).sum() / den
        acc = acc + (valid * hit[sl]).sum() / den
    return loss / 2, nll_u / 2, acc / 2


def info_nce(model, mu1, S1, mu2, S2):
    """Symmetric InfoNCE on K_ij = log N(mu1_i; mu2_j, S1_i + S2_j). Returns (loss, metrics)."""
    K = model.log_kernel(mu1, S1, mu2, S2)                                # (B, B)
    B = K.shape[0]
    diag = mx.diagonal(K)
    rows = mx.logsumexp(K, axis=1) - diag
    cols = mx.logsumexp(K, axis=0) - diag
    loss = 0.5 * (rows.mean() + cols.mean())
    lab = mx.arange(B)
    acc = 0.5 * ((mx.argmax(K, axis=1) == lab).astype(mx.float32).mean()
                 + (mx.argmax(K, axis=0) == lab).astype(mx.float32).mean())
    off = (K.sum() - diag.sum()) / max(B * (B - 1), 1)
    return loss, {"sent_acc": acc, "kern_diag": diag.mean(), "kern_off": off}


def rec_term(model, mu, S, ids, pad_mask, key):
    """Mean NLL of the clean ids at real positions given z = mu + sqrt(S) * eps."""
    eps = mx.random.normal(mu.shape, key=key)
    z = mu + mx.sqrt(S) * eps
    logp = model.rec_log_probs(z, ids.shape[1])                           # (B, L, V)
    nll = -mx.take_along_axis(logp, ids[..., None].astype(mx.int32), axis=-1)[..., 0]
    m = (pad_mask & target_ok(ids)).astype(mx.float32)
    return (nll * m).sum() / mx.maximum(m.sum(), 1.0)


def _merge_aux(a1: dict, a2: dict) -> dict:
    out = {}
    for k in a1:
        if k == "hbar":
            out[k] = a1[k]
        elif k.startswith("viol"):
            out[k] = a1[k] + a2[k]
        elif k == "max_log_ratio":
            out[k] = mx.maximum(a1[k], a2[k])
        else:
            out[k] = 0.5 * (a1[k] + a2[k])
    return out


def encode_views(model, batch, key, cov_mode=None, n_probes=None, concat=True, aux=True):
    """Encode both views. Returns (state (2B, L), aux or None)."""
    pm = batch["pad_mask"]
    if concat:
        x = mx.concatenate([batch["v1_ids"], batch["v2_ids"]], axis=0)
        m2 = mx.concatenate([pm, pm], axis=0)
        if aux:
            return model.forward(x, m2, cov_mode=cov_mode, n_probes=n_probes, key=key)
        return model.encode(x, m2, cov_mode=cov_mode, n_probes=n_probes, key=key), None
    k1, k2 = mx.random.split(key, 2)
    if aux:
        s1, a1 = model.forward(batch["v1_ids"], pm, cov_mode=cov_mode, n_probes=n_probes, key=k1)
        s2, a2 = model.forward(batch["v2_ids"], pm, cov_mode=cov_mode, n_probes=n_probes, key=k2)
        return cat_states(s1, s2), _merge_aux(a1, a2)
    s1 = model.encode(batch["v1_ids"], pm, cov_mode=cov_mode, n_probes=n_probes, key=k1)
    s2 = model.encode(batch["v2_ids"], pm, cov_mode=cov_mode, n_probes=n_probes, key=k2)
    return cat_states(s1, s2), None


def pse_loss(model, batch: dict, key, alpha: float = 0.1, gamma: float = 0.1, cov_mode=None,
             n_probes=None, concat: bool = True, aux: bool = True):
    """-> (total, metrics). ``key`` drives the Hutchinson probes and the L_rec sample."""
    k_enc, k_rec = mx.random.split(key, 2)
    B = batch["ids"].shape[0]
    pm = batch["pad_mask"]
    state2, aux_d = encode_views(model, batch, k_enc, cov_mode, n_probes, concat, aux)
    l_tok, nll_u, acc = token_terms(model, state2, batch)
    s1, s2 = split_state(state2, B)
    mu1, S1 = model.sentence_from_state(s1, pm)
    mu2, S2 = model.sentence_from_state(s2, pm)
    l_sent, sm = info_nce(model, mu1, S1, mu2, S2)
    l_rec = rec_term(model, mu1, S1, batch["ids"], pm, k_rec)
    total = l_tok + alpha * l_sent + gamma * l_rec
    metrics = {"loss": total, "tok_loss": l_tok, "sent_loss": l_sent, "rec_loss": l_rec,
               "tok_nll": nll_u, "tok_acc": acc, **sm}
    if aux_d is not None:
        metrics.update(aux_metrics(aux_d, state2, mx.concatenate([pm, pm], axis=0)))
    return total, metrics


def det_margin(state: State, pad_mask, hbar) -> dict:
    """How far below the bound the output state goes, over real positions: min of
    D / (hbar^2/4) and the number of modes with D < 0.99 hbar^2/4 (a gross violation, unlike
    fp32 rounding at the bound, which state.violations also counts)."""
    ratio = state.det / (hbar * hbar / 4.0)
    m = pad_mask[..., None]
    return {"out_min_det_ratio": mx.min(mx.where(m, ratio, mx.inf)),
            "out_gross_viol": mx.sum(m & (ratio < 0.99))}


def aux_metrics(aux_d: dict, state2: State | None = None, pm2=None) -> dict:
    """Per-step constraint-violation total and per-block statistics from the encoder aux dict."""
    out = {"violations": aux_d["violations"].sum() + aux_d["violations_embed"]}
    if state2 is not None:
        out.update(det_margin(state2, pm2, aux_d["hbar"]))
    for k in ("lam", "abs_r", "sa", "sb", "abs_c", "max_log_ratio", "violations"):
        out[f"blk_{k}"] = aux_d[k]
    if "abs_theta" in aux_d:                     # only when the phase rotation is on
        out["blk_abs_theta"] = aux_d["abs_theta"]
    return out


def pse_aux(model, batch: dict, key, cov_mode=None, n_probes=None, concat: bool = True) -> dict:
    """The aux statistics of exactly the encoder forward that ``pse_loss`` with the same key
    runs (same probes), without gradients. Used when the training step itself runs without aux
    (MLX 0.32.5 fails to compile value_and_grad through checkpointed blocks that emit aux)."""
    k_enc, _ = mx.random.split(key, 2)
    st2, aux_d = encode_views(model, batch, k_enc, cov_mode, n_probes, concat, aux=True)
    pm = batch["pad_mask"]
    return aux_metrics(aux_d, st2, mx.concatenate([pm, pm], axis=0))

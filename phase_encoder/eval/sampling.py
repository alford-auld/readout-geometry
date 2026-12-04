"""H4: does z absorb the total correlation? Three collapse schemes, scored by a reference MLM.

    uv run python -m phase_encoder.eval.hypotheses --run runs/NAME --which h4 \
        [--h4-spans 500] [--h4-samples 4] [--mh-steps 200] [--ref-device cpu|mps]

Protocol (PLAN §2): take a held-out span x of length L, choose a set M of round(0.5 L) real positions
(fixed seed), replace them by [MASK] (input x~), and fill them with

(i)   independent collapse: x_i ~ q_i(.) := p_theta(. | i; x~) independently for i in M, where
      p_theta(. | i; x~) is the POVM token posterior (§6.1) of the encoder run on x~;
(ii)  "z first, then tokens": z ~ N(mu_K(x~), Sigma_K(x~)) from the sentence head (§6.2), then
      x_i ~ p_rec(. | z, pos_i) independently from the factorized reconstruction decoder of L_rec;
(iii) Metropolis-Hastings: start from a scheme-(i) sample and run T single-site MH steps targeting
      the model's pseudo-energy (below); the proposal resamples one site from q (the scheme-(i)
      posterior).
Unmasked positions keep their original tokens in every scheme. Specials have probability 0 under
both readouts, so samples only contain regular tokens.

Pseudo-energy and acceptance ratio
----------------------------------
For a completed span x (x_O fixed, x_M variable) the energy is the negative pseudo-log-likelihood

    E(x) = - sum_{i in M} log p_theta(x_i | x_{-i}),

where p_theta(. | x_{-i}) is the POVM posterior at i when position i (only) is replaced by [MASK]
and every other position carries its current token. The MH target is pi(x_M) = exp(-E(x)) / Z with
Z = sum_{x_M} exp(-E(x)). One step: pick a site s uniformly from M, draw v ~ q_s, set x' = x with
x'_s = v, and accept with probability

    A(x -> x') = min(1, exp(E(x) - E(x')) * q_s(x_s) / q_s(v)).

Z appears in pi(x') and pi(x) alike and cancels in pi(x')/pi(x) = exp(E(x) - E(x')); the factor
q_s(x_s)/q_s(v) is the Hastings correction (q does not depend on the current state, so the reverse
proposal of x' -> x has probability (1/|M|) q_s(x_s)). With this ratio pi is stationary exactly
(detailed balance; tests/test_eval.py checks invariance on a 3-token toy energy).

What is approximated: pi is the normalized exp(PLL), which is *not* the model's joint distribution
(a bidirectional denoiser defines conditionals, not a joint; the conditionals need not be
compatible with any joint), and the sum runs over the masked sites only (the observed positions'
conditionals also depend on x_M; ``--energy-positions all`` includes them, at twice the cost). MH
removes the factorization error of independent collapse with respect to this pseudo-joint, nothing
more. Cost: one energy evaluation is |M| encoder forwards of the full span (each with one site
masked); every MH step needs one (the current energy is cached), so a chain costs about
T |M| forwards; with |M| ~ 50, T = 200 that is ~10^4 span forwards per sample.

Scoring: every completed span is detokenized with ``data/tokenizer.json`` and scored by the
pseudo-log-likelihood under pretrained ``distilroberta-base`` (each reference token masked in turn,
log-prob of the original token), divided by the number of reference tokens (PLL per token). The
original text (upper reference) and a uniform-random fill of the same positions (lower reference)
are scored the same way. Also reported: L_rec NLL of the held-out spans (clean input, and the
50%-masked input of this protocol).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..config import MASK_ID, N_SPECIAL
from ..data import SpanDataset, load_tokenizer
from ..losses import rec_term
from .common import EVAL_COV_MODE, bootstrap_ci, heldout_indices, write_eval

SCHEMES = ("independent", "z_first", "mh")


# --------------------------------------------------------------------------------------------
# Generic pieces (numpy; tested on toy targets)
# --------------------------------------------------------------------------------------------

def sample_categorical(logp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw per row of a (..., V) array of log-probabilities (Gumbel-max)."""
    g = rng.gumbel(size=logp.shape)
    return np.argmax(np.where(np.isfinite(logp), logp, -np.inf) + g, axis=-1)


def mh_log_accept(E_old, E_new, logq_old, logq_new):
    """log of the MH acceptance ratio for target exp(-E) and a state-independent site proposal q:
    (E_old - E_new) + log q(x_old) - log q(x_new)."""
    return (E_old - E_new) + logq_old - logq_new


def metropolis_hastings(x0: np.ndarray, sites: np.ndarray, logq: np.ndarray, energy_fn, n_steps: int,
                        rng: np.random.Generator, E0=None):
    """Single-site MH on C chains at once.

    x0 (C, L) int states; sites (S,) positions that may change; logq (S, V) proposal
    log-probabilities per site; energy_fn(X (K, L)) -> (K,) energies. Returns
    (x (C, L), E (C,), stats dict)."""
    x = np.array(x0, copy=True)
    C = x.shape[0]
    S = len(sites)
    E = np.asarray(energy_fn(x) if E0 is None else E0, dtype=np.float64).copy()
    rows = np.arange(C)
    n_acc = n_moves = n_prop = 0
    for _ in range(n_steps):
        s = rng.integers(0, S, size=C)
        v = sample_categorical(logq[s], rng)
        pos = sites[s]
        old = x[rows, pos]
        changed = v != old
        n_prop += C
        u = np.log(rng.random(C))
        if not changed.any():
            n_acc += C
            continue
        xp = x[changed].copy()
        xp[np.arange(len(xp)), pos[changed]] = v[changed]
        Ep = np.asarray(energy_fn(xp), dtype=np.float64)
        la = mh_log_accept(E[changed], Ep, logq[s[changed], old[changed]], logq[s[changed], v[changed]])
        acc = u[changed] < la
        idx = np.flatnonzero(changed)[acc]
        x[idx] = xp[acc]
        E[idx] = Ep[acc]
        n_acc += int((~changed).sum()) + int(acc.sum())
        n_moves += int(acc.sum())
    # accept_rate counts proposals equal to the current token as accepted; move_rate does not
    return x, E, {"accept_rate": n_acc / max(n_prop, 1), "move_rate": n_moves / max(n_prop, 1),
                  "proposals": n_prop}


# --------------------------------------------------------------------------------------------
# Model pieces
# --------------------------------------------------------------------------------------------

def mask_sites(length: int, frac: float, rng: np.random.Generator) -> np.ndarray:
    k = max(1, int(round(frac * length)))
    return np.sort(rng.choice(length, size=min(k, length), replace=False))


def pse_energy_fn(model, pm_row: np.ndarray, positions: np.ndarray, chunk: int = 8,
                  cov_mode: str = EVAL_COV_MODE):
    """-> energy_fn(X (K, L)) = -sum_{i in positions} log p(X_i | X_{-i}) (site i masked)."""
    L = len(pm_row)
    P = len(positions)
    pm1 = mx.array(np.asarray(pm_row, dtype=bool)[None])

    def energy(X):
        X = np.asarray(X, dtype=np.int32)
        K = X.shape[0]
        copies = np.repeat(X, P, axis=0)                          # (K*P, L)
        r = np.arange(K * P)
        pos = np.tile(positions, K)
        tgt = copies[r, pos].copy()
        copies[r, pos] = MASK_ID
        out = np.empty(K * P, dtype=np.float64)
        for c in range(0, K * P, chunk):
            sl = slice(c, c + chunk)
            ids = mx.array(copies[sl])
            n = ids.shape[0]
            st = model.encode(ids, mx.broadcast_to(pm1, (n, L)), cov_mode=cov_mode)
            flat = mx.array((np.arange(n) * L + pos[sl]).astype(np.int32))
            lp = model.log_probs_at(st, flat)                     # (n, V)
            val = mx.take_along_axis(lp, mx.array(tgt[sl])[:, None], axis=-1)[:, 0]
            mx.eval(val)
            out[sl] = np.array(val, dtype=np.float64)
        return -out.reshape(K, P).sum(1)

    return energy


def independent_posterior(model, x_masked: np.ndarray, pm_row: np.ndarray, sites: np.ndarray) -> np.ndarray:
    st = model.encode(mx.array(x_masked[None].astype(np.int32)), mx.array(pm_row[None]), cov_mode=EVAL_COV_MODE)
    lp = model.log_probs_at(st, mx.array(sites.astype(np.int32)))
    mx.eval(lp)
    return np.array(lp, dtype=np.float64), st


def z_first_fill(model, st, pm_row, x_masked, sites, n, rng) -> np.ndarray:
    mu, S = model.sentence_from_state(st, mx.array(pm_row[None]))
    eps = mx.array(rng.standard_normal((n, mu.shape[-1])).astype(np.float32))
    z = mu + mx.sqrt(S) * eps                                       # (n, d)
    lp = model.rec_log_probs(z, len(pm_row))[:, mx.array(sites.astype(np.int32))]   # (n, S, V)
    mx.eval(lp)
    lp = np.array(lp, dtype=np.float64)
    x = np.repeat(x_masked[None], n, axis=0)
    x[:, sites] = sample_categorical(lp, rng)
    return x


# --------------------------------------------------------------------------------------------
# Reference MLM (PyTorch)
# --------------------------------------------------------------------------------------------

class RefPLL:
    """Pseudo-log-likelihood per reference token under a pretrained masked LM."""

    def __init__(self, name: str = "distilroberta-base", device: str = "cpu", batch: int = 16):
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForMaskedLM.from_pretrained(name).to(device).eval()
        self.device, self.batch = device, batch

    def __call__(self, text: str) -> tuple[float, int]:
        """-> (PLL / n_tokens, n_tokens)."""
        torch = self.torch
        enc = self.tok(text, truncation=True, max_length=512, return_tensors="pt")
        ids = enc["input_ids"][0]
        T = len(ids) - 2                      # without <s> and </s>
        if T <= 0:
            return float("nan"), 0
        total = 0.0
        with torch.no_grad():
            for c in range(0, T, self.batch):
                pos = torch.arange(1 + c, 1 + min(T, c + self.batch))
                x = ids.repeat(len(pos), 1)
                x[torch.arange(len(pos)), pos] = self.tok.mask_token_id
                logits = self.model(input_ids=x.to(self.device),
                                    attention_mask=torch.ones_like(x).to(self.device)).logits
                lp = torch.log_softmax(logits[torch.arange(len(pos)), pos].float(), dim=-1)
                total += float(lp[torch.arange(len(pos)), ids[pos].to(self.device)].sum())
        return total / T, T


# --------------------------------------------------------------------------------------------
# H4
# --------------------------------------------------------------------------------------------

def rec_nll(model, cfg, spans: list[np.ndarray], masked: list[np.ndarray] | None, chunk=8, seed=0) -> float:
    """Mean L_rec NLL of the clean tokens (real positions, regular targets) given z from the
    sentence Gaussian of the clean (masked=None) or the masked input."""
    tot = cnt = 0.0
    for c in range(0, len(spans), chunk):
        sub = spans[c:c + chunk]
        l = max(len(s) for s in sub)
        ids = np.zeros((len(sub), l), np.int32)
        inp = np.zeros((len(sub), l), np.int32)
        pm = np.zeros((len(sub), l), bool)
        for r, s in enumerate(sub):
            ids[r, :len(s)] = s
            inp[r, :len(s)] = s if masked is None else masked[c + r]
            pm[r, :len(s)] = True
        mu, S = model.sentence(mx.array(inp), mx.array(pm), cov_mode=EVAL_COV_MODE)
        ok = pm & (ids >= N_SPECIAL)
        v = rec_term(model, mu, S, mx.array(ids), mx.array(pm), mx.random.key(seed * 7919 + c))
        tot += float(v) * ok.sum()
        cnt += ok.sum()
    return tot / max(cnt, 1)


def run_h4(run_dir, model, cfg, mt, args) -> Path:
    t0 = time.time()
    if mt != "pse":
        return write_eval(run_dir, "h4", model, mt, {}, {"not_applicable": "PSE only (needs z and the rec decoder)"})
    n_spans, n_samp, T = args.h4_spans, args.h4_samples, args.mh_steps
    frac, chunk = args.mask_frac, args.chunk
    seed = cfg.eval_seed
    tok = load_tokenizer(cfg.data_dir)
    ref = RefPLL(args.ref_model, args.ref_device, args.ref_batch)
    ds = SpanDataset(cfg.eval_data)
    idx = heldout_indices(cfg, n_spans, seed=seed + 4)
    V = cfg.model.vocab_size
    per_span = []
    spans, masked_inputs = [], []
    accept = []
    examples = []
    t_mh = 0.0
    for si, i in enumerate(idx):
        rng = np.random.default_rng([seed, 4, int(i)])
        x = np.asarray(ds.span(int(i))[:cfg.seq_len], dtype=np.int64)
        L = len(x)
        pm = np.ones(L, dtype=bool)
        sites = mask_sites(L, frac, rng)
        xm = x.copy()
        xm[sites] = MASK_ID
        spans.append(x)
        masked_inputs.append(xm)
        logq, st = independent_posterior(model, xm, pm, sites)
        fills = {}
        xi = np.repeat(xm[None], n_samp, axis=0)
        xi[:, sites] = sample_categorical(np.broadcast_to(logq, (n_samp,) + logq.shape), rng)
        fills["independent"] = xi
        fills["z_first"] = z_first_fill(model, st, pm, xm, sites, n_samp, rng)
        if T > 0:
            ta = time.time()
            epos = sites if args.energy_positions == "masked" else np.arange(L)
            efn = pse_energy_fn(model, pm, epos, chunk, args.energy_cov_mode)
            xmh, _, stt = metropolis_hastings(xi, sites, logq, efn, T, rng)
            t_mh += time.time() - ta
            fills["mh"] = xmh
            accept.append((stt["accept_rate"], stt["move_rate"]))
        rnd = xm.copy()
        rnd[sites] = rng.integers(N_SPECIAL, V, size=len(sites))
        texts = {k: [tok.decode(r.tolist()) for r in v] for k, v in fills.items()}
        texts["original"] = [tok.decode(x.tolist())]
        texts["random"] = [tok.decode(rnd.tolist())]
        scores = {k: [ref(t)[0] for t in v] for k, v in texts.items()}
        per_span.append({"span": int(i), "length": L, "n_masked": int(len(sites)), "pll": scores})
        if si < 3:
            examples.append({"span": int(i), "masked_text": tok.decode(xm.tolist(), skip_special_tokens=False),
                             **{k: v[0] for k, v in texts.items()}})
        if (si + 1) % 10 == 0 or si + 1 == len(idx):
            print(f"[h4] {si + 1}/{len(idx)} spans, {time.time() - t0:.0f}s", flush=True)
    names = [s for s in SCHEMES if s in per_span[0]["pll"]] + ["original", "random"]
    span_mean = {k: np.array([np.nanmean(p["pll"][k]) for p in per_span]) for k in names}
    res = {"pll_per_token": {k: dict(zip(("mean", "lo", "hi"), bootstrap_ci(v))) for k, v in span_mean.items()}}
    diffs = {}
    if "z_first" in span_mean:
        diffs["z_first_minus_independent"] = span_mean["z_first"] - span_mean["independent"]
    if "mh" in span_mean:
        diffs["mh_minus_independent"] = span_mean["mh"] - span_mean["independent"]
        diffs["abs_gap_independent_to_mh_minus_abs_gap_z_first_to_mh"] = (
            np.abs(span_mean["independent"] - span_mean["mh"]) - np.abs(span_mean["z_first"] - span_mean["mh"]))
    res["paired_differences"] = {k: dict(zip(("mean", "lo", "hi"), bootstrap_ci(v))) for k, v in diffs.items()}
    res["mh_accept_rate"] = float(np.mean([a for a, _ in accept])) if accept else None
    res["mh_move_rate"] = float(np.mean([m for _, m in accept])) if accept else None
    res["rec_nll_clean_input"] = rec_nll(model, cfg, spans, None, chunk)
    res["rec_nll_masked_input"] = rec_nll(model, cfg, spans, masked_inputs, chunk)
    res["examples"] = examples
    res["per_span"] = per_span
    settings = {"n_spans": len(idx), "n_samples": n_samp, "mh_steps": T, "mask_frac": frac,
                "energy": "-sum_{i in sites} log p(x_i | x_-i), site i masked",
                "energy_positions": args.energy_positions, "energy_cov_mode": args.energy_cov_mode,
                "proposal": "uniform site, token from the independent-collapse posterior q_s",
                "ref_model": args.ref_model, "ref_device": args.ref_device,
                "span_seed": seed + 4, "cov_mode": EVAL_COV_MODE, "mh_seconds": t_mh}
    return write_eval(run_dir, "h4", model, mt, settings, res, t0)

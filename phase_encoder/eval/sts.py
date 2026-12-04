"""H5: STS-B Spearman for every model type (spec §10).

    uv run python -m phase_encoder.eval.sts --run runs/NAME [--splits validation test] [--max-pairs N]
    (or: python -m phase_encoder.eval.hypotheses --run runs/NAME --which h5)

Data: ``sentence-transformers/stsb`` (scores in [0, 1], rescaled here to the usual 0-5). Sentences
are tokenized with ``data/tokenizer.json`` (no special tokens, as in the training spans) and truncated
to 128 tokens.

Similarities (Spearman against the gold score, per split):
* all models  ``cos_pooled``: cosine of the pooled embedding. Baselines: their ``embed`` (mean of the
  final hidden states over real tokens). PSE: the mean over real tokens of the output means [a; b]
  (2n), the analogue of mean pooling.
* PSE also    ``cos_mu_K``: cosine of mu_K (the model's own sentence embedding, ``model.embed``), and
              ``log_kernel``: the expected-likelihood kernel log N(mu_K1; mu_K2, Sigma_K1 + Sigma_K2)
              (the training similarity of L_sent, diagonal Sigma_K, with its log-determinant term).
PSE uses cov_mode="exact".
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..data import load_tokenizer
from .common import EVAL_COV_MODE, load_run, spearman, write_eval

STSB_DATASET = "sentence-transformers/stsb"
MAX_LEN = 128


def load_stsb(split: str) -> list[tuple[str, str, float]]:
    """-> [(sentence1, sentence2, score in [0, 5])]."""
    from datasets import load_dataset
    ds = load_dataset(STSB_DATASET, split=split)
    scale = 5.0 if max(ds["score"]) <= 1.0 + 1e-6 else 1.0
    return [(r["sentence1"], r["sentence2"], float(r["score"]) * scale) for r in ds]


_TOK = {}


def tokenize(texts: list[str], data_dir="data", max_len: int = MAX_LEN) -> list[np.ndarray]:
    if data_dir not in _TOK:
        _TOK[data_dir] = load_tokenizer(data_dir)
    tok = _TOK[data_dir]
    out = []
    for e in tok.encode_batch(texts):
        ids = np.array(e.ids[:max_len], dtype=np.int32)
        out.append(ids if len(ids) else np.array([1], dtype=np.int32))      # [UNK] for empty text
    return out


def encode_texts(model, model_type: str, texts: list[str], chunk: int = 8, data_dir="data") -> dict:
    """Embeddings in input order. Keys: pooled (N, d), length (N,); PSE also mu_K, S_K (N, n)."""
    toks = tokenize(texts, data_dir)
    order = np.argsort([len(t) for t in toks], kind="stable")
    N = len(toks)
    res = {}
    for c in range(0, N, chunk):
        sub = order[c:c + chunk]
        l = max(len(toks[i]) for i in sub)
        ids = np.zeros((len(sub), l), dtype=np.int32)
        pm = np.zeros((len(sub), l), dtype=bool)
        for r, i in enumerate(sub):
            ids[r, :len(toks[i])] = toks[i]
            pm[r, :len(toks[i])] = True
        ids_m, pm_m = mx.array(ids), mx.array(pm)
        if model_type == "pse":
            st = model.encode(ids_m, pm_m, cov_mode=EVAL_COV_MODE)
            mu, S = model.sentence_from_state(st, pm_m)
            w = pm_m.astype(mx.float32)[..., None]
            pooled = (mx.concatenate([st.a, st.b], axis=-1) * w).sum(1) / w.sum(1)
            vals = {"pooled": pooled, "mu_K": mu, "S_K": S}
        else:
            vals = {"pooled": model.embed(ids_m, pm_m)}
        mx.eval(vals)
        for k, v in vals.items():
            a = np.array(v, dtype=np.float64)
            if k not in res:
                res[k] = np.zeros((N,) + a.shape[1:])
            res[k][sub] = a
    res["length"] = np.array([len(t) for t in toks], dtype=np.float64)
    return res


def cosine(x, y) -> np.ndarray:
    nx = np.linalg.norm(x, axis=1)
    ny = np.linalg.norm(y, axis=1)
    return (x * y).sum(1) / np.maximum(nx * ny, 1e-12)


def log_kernel_pairs(mu1, S1, mu2, S2) -> np.ndarray:
    S = S1 + S2
    d = mu1 - mu2
    return -0.5 * (d * d / S + np.log(S) + math.log(2 * math.pi)).sum(1)


def sts_scores(model, model_type, rows, chunk=8, data_dir="data") -> dict:
    e1 = encode_texts(model, model_type, [r[0] for r in rows], chunk, data_dir)
    e2 = encode_texts(model, model_type, [r[1] for r in rows], chunk, data_dir)
    gold = np.array([r[2] for r in rows])
    out = {"cos_pooled": spearman(cosine(e1["pooled"], e2["pooled"]), gold)}
    if model_type == "pse":
        out["cos_mu_K"] = spearman(cosine(e1["mu_K"], e2["mu_K"]), gold)
        out["log_kernel"] = spearman(log_kernel_pairs(e1["mu_K"], e1["S_K"], e2["mu_K"], e2["S_K"]), gold)
    out["n_pairs"] = len(rows)
    return out


def run_h5(run_dir, model, cfg, mt, args) -> Path:
    t0 = time.time()
    splits = getattr(args, "sts_splits", ["validation", "test"])
    maxp = getattr(args, "sts_max_pairs", None)
    res = {}
    for sp in splits:
        rows = load_stsb(sp)
        if maxp:
            rows = rows[:maxp]
        res[sp] = sts_scores(model, mt, rows, args.chunk, cfg.data_dir)
    settings = {"dataset": STSB_DATASET, "splits": splits, "max_pairs": maxp, "max_len": MAX_LEN,
                "tokenizer": str(Path(cfg.data_dir) / "tokenizer.json"), "cov_mode": EVAL_COV_MODE,
                "pooled": "PSE: mean over real tokens of [a; b]; baselines: model.embed (mean pool)"}
    return write_eval(run_dir, "h5", model, mt, settings, res, t0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--splits", dest="sts_splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--max-pairs", dest="sts_max_pairs", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=8)
    args = ap.parse_args(argv)
    model, cfg, mt = load_run(args.run, args.ckpt)
    print(run_h5(args.run, model, cfg, mt, args))


if __name__ == "__main__":
    main()

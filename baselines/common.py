"""Shared pieces of the baselines (spec §10): a pre-LN RoPE transformer encoder, the MLM head and
token loss used by the main model, pooling, the batch builder and a parameter counter.

Batch dict (all mx arrays, shape (B, L) unless noted), built by :func:`make_batch`:
    ids, pad_mask                       clean tokens, True = real token
    v1_ids, v1_kind, v1_loss_mask, v1_weight   first corrupted view  (noise.Corruptor)
    v2_ids, v2_kind, v2_loss_mask, v2_weight   second, independent view
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

NEG_INF = -1e9  # finite, so a fully masked row (a pad query) gives a uniform row instead of NaN


@dataclass
class EncoderConfig:
    vocab_size: int = 16000
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 1024
    max_len: int = 128
    dropout: float = 0.1          # hidden and attention-probability dropout (BERT default)
    rope_base: float = 10000.0
    init_std: float = 0.02


# --------------------------------------------------------------------------------------------
# Batch
# --------------------------------------------------------------------------------------------

def make_batch(ids: np.ndarray, pad_mask: np.ndarray, corruptor, rng: np.random.Generator) -> dict:
    """numpy (ids, pad_mask) from SpanDataset.batches -> batch dict of mx arrays with two
    independently corrupted views (two Corruptor.corrupt calls)."""
    ids = np.asarray(ids, dtype=np.int32)
    pad_mask = np.asarray(pad_mask, dtype=bool)
    out = {"ids": mx.array(ids), "pad_mask": mx.array(pad_mask)}
    for v in ("v1", "v2"):
        c = corruptor.corrupt(ids, pad_mask, rng)
        out[f"{v}_ids"] = mx.array(c.ids.astype(np.int32))
        out[f"{v}_kind"] = mx.array(c.kind.astype(np.int32))
        out[f"{v}_loss_mask"] = mx.array(c.loss_mask.astype(bool))
        out[f"{v}_weight"] = mx.array(c.weight.astype(np.float32))
    return out


# --------------------------------------------------------------------------------------------
# Masks
# --------------------------------------------------------------------------------------------

def attention_mask(pad_mask: mx.array, attn_window: int | None = None, causal: bool = False) -> mx.array:
    """Additive mask (B, 1, L, L): key padding, optional band |i - j| <= attn_window, optional causal."""
    B, L = pad_mask.shape
    allowed = mx.broadcast_to(pad_mask[:, None, None, :], (B, 1, L, L))
    if attn_window is not None or causal:
        pos = mx.arange(L)
        rel = pos[:, None] - pos[None, :]          # i - j
        band = mx.ones((L, L), dtype=mx.bool_)
        if attn_window is not None:
            band = band & (mx.abs(rel) <= attn_window)
        if causal:
            band = band & (rel >= 0)
        allowed = allowed & band[None, None]
    return mx.where(allowed, 0.0, NEG_INF).astype(mx.float32)


def mean_pool(h: mx.array, pad_mask: mx.array) -> mx.array:
    m = pad_mask.astype(h.dtype)[..., None]
    return (h * m).sum(axis=1) / mx.maximum(m.sum(axis=1), 1.0)


# --------------------------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float, rope_base: float | None):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)
        self.rope = nn.RoPE(self.head_dim, base=rope_base) if rope_base is not None else None
        self.attn_drop = nn.Dropout(dropout)

    def _split(self, x):
        B, L, _ = x.shape
        return x.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

    def __call__(self, x, mask, memory=None):
        """mask: additive (B, 1, Lq, Lk). memory: keys/values source (cross-attention, no RoPE)."""
        kv = x if memory is None else memory
        q, k, v = self._split(self.q_proj(x)), self._split(self.k_proj(kv)), self._split(self.v_proj(kv))
        if self.rope is not None and memory is None:
            q, k = self.rope(q), self.rope(k)
        scores = (q * (1.0 / math.sqrt(self.head_dim))) @ k.transpose(0, 1, 3, 2)
        if mask is not None:
            scores = scores + mask
        probs = self.attn_drop(mx.softmax(scores, axis=-1))
        out = (probs @ v).transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], -1)
        return self.o_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d, d_ff)
        self.fc2 = nn.Linear(d_ff, d)

    def __call__(self, x):
        return self.fc2(nn.gelu(self.fc1(x)))


class EncoderLayer(nn.Module):
    """Pre-LN: x + Drop(Attn(LN(x))); x + Drop(FFN(LN(x)))."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg.d_model, cfg.n_heads, cfg.dropout, cfg.rope_base)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)

    def __call__(self, x, mask):
        x = x + self.drop(self.attn(self.ln1(x), mask))
        return x + self.drop(self.ffn(self.ln2(x)))


class Encoder(nn.Module):
    """Token embedding (no absolute positions; RoPE in every attention) + pre-LN stack + final LN."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embedding.weight = mx.random.normal((cfg.vocab_size, cfg.d_model)) * cfg.init_std
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.layers = [EncoderLayer(cfg) for _ in range(cfg.n_layers)]
        self.ln_f = nn.LayerNorm(cfg.d_model)

    def __call__(self, ids, pad_mask, attn_window: int | None = None):
        mask = attention_mask(pad_mask, attn_window)
        x = self.emb_drop(self.embedding(ids))
        for layer in self.layers:
            x = layer(x, mask)
        return self.ln_f(x)


class MLMHead(nn.Module):
    """BERT MLM head: dense + GELU + LN, then the tied embedding matrix and an output bias."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.d_model, cfg.d_model)
        self.ln = nn.LayerNorm(cfg.d_model)
        self.bias = mx.zeros((cfg.vocab_size,))

    def __call__(self, h, embedding: nn.Embedding):
        return embedding.as_linear(self.ln(nn.gelu(self.dense(h)))) + self.bias


# --------------------------------------------------------------------------------------------
# Losses / utilities
# --------------------------------------------------------------------------------------------

def token_nll(logits: mx.array, targets: mx.array) -> mx.array:
    """-log p(target) at every position, (B, L)."""
    return nn.losses.cross_entropy(logits, targets, reduction="none")


def denoising_loss(logits, targets, loss_mask, weight):
    """Main-model token loss: sum(weight * nll) / sum(loss_mask). Returns (loss, nll, accuracy)."""
    nll = token_nll(logits, targets)
    lm = loss_mask.astype(mx.float32)
    n = mx.maximum(lm.sum(), 1.0)
    loss = (weight * nll * lm).sum() / n
    plain = (nll * lm).sum() / n
    acc = ((logits.argmax(-1) == targets).astype(mx.float32) * lm).sum() / n
    return loss, plain, acc


def count_params(model: nn.Module) -> dict:
    """Embedding = token embedding matrix (+ the vocab-sized output bias); the rest is non-embedding."""
    emb = non = 0
    for name, p in tree_flatten(model.parameters()):
        if "embedding" in name or name.endswith(("head.bias", "out_bias")):
            emb += p.size
        else:
            non += p.size
    return {"embedding": emb, "non_embedding": non, "total": emb + non}

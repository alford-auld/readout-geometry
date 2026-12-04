"""TSDAE baseline (Wang, Reimers, Gurevych 2021): a denoising auto-encoder with a sentence bottleneck.

The encoder (same BERT-small stack) reads a noisy sentence and pools it into one vector z (mean pooling
over real tokens; the data has no [CLS] token, and the TSDAE paper finds mean and [CLS] pooling close).
A small transformer decoder (2 layers, causal self-attention with RoPE, teacher forcing) reconstructs
the clean sentence; its cross-attention sees ONLY z (a single key/value). Token embeddings are shared by
encoder input, decoder input and decoder output.

Noise (``noise``):
* "delete" (paper default): delete each real token with probability ``del_ratio`` = 0.6, keep at least
  one, and left-compact the survivors (so RoPE positions stay contiguous). Sampled with mx.random inside
  ``loss`` (seed via mx.random.seed).
* "corruptor": the encoder reads ``v1_ids`` (the main model's aligned noise).

Loss: mean NLL of the clean tokens over real positions (decoder input = [CLS] as BOS + ids[:-1]).
"""
from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from .common import (Attention, Encoder, EncoderConfig, FeedForward, attention_mask, mean_pool,
                     token_nll)
from phase_encoder.config import CLS_ID, PAD_ID


@dataclass
class TSDAEConfig(EncoderConfig):
    n_dec_layers: int = 2
    noise: str = "delete"         # "delete" | "corruptor"
    del_ratio: float = 0.6
    bos_id: int = CLS_ID


class DecoderLayer(nn.Module):
    """Pre-LN: causal self-attn, cross-attn to the sentence vector only, FFN."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.self_attn = Attention(cfg.d_model, cfg.n_heads, cfg.dropout, cfg.rope_base)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.cross_attn = Attention(cfg.d_model, cfg.n_heads, cfg.dropout, None)
        self.ln3 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)

    def __call__(self, x, mask, memory):
        x = x + self.drop(self.self_attn(self.ln1(x), mask))
        x = x + self.drop(self.cross_attn(self.ln2(x), None, memory=memory))
        return x + self.drop(self.ffn(self.ln3(x)))


class Decoder(nn.Module):
    def __init__(self, cfg: TSDAEConfig):
        super().__init__()
        self.layers = [DecoderLayer(cfg) for _ in range(cfg.n_dec_layers)]
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.out_bias = mx.zeros((cfg.vocab_size,))

    def __call__(self, x_emb, pad_mask, z, embedding):
        mask = attention_mask(pad_mask, causal=True)
        x = self.drop(x_emb)
        mem = z[:, None, :]
        for layer in self.layers:
            x = layer(x, mask, mem)
        return embedding.as_linear(self.ln_f(x)) + self.out_bias


def delete_noise(ids: mx.array, pad_mask: mx.array, ratio: float) -> tuple[mx.array, mx.array]:
    """Delete each real token with prob. ratio (keep >= 1), left-compact. Same shape as the input."""
    B, L = ids.shape
    u = mx.random.uniform(shape=(B, L))
    keep = (u >= ratio) & pad_mask
    # rows with nothing kept: keep one uniformly chosen real token
    lens = pad_mask.astype(mx.int32).sum(1)
    pick = mx.minimum((mx.random.uniform(shape=(B,)) * lens).astype(mx.int32), mx.maximum(lens - 1, 0))
    none = keep.astype(mx.int32).sum(1) == 0
    pos = mx.arange(L)
    keep = keep | (none[:, None] & (pos[None, :] == pick[:, None]))
    order = mx.argsort(mx.where(keep, pos[None, :], pos[None, :] + L), axis=1)
    new_keep = mx.take_along_axis(keep, order, axis=1)
    new_ids = mx.where(new_keep, mx.take_along_axis(ids, order, axis=1), PAD_ID)
    return new_ids, new_keep


class TSDAE(nn.Module):
    def __init__(self, cfg: TSDAEConfig | None = None):
        super().__init__()
        self.cfg = cfg or TSDAEConfig()
        assert self.cfg.noise in ("delete", "corruptor"), self.cfg.noise
        self.encoder = Encoder(self.cfg)
        self.decoder = Decoder(self.cfg)

    def embed(self, ids, pad_mask):
        return mean_pool(self.encoder(ids, pad_mask), pad_mask)

    def token_logits(self, ids, pad_mask, attn_window=None):
        raise NotImplementedError("TSDAE has no per-position token head on its input; "
                                  "use reconstruction_logits")

    def reconstruction_logits(self, ids, pad_mask, enc_ids=None, enc_mask=None):
        """Teacher-forced decoder log-probs (B, L, V) of the clean ids given z = embed(enc_ids)
        (default: the clean ids themselves). Position t predicts ids[:, t]."""
        z = self.embed(ids if enc_ids is None else enc_ids, pad_mask if enc_mask is None else enc_mask)
        logits = self._decode(ids, pad_mask, z)
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def _decode(self, ids, pad_mask, z):
        B = ids.shape[0]
        dec_in = mx.concatenate([mx.full((B, 1), self.cfg.bos_id, dtype=ids.dtype), ids[:, :-1]], axis=1)
        dec_mask = mx.concatenate([mx.ones((B, 1), dtype=mx.bool_), pad_mask[:, :-1]], axis=1)
        return self.decoder(self.encoder.embedding(dec_in), dec_mask, z, self.encoder.embedding)

    def loss(self, batch):
        ids, pm = batch["ids"], batch["pad_mask"]
        if self.cfg.noise == "delete":
            enc_ids, enc_mask = delete_noise(ids, pm, self.cfg.del_ratio)
        else:
            enc_ids, enc_mask = batch["v1_ids"], pm
        z = self.embed(enc_ids, enc_mask)
        logits = self._decode(ids, pm, z)
        nll = token_nll(logits, ids)
        m = pm.astype(mx.float32)
        n = mx.maximum(m.sum(), 1.0)
        loss = (nll * m).sum() / n
        acc = ((logits.argmax(-1) == ids).astype(mx.float32) * m).sum() / n
        return loss, {"loss": loss, "rec_nll": loss, "rec_acc": acc}

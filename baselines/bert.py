"""BERT-small baseline (spec §10): d = 256, 6 layers, 4 heads, FFN 1024, pre-LN, GELU, RoPE,
tied input/output embeddings, no NSP. Trained on the main model's noise and token loss:
the input is view 1 (``v1_ids``), the target is the clean token at ``v1_loss_mask`` positions,
loss = sum(v1_weight * nll) / sum(v1_loss_mask).
"""
from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from .common import Encoder, EncoderConfig, MLMHead, denoising_loss, mean_pool


@dataclass
class BertConfig(EncoderConfig):
    pass


class BertSmall(nn.Module):
    def __init__(self, cfg: BertConfig | None = None):
        super().__init__()
        self.cfg = cfg or BertConfig()
        self.encoder = Encoder(self.cfg)
        self.head = MLMHead(self.cfg)

    def hidden(self, ids, pad_mask, attn_window=None):
        return self.encoder(ids, pad_mask, attn_window)

    def logits_from_hidden(self, h):
        return self.head(h, self.encoder.embedding)

    def token_logits(self, ids, pad_mask, attn_window: int | None = None):
        """Log-probabilities (B, L, V) at every position (no masking of the input: for H2 this is
        self-prediction on clean input)."""
        logits = self.logits_from_hidden(self.hidden(ids, pad_mask, attn_window))
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def embed(self, ids, pad_mask):
        return mean_pool(self.hidden(ids, pad_mask), pad_mask)

    def mlm_loss(self, batch, h=None):
        if h is None:
            h = self.hidden(batch["v1_ids"], batch["pad_mask"])
        logits = self.logits_from_hidden(h)
        return denoising_loss(logits, batch["ids"], batch["v1_loss_mask"], batch["v1_weight"])

    def loss(self, batch):
        loss, nll, acc = self.mlm_loss(batch)
        return loss, {"loss": loss, "tok_loss": loss, "tok_nll": nll, "tok_acc": acc}

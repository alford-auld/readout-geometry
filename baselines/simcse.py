"""Unsupervised SimCSE baseline (Gao, Yao, Chen 2021) on the BERT-small encoder, trained from scratch.

Paper setup (unsupervised): each sentence is encoded twice; the only difference between the two
passes is the dropout mask (standard dropout p = 0.1). Positive = the other pass of the same
sentence, negatives = the second pass of every other sentence in the batch. Similarity = cosine,
temperature 0.05, loss = cross-entropy over the B x B similarity matrix with the diagonal as target
(one direction, as in the paper). During unsupervised training a one-layer MLP (Linear + tanh) sits on
top of the representation and is dropped at test time.

Deviations, all config-switchable:
* ``views = "noise"``: the two passes take ``v1_ids`` and ``v2_ids`` (the main model's InfoNCE on two
  corrupted views); dropout stays on. ``views = "dropout"`` is the paper's setup on clean ``ids``.
* ``mlm_weight`` (default 0.1) adds the BERT denoising loss on view 1, because from scratch, without
  a token objective, contrastive-only training gives a weak encoder. In "noise" mode the MLM term reuses
  the view-1 forward pass; in "dropout" mode it costs a third pass.
* Pooling: the data has no [CLS] token, so the representation is mean pooling over real tokens of the
  final (LayerNormed) layer, for training and for ``embed`` alike. The SimCSE paper reports mean pooling
  on par with [CLS] for unsupervised SimCSE, and mean pooling matches the BERT and TSDAE baselines and
  the main model's sentence readout (a pooled summary over all tokens).
"""
from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from .bert import BertSmall
from .common import EncoderConfig, mean_pool


@dataclass
class SimCSEConfig(EncoderConfig):
    views: str = "dropout"        # "dropout" (paper) | "noise" (v1_ids / v2_ids)
    temperature: float = 0.05
    mlm_weight: float = 0.1       # auxiliary denoising (BERT) loss on view 1; 0 disables
    mlp_head: bool = True         # Linear + tanh on the pooled vector, training only (paper, unsup)


class SimCSE(nn.Module):
    def __init__(self, cfg: SimCSEConfig | None = None):
        super().__init__()
        self.cfg = cfg or SimCSEConfig()
        assert self.cfg.views in ("dropout", "noise"), self.cfg.views
        self.bert = BertSmall(self.cfg)
        if self.cfg.mlp_head:
            self.mlp = nn.Linear(self.cfg.d_model, self.cfg.d_model)

    def _project(self, z):
        return mx.tanh(self.mlp(z)) if self.cfg.mlp_head else z

    def token_logits(self, ids, pad_mask, attn_window: int | None = None):
        return self.bert.token_logits(ids, pad_mask, attn_window)

    def embed(self, ids, pad_mask):
        return self.bert.embed(ids, pad_mask)

    def contrastive(self, z1, z2):
        z1 = z1 / mx.maximum(mx.linalg.norm(z1, axis=-1, keepdims=True), 1e-8)
        z2 = z2 / mx.maximum(mx.linalg.norm(z2, axis=-1, keepdims=True), 1e-8)
        sim = (z1 @ z2.T) / self.cfg.temperature
        labels = mx.arange(sim.shape[0])
        loss = nn.losses.cross_entropy(sim, labels, reduction="mean")
        acc = (sim.argmax(-1) == labels).astype(mx.float32).mean()
        return loss, acc

    def loss(self, batch):
        pm = batch["pad_mask"]
        if self.cfg.views == "dropout":
            h1 = self.bert.hidden(batch["ids"], pm)
            h2 = self.bert.hidden(batch["ids"], pm)
            hv1 = None
        else:
            h1 = self.bert.hidden(batch["v1_ids"], pm)
            h2 = self.bert.hidden(batch["v2_ids"], pm)
            hv1 = h1
        c_loss, c_acc = self.contrastive(self._project(mean_pool(h1, pm)), self._project(mean_pool(h2, pm)))
        metrics = {"cl_loss": c_loss, "cl_acc": c_acc}
        loss = c_loss
        if self.cfg.mlm_weight > 0:
            t_loss, t_nll, t_acc = self.bert.mlm_loss(batch, hv1)
            loss = loss + self.cfg.mlm_weight * t_loss
            metrics.update(tok_loss=t_loss, tok_nll=t_nll, tok_acc=t_acc)
        metrics["loss"] = loss
        return loss, metrics

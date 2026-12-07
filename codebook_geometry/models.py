"""Thin wrapper around HF ``T5ForConditionalGeneration`` (spec sections 2.1, 2.4, 3, 10).

Pipeline and notation
---------------------
    input_ids --encoder--> H (B, L, d)            last encoder layer AFTER the final RMS norm,
                                                   i.e. exactly what decoder cross-attention reads
    H, decoder_input_ids --decoder--> z (B, T, d)  final decoder hidden states (after the decoder's
                                                   final RMS norm)
    logits = W_U (s z),   s = d_model**-0.5 if the HF model rescales decoder outputs, else 1.

``s`` reproduces the HF detail that T5 checkpoints with tied embeddings rescale the decoder output
before ``lm_head``. In transformers 5.x this is stored in ``config.scale_decoder_outputs`` and
``config.tie_word_embeddings`` is *always forced to True* for T5 (the original checkpoint flag is
only visible as ``not scale_decoder_outputs``). :attr:`CodebookModel.head_scale` is ``s``;
:attr:`CodebookModel.W_head` = ``s * W_U`` is the effective head, ``logits = z @ W_head.T``.
For all four study models (flan-t5-*, t5-v1_1-base, byt5-base) s = 1 and W_head = W_U.

Encoder layers
--------------
``layer`` indexes encoder states as follows (``n = n_enc_layers``):
    layer = ell in 0..n-1 : the input of encoder block ell (layer 0 = token embeddings,
                            layer ell = output of block ell-1);
    layer = n             : output of the last block, BEFORE the final RMS norm;
    layer = None          : H, the final (normed) encoder output (default everywhere).
:meth:`CodebookModel.encode_from` runs the remaining blocks + final norm, so any of these can be
the differentiation leaf (:meth:`CodebookModel.decode_from`).

Everything is differentiable with respect to the hidden states (no ``torch.no_grad`` on
encode/decode); model parameters have ``requires_grad=False``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from readout_geometry.models import default_device

__all__ = ["AttentionWeights", "CodebookModel", "load_t5", "from_config", "build_from_config",
           "default_device", "untie_lm_head"]


# --------------------------------------------------------------------------------------------
# attention weights


@dataclass
class AttentionWeights:
    """Raw weights of one T5 attention module (nn.Linear convention, no biases).

    ``q``, ``k``, ``v``: (n_heads * d_kv, d_model) — e.g. Q = X @ q.T.
    ``o``: (d_model, n_heads * d_kv).
    Head ``h`` uses rows ``h*d_kv:(h+1)*d_kv`` of q/k/v and the same columns of o (see :meth:`head`).
    T5 does not scale q.k by 1/sqrt(d_kv) (``scaling`` = 1.0) and adds a relative-position bias
    that is not part of these weights.
    """

    stack: str        # "encoder" | "decoder"
    kind: str         # "self" | "cross"
    layer: int
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    n_heads: int
    d_kv: int
    scaling: float = 1.0

    def head(self, h: int) -> dict[str, torch.Tensor]:
        """Per-head slices: ``W_Q``, ``W_K``, ``W_V`` (d_kv, d_model) and ``W_O`` (d_model, d_kv)."""
        if not 0 <= h < self.n_heads:
            raise IndexError(f"head {h} out of range 0..{self.n_heads - 1}")
        s = slice(h * self.d_kv, (h + 1) * self.d_kv)
        return {"W_Q": self.q[s], "W_K": self.k[s], "W_V": self.v[s], "W_O": self.o[:, s]}


# --------------------------------------------------------------------------------------------
# tying helpers


def _original_tie_flag(config) -> bool:
    """The checkpoint's ``tie_word_embeddings`` flag (transformers 5 stores it as scale_decoder_outputs)."""
    if hasattr(config, "scale_decoder_outputs"):
        return bool(config.scale_decoder_outputs)
    return bool(getattr(config, "tie_word_embeddings", True))


def untie_lm_head(model, std: float | None = None) -> None:
    """Give ``model.lm_head`` its own freshly initialised weight (HF's untied init: N(0, factor^2)).

    transformers 5.x ties ``lm_head`` to ``shared`` for every *config-built* T5, even when the
    config says ``tie_word_embeddings=False`` (only ``from_pretrained`` of a checkpoint with distinct
    tensors leaves them untied). Uses the global RNG; seed it beforehand.
    """
    W = model.lm_head.weight
    std = float(model.config.initializer_factor) if std is None else std
    new = torch.empty(W.shape, dtype=W.dtype, device=W.device).normal_(0.0, std)
    model.lm_head.weight = torch.nn.Parameter(new, requires_grad=W.requires_grad)
    tied = getattr(model, "all_tied_weights_keys", None)
    if isinstance(tied, dict):
        tied.pop("lm_head.weight", None)


# --------------------------------------------------------------------------------------------
# CodebookModel


class CodebookModel:
    """A T5ForConditionalGeneration with explicit encode / decode / head pieces.

    Attributes: ``model`` (HF module, eval, no param grads), ``tokenizer`` (or None), ``device``,
    ``dtype``, ``name``, ``random_init``, ``config``, ``d``, ``vocab_size`` (rows of the head),
    ``n_heads``, ``d_kv``, ``n_enc_layers``, ``n_dec_layers``, ``head_scale``, ``untied`` /
    ``untied_info``.
    """

    def __init__(self, model, tokenizer=None, name: str = "", random_init: bool = False,
                 require_untied: bool = False):
        model.requires_grad_(False)
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.name = name
        self.random_init = random_init
        self.config = model.config
        self.untied_info = self._untied_check()
        if require_untied and not self.untied:
            raise ValueError(f"{name or 'model'}: input embedding and lm_head are tied: {self.untied_info}")

    # basic metadata -------------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return self.model.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.lm_head.weight.dtype

    d = property(lambda self: int(self.config.d_model))
    vocab_size = property(lambda self: int(self.model.lm_head.weight.shape[0]))
    n_heads = property(lambda self: int(self.config.num_heads))
    d_kv = property(lambda self: int(self.config.d_kv))
    n_enc_layers = property(lambda self: len(self.model.encoder.block))
    n_dec_layers = property(lambda self: len(self.model.decoder.block))

    @property
    def head_scale(self) -> float:
        """s in logits = W_U (s z): d_model**-0.5 if HF rescales decoder outputs, else 1.0."""
        return self.d ** -0.5 if _original_tie_flag(self.config) else 1.0

    def _untied_check(self) -> dict:
        E = self.model.shared.weight
        W = self.model.lm_head.weight
        same_tensor = (W is E) or (W.data_ptr() == E.data_ptr())
        equal_values = (not same_tensor and W.shape == E.shape and torch.equal(W, E)) or same_tensor
        flag = _original_tie_flag(self.config)
        return {
            "config_tie_word_embeddings": bool(getattr(self.config, "tie_word_embeddings", None)),
            "checkpoint_tie_flag": flag,     # False for flan-t5 / t5-v1_1 / byt5
            "same_tensor": bool(same_tensor),
            "equal_values": bool(equal_values),
            "head_scale": self.head_scale,
            "untied": (not flag) and (not same_tensor) and (not equal_values),
        }

    @property
    def untied(self) -> bool:
        """True iff the checkpoint flag says untied AND E and W_U are distinct tensors with different values."""
        return bool(self.untied_info["untied"])

    # weights -------------------------------------------------------------------------------
    @property
    def E(self) -> torch.Tensor:
        """Input embedding matrix (V_in, d) (``model.shared``; also used by encoder and decoder)."""
        return self.model.shared.weight

    @property
    def W_U(self) -> torch.Tensor:
        """Raw output head ``lm_head.weight`` (V, d)."""
        return self.model.lm_head.weight

    @property
    def W_head(self) -> torch.Tensor:
        """Effective head ``head_scale * W_U`` (V, d): logits = z @ W_head.T. Rows are the w_u of spec 2.2."""
        s = self.head_scale
        return self.W_U if s == 1.0 else self.W_U * s

    def attention_weights(self, stack: str, kind: str, layer: int) -> AttentionWeights:
        """Weights of one attention module. ``stack`` "encoder"|"decoder", ``kind`` "self"|"cross"
        (cross only for the decoder), ``layer`` block index."""
        if stack not in ("encoder", "decoder"):
            raise ValueError(f"stack must be 'encoder' or 'decoder', got {stack!r}")
        if kind not in ("self", "cross") or (stack == "encoder" and kind == "cross"):
            raise ValueError(f"invalid kind {kind!r} for stack {stack!r}")
        blocks = getattr(self.model, stack).block
        blk = blocks[layer]
        att = blk.layer[0].SelfAttention if kind == "self" else blk.layer[1].EncDecAttention
        return AttentionWeights(stack, kind, layer, att.q.weight, att.k.weight, att.v.weight,
                                att.o.weight, int(att.n_heads), int(att.key_value_proj_dim),
                                float(getattr(att, "scaling", 1.0)))

    def all_attention_weights(self) -> list[AttentionWeights]:
        """Every attention module: encoder self, decoder self, decoder cross, each over layers."""
        out = [self.attention_weights("encoder", "self", i) for i in range(self.n_enc_layers)]
        out += [self.attention_weights("decoder", "self", i) for i in range(self.n_dec_layers)]
        out += [self.attention_weights("decoder", "cross", i) for i in range(self.n_dec_layers)]
        return out

    # inputs --------------------------------------------------------------------------------
    def tokenize(self, texts, max_length: int = 256) -> dict[str, torch.Tensor]:
        """Tokenize (padded, truncated) -> ``input_ids``, ``attention_mask`` on ``device``."""
        if self.tokenizer is None:
            raise ValueError("no tokenizer attached")
        if isinstance(texts, str):
            texts = [texts]
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                             return_tensors="pt")
        return {k: enc[k].to(self.device) for k in ("input_ids", "attention_mask")}

    def _ids(self, x):
        return None if x is None else x.to(self.device)

    def _mask(self, mask, B: int, L: int) -> torch.Tensor:
        if mask is None:
            return torch.ones(B, L, dtype=torch.long, device=self.device)
        return mask.to(self.device)

    # encoder ---------------------------------------------------------------------------------
    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """H (B, L, d): last encoder layer after the final norm (HF ``encoder(...).last_hidden_state``)."""
        input_ids = self._ids(input_ids)
        return self.model.encoder(input_ids=input_ids, attention_mask=self._ids(attention_mask)
                                  ).last_hidden_state

    def _enc_mask_bias(self, x: torch.Tensor, attention_mask):
        from transformers.masking_utils import create_bidirectional_mask

        enc = self.model.encoder
        B, L, _ = x.shape
        mask4 = create_bidirectional_mask(config=enc.config, inputs_embeds=x,
                                          attention_mask=self._ids(attention_mask))
        bias = enc.block[0].layer[0].SelfAttention.compute_bias(L, L, device=x.device).to(x.dtype)
        return mask4, bias

    def _run_blocks(self, x: torch.Tensor, start: int, attention_mask, collect: bool = False):
        mask4, bias = self._enc_mask_bias(x, attention_mask)
        states = [x] if collect else None
        for blk in self.model.encoder.block[start:]:
            x = blk(x, mask4, bias)[0]
            if collect:
                states.append(x)
        return x, states

    def encoder_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
                       ) -> list[torch.Tensor]:
        """All encoder states by ``layer`` index 0..n (see module docstring); list of (B, L, d).
        ``final_norm(states[n])`` == :meth:`encode`."""
        x = self.model.encoder.embed_tokens(self._ids(input_ids))   # dropout is identity in eval
        _, states = self._run_blocks(x, 0, attention_mask, collect=True)
        return states

    def encode_from(self, H_layer: torch.Tensor, layer: int | None,
                    attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run encoder blocks ``layer..n-1`` and the final norm on ``H_layer`` (B, L, d) -> H.
        ``layer=None`` returns ``H_layer`` unchanged (it already is H)."""
        if layer is None:
            return H_layer
        n = self.n_enc_layers
        if not 0 <= layer <= n:
            raise ValueError(f"layer must be in 0..{n} or None, got {layer}")
        x = H_layer
        if layer < n:
            x, _ = self._run_blocks(x, layer, attention_mask)
        return self.model.encoder.final_layer_norm(x)

    # decoder ---------------------------------------------------------------------------------
    def decode(self, H: torch.Tensor, attention_mask: torch.Tensor | None,
               decoder_input_ids: torch.Tensor) -> torch.Tensor:
        """z (B, T, d): final decoder states (input of the head) under teacher forcing.
        ``H`` (B, L, d) encoder output, ``attention_mask`` (B, L) source mask or None,
        ``decoder_input_ids`` (B, T) (starting with the decoder start token)."""
        dec = self.model.decoder
        out = dec(input_ids=self._ids(decoder_input_ids), encoder_hidden_states=H,
                  encoder_attention_mask=self._ids(attention_mask), use_cache=False)
        return out.last_hidden_state

    def decode_from(self, H_layer: torch.Tensor, layer: int | None, attention_mask: torch.Tensor | None,
                    decoder_input_ids: torch.Tensor) -> torch.Tensor:
        """z from encoder states at ``layer`` (see module docstring): decode(encode_from(...))."""
        return self.decode(self.encode_from(H_layer, layer, attention_mask), attention_mask,
                           decoder_input_ids)

    def logits(self, z: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (..., V); identical to the HF head (including the tied-case rescaling)."""
        s = self.head_scale
        return self.model.lm_head(z * s if s != 1.0 else z)

    @torch.no_grad()
    def hf_logits(self, input_ids, attention_mask, decoder_input_ids) -> torch.Tensor:
        """Reference logits from the unmodified HF forward, (B, T, V)."""
        return self.model(input_ids=self._ids(input_ids), attention_mask=self._ids(attention_mask),
                          decoder_input_ids=self._ids(decoder_input_ids), use_cache=False).logits

    # generation ------------------------------------------------------------------------------
    @property
    def decoder_start_token_id(self) -> int:
        return int(self.config.decoder_start_token_id)

    @property
    def eos_token_id(self) -> int | None:
        e = self.config.eos_token_id
        if isinstance(e, (list, tuple)):
            e = e[0]
        return None if e is None else int(e)

    @torch.no_grad()
    def greedy(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
               max_new_tokens: int = 32) -> torch.Tensor:
        """Greedy decoding (no cache tricks, deterministic). Returns (B, 1 + T) ids that START with the
        decoder start token; finished rows are padded with pad_token_id after EOS."""
        input_ids = self._ids(input_ids)
        B, L = input_ids.shape
        mask = self._mask(attention_mask, B, L)
        H = self.encode(input_ids, mask)
        pad = int(self.config.pad_token_id)
        eos = self.eos_token_id
        ids = torch.full((B, 1), self.decoder_start_token_id, dtype=torch.long, device=self.device)
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        for _ in range(max_new_tokens):
            z = self.decode(H, mask, ids)[:, -1]
            nxt = self.logits(z).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            ids = torch.cat([ids, nxt[:, None]], dim=1)
            if eos is not None:
                done = done | (nxt == eos)
                if bool(done.all()):
                    break
        return ids

    def teacher_forcing(self, out_ids: torch.Tensor, strip_after_eos: bool = True
                        ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split a single output (1, 1 + T) (start token first, e.g. from :meth:`greedy`) into
        ``decoder_input_ids`` (1, T) and ``targets`` (1, T): step t reads ids[:t+1] and predicts
        ids[t+1]. Tokens after the first EOS are dropped (the EOS-predicting step is kept)."""
        if out_ids.dim() != 2 or out_ids.shape[0] != 1:
            raise ValueError("teacher_forcing expects a single sequence of shape (1, 1+T)")
        ids = out_ids
        eos = self.eos_token_id
        if strip_after_eos and eos is not None:
            hits = (ids[0, 1:] == eos).nonzero()
            if hits.numel():
                ids = ids[:, : int(hits[0, 0]) + 2]
        return ids[:, :-1], ids[:, 1:]

    # dtype/device ----------------------------------------------------------------------------
    def to(self, device=None, dtype=None) -> "CodebookModel":
        """Move/cast in place (e.g. ``dtype=torch.float64`` on CPU for exact tests); returns self."""
        self.model.to(device=device, dtype=dtype)
        return self


# --------------------------------------------------------------------------------------------
# loaders


def _pick_device(device) -> torch.device:
    return torch.device(device) if device is not None else default_device()


def load_t5(name: str = "google/flan-t5-base", random_init: bool = False, seed: int = 0,
            device: str | torch.device | None = None, local_files_only: bool = False,
            require_untied: bool = False, dtype: torch.dtype = torch.float32,
            attn_implementation: str | None = "eager", load_tokenizer: bool = True) -> CodebookModel:
    """Load a T5ForConditionalGeneration as a :class:`CodebookModel` (eval, no param grads, fp32).

    ``device`` defaults to MPS if available, else CPU. ``random_init=True`` builds the
    architecture from the pretrained config with HF's initialiser under ``torch.manual_seed(seed)``
    (global RNG restored afterwards); if the checkpoint config is untied, ``lm_head`` gets its own
    weight (see :func:`untie_lm_head`), so the untied check holds for random models too.
    ``attn_implementation`` defaults to "eager" (simplest backward; vmap-friendly).
    ``require_untied=True`` raises ``ValueError`` if E and W_U are tied.
    """
    from transformers import AutoConfig, AutoTokenizer, T5ForConditionalGeneration
    from transformers.utils import logging as hf_logging

    dev = _pick_device(device)
    verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=local_files_only) if load_tokenizer else None
        kw = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
        if random_init:
            config = AutoConfig.from_pretrained(name, local_files_only=local_files_only, **kw)
            model = build_from_config(config, seed=seed, dtype=dtype)
        else:
            model = T5ForConditionalGeneration.from_pretrained(name, dtype=dtype,
                                                               local_files_only=local_files_only, **kw)
    finally:
        hf_logging.set_verbosity(verbosity)
    model.to(dev)
    return CodebookModel(model, tok, name=name, random_init=random_init, require_untied=require_untied)


def build_from_config(config, seed: int = 0, dtype: torch.dtype = torch.float32):
    """Random-init T5ForConditionalGeneration from ``config`` under ``seed`` (RNG state restored).
    Unties ``lm_head`` when the config's checkpoint flag says untied (see :func:`untie_lm_head`)."""
    from transformers import T5ForConditionalGeneration

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = T5ForConditionalGeneration(config).to(dtype)
        if not _original_tie_flag(config):
            untie_lm_head(model)
    model.requires_grad_(False)
    return model.eval()


def from_config(config, seed: int = 0, device: str | torch.device | None = "cpu",
                dtype: torch.dtype = torch.float32, require_untied: bool = False) -> CodebookModel:
    """:class:`CodebookModel` from a (tiny) ``T5Config`` with random weights, no tokenizer."""
    model = build_from_config(config, seed=seed, dtype=dtype).to(_pick_device(device))
    return CodebookModel(model, None, name="random-config", random_init=True,
                         require_untied=require_untied)


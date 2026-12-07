"""Model loading and the split MLM head  h -> u -> g -> logits  (spec section 2.1).

    u = W_t h + b_t,    g = LN(GELU(u)) = gamma * (x - mean(x)) / sqrt(var(x) + eps) + beta,  x = GELU(u),
    logits = W g + b,

with W (V, d) the (tied) output embedding. ``var`` is the biased variance (as in torch LayerNorm).

All head tensors are float32 on ``ReadoutModel.device``; the head math is factored into
:class:`HeadParams`, which can also be built by hand (tiny synthetic heads in the tests) or cast
to float64 (``HeadParams.to(dtype=torch.float64)``) for tight numerical checks.

Architecture support is via small adapters keyed by ``config.model_type`` (see ``_ADAPTERS``):
``bert`` (``model.cls.predictions``), ``roberta`` / ``xlm-roberta`` / ``camembert``
(``model.lm_head``), ``modernbert`` (``ModernBertForMaskedLM``: ``model.head`` + ``model.decoder``)
and ``modernbert-decoder`` (``ModernBertDecoderForCausalLM``: ``model.lm_head`` + ``model.decoder``).
Anything else raises ``NotImplementedError``. Missing biases (ModernBERT: ``dense`` and the head
LayerNorm have none) become zero tensors, which reproduces the HF head exactly.

Read offset
-----------
The "studied position" ``i`` is the token whose identity is predicted. Its prediction is read from
the hidden state at ``i + read_offset``: 0 for MLM encoders (BERT, RoBERTa, Ettin encoder), -1 for
causal LMs and for MNTP-trained bidirectional models (Ettin enc-from-dec), which predict token ``i``
at position ``i - 1``. The offset is an explicit per-model setting (:data:`READ_OFFSETS`, overridable
by argument), never inferred.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Callable

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------
# activations


_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

#: HF activation names (``transformers.activations.ACT2FN`` keys) that we can differentiate in closed form.
SUPPORTED_ACTIVATIONS = ("gelu", "gelu_new", "gelu_pytorch_tanh", "gelu_fast")


def _gelu_exact(u: torch.Tensor) -> torch.Tensor:
    return F.gelu(u)  # erf form, identical to HF "gelu" (GELUActivation -> nn.functional.gelu)


def _gelu_exact_grad(u: torch.Tensor) -> torch.Tensor:
    # d/du [u Phi(u)] = Phi(u) + u phi(u)
    cdf = 0.5 * (1.0 + torch.erf(u * _INV_SQRT_2))
    pdf = torch.exp(-0.5 * u * u) * _INV_SQRT_2PI
    return cdf + u * pdf


def _gelu_tanh(u: torch.Tensor) -> torch.Tensor:
    return F.gelu(u, approximate="tanh")


def _gelu_tanh_grad(u: torch.Tensor) -> torch.Tensor:
    # y = 0.5 u (1 + tanh(z)),  z = c (u + 0.044715 u^3)
    z = _SQRT_2_OVER_PI * (u + 0.044715 * u ** 3)
    t = torch.tanh(z)
    dz = _SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * u * u)
    return 0.5 * (1.0 + t) + 0.5 * u * (1.0 - t * t) * dz


_ACT_IMPL: dict[str, tuple[Callable, Callable]] = {
    "gelu": (_gelu_exact, _gelu_exact_grad),
    "gelu_new": (_gelu_tanh, _gelu_tanh_grad),
    "gelu_pytorch_tanh": (_gelu_tanh, _gelu_tanh_grad),
    "gelu_fast": (_gelu_tanh, _gelu_tanh_grad),
}


# --------------------------------------------------------------------------------------------
# head parameters and math


@dataclass
class HeadParams:
    """Parameters of a BERT-style MLM head, as plain tensors (no autograd).

    Shapes: ``W_t`` (d, d) in nn.Linear convention (u = h @ W_t.T + b_t), ``b_t`` (d,),
    ``gamma``, ``beta`` (d,), ``W`` (V, d), ``b`` (V,). ``ln_eps`` is a Python float and
    ``activation`` one of :data:`SUPPORTED_ACTIVATIONS`. All tensors share dtype and device.
    """

    W_t: torch.Tensor
    b_t: torch.Tensor
    gamma: torch.Tensor
    beta: torch.Tensor
    ln_eps: float
    W: torch.Tensor
    b: torch.Tensor
    activation: str = "gelu"

    def __post_init__(self):
        if self.activation not in _ACT_IMPL:
            raise NotImplementedError(
                f"activation {self.activation!r} not supported; supported: {SUPPORTED_ACTIVATIONS}"
            )

    @property
    def d(self) -> int:
        return self.W_t.shape[0]

    def to(self, device=None, dtype=None) -> "HeadParams":
        """Copy with all tensors moved/cast (e.g. ``dtype=torch.float64`` for exact checks)."""
        # cast on CPU so that float64 <-> MPS combinations never hit an MPS float64 tensor
        f = lambda t: t.cpu().to(dtype or t.dtype).to(t.device if device is None else device)  # noqa: E731
        return replace(self, W_t=f(self.W_t), b_t=f(self.b_t), gamma=f(self.gamma),
                       beta=f(self.beta), W=f(self.W), b=f(self.b))

    def act(self, u: torch.Tensor) -> torch.Tensor:
        """The head activation, exactly as HF applies it (elementwise; any shape)."""
        return _ACT_IMPL[self.activation][0](u)

    def gelu_grad(self, u: torch.Tensor) -> torch.Tensor:
        """Elementwise derivative of :meth:`act` at ``u`` (same shape/dtype as ``u``)."""
        return _ACT_IMPL[self.activation][1](u)

    def head_u(self, h: torch.Tensor) -> torch.Tensor:
        """u = W_t h + b_t. ``h`` (..., d) -> (..., d)."""
        return F.linear(h, self.W_t, self.b_t)

    def layer_norm(self, x: torch.Tensor) -> torch.Tensor:
        """LN over the last dim with biased variance and ``ln_eps`` inside the sqrt (torch semantics)."""
        return F.layer_norm(x, (x.shape[-1],), self.gamma, self.beta, self.ln_eps)

    def head_g(self, h: torch.Tensor) -> torch.Tensor:
        """g = LN(GELU(u(h))). ``h`` (..., d) -> (..., d)."""
        return self.layer_norm(self.act(self.head_u(h)))

    def logits_from_g(self, g: torch.Tensor) -> torch.Tensor:
        """logits = W g + b. ``g`` (..., d) -> (..., V)."""
        return F.linear(g, self.W, self.b)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Full head: ``h`` (..., d) -> logits (..., V)."""
        return self.logits_from_g(self.head_g(h))


# --------------------------------------------------------------------------------------------
# per-architecture adapters


@dataclass
class _HeadModules:
    base: torch.nn.Module          # encoder returning last_hidden_state (input of the MLM head)
    dense: torch.nn.Linear
    layer_norm: torch.nn.LayerNorm
    decoder: torch.nn.Linear
    extra_bias: torch.nn.Parameter | None
    activation: str


def _bert_adapter(model) -> _HeadModules:
    p = model.cls.predictions
    act = model.config.hidden_act
    if not isinstance(act, str):
        raise NotImplementedError(f"non-string hidden_act {act!r} not supported")
    return _HeadModules(model.bert, p.transform.dense, p.transform.LayerNorm, p.decoder,
                        getattr(p, "bias", None), act)


def _roberta_adapter(model) -> _HeadModules:
    # RobertaLMHead / XLMRobertaLMHead: dense -> gelu (exact erf, hard-coded) -> layer_norm -> decoder
    lm = model.lm_head
    return _HeadModules(model.base_model, lm.dense, lm.layer_norm, lm.decoder,
                        getattr(lm, "bias", None), "gelu")


def _modernbert_adapter(model) -> _HeadModules:
    # ModernBertPredictionHead / ModernBertDecoderPredictionHead: dense (bias optional) -> act ->
    # norm (LayerNorm, bias optional) -> model.decoder (tied to model.embeddings.tok_embeddings)
    head = model.head if hasattr(model, "head") else model.lm_head
    act = getattr(model.config, "classifier_activation", None) or model.config.hidden_activation
    if not isinstance(act, str):
        raise NotImplementedError(f"non-string classifier_activation {act!r} not supported")
    return _HeadModules(model.model, head.dense, head.norm, model.decoder, None, act)


_ADAPTERS: dict[str, Callable] = {
    "bert": _bert_adapter,
    "roberta": _roberta_adapter,
    "xlm-roberta": _roberta_adapter,
    "camembert": _roberta_adapter,
    "modernbert": _modernbert_adapter,
    "modernbert-decoder": _modernbert_adapter,
}

#: model types whose HF class is a causal LM (loaded with ``AutoModelForCausalLM``)
CAUSAL_MODEL_TYPES = ("modernbert-decoder",)

#: Explicit read offsets, matched (``re.fullmatch``) against the model name with any ``org/`` prefix
#: removed. First match wins. Names not listed fall back to :data:`DEFAULT_READ_OFFSET_BY_TYPE`.
READ_OFFSETS: tuple[tuple[str, int], ...] = (
    (r"ettin-encoder-\d+[mb]", 0),          # MLM: mask x_i, read at i
    (r"ettin-enc-from-dec-\d+[mb]", -1),    # bidirectional, MNTP: mask x_i, read at i - 1
    (r"ettin-decoder-\d+[mb]", -1),         # causal LM: read at i - 1
    (r"ettin-dec-from-enc-\d+[mb]", -1),    # causal LM: read at i - 1
)

#: Fallback by ``config.model_type`` for names not in :data:`READ_OFFSETS`. ModernBERT types are
#: deliberately absent: their training objective (MLM, MNTP, CLM) is not visible from the config.
DEFAULT_READ_OFFSET_BY_TYPE = {"bert": 0, "roberta": 0, "xlm-roberta": 0, "camembert": 0}


def read_offset_for(name: str, model_type: str | None = None) -> int:
    """The read offset of model ``name`` (see module docstring). Raises ``ValueError`` if it is not
    listed in :data:`READ_OFFSETS` and its ``model_type`` has no default."""
    base = name.rstrip("/").split("/")[-1]
    for pat, off in READ_OFFSETS:
        if re.fullmatch(pat, base):
            return off
    if model_type in DEFAULT_READ_OFFSET_BY_TYPE:
        return DEFAULT_READ_OFFSET_BY_TYPE[model_type]
    raise ValueError(f"no read offset known for model {name!r} (model_type {model_type!r}); "
                     "pass read_offset explicitly")


def _extract_head(model) -> tuple[torch.nn.Module, HeadParams]:
    mt = model.config.model_type
    if mt not in _ADAPTERS:
        raise NotImplementedError(
            f"no MLM-head adapter for model_type {mt!r}; supported: {sorted(_ADAPTERS)}"
        )
    hm = _ADAPTERS[mt](model)
    if not isinstance(hm.layer_norm, torch.nn.LayerNorm) or hm.layer_norm.weight is None:
        raise NotImplementedError("head LayerNorm must be an affine torch.nn.LayerNorm")
    bias = hm.decoder.bias if hm.decoder.bias is not None else hm.extra_bias
    if bias is None:
        bias = torch.zeros(hm.decoder.weight.shape[0])
    f = lambda t: t.detach().to(torch.float32)  # noqa: E731
    d = hm.dense.weight.shape[0]
    zero = lambda t: f(t) if t is not None else torch.zeros(d, dtype=torch.float32)  # noqa: E731
    head = HeadParams(
        W_t=f(hm.dense.weight), b_t=zero(hm.dense.bias), gamma=f(hm.layer_norm.weight),
        beta=zero(hm.layer_norm.bias), ln_eps=float(hm.layer_norm.eps),
        W=f(hm.decoder.weight), b=f(bias), activation=hm.activation,
    )
    return hm.base, head


# --------------------------------------------------------------------------------------------
# ReadoutModel


def default_device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


class ReadoutModel:
    """A HF masked LM with its head split into explicit tensors.

    Attributes: ``tokenizer``, ``model`` (HF module, eval mode, fp32), ``device``, ``d`` (hidden
    size), ``vocab_size`` (rows of W), ``head`` (:class:`HeadParams`, fp32 on ``device``), and
    the head tensors ``W`` (V, d), ``b`` (V,), ``W_t`` (d, d), ``b_t`` (d,), ``gamma``, ``beta``
    (d,), ``ln_eps`` (float), ``activation`` (str), ``name``, ``random_init`` (bool),
    ``read_offset`` (0 or -1: the prediction of token i is read at i + read_offset) and ``causal``
    (bool: causal attention, so only the ``next`` condition exists).

    All methods are inference-only (``torch.no_grad``) and accept tensors on any device; inputs
    are moved to ``device``, outputs are float32 on ``device``.
    """

    def __init__(self, model, tokenizer, device, name: str = "", random_init: bool = False,
                 read_offset: int | None = None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.name = name
        self.random_init = random_init
        self.base, head = _extract_head(model)
        mt = model.config.model_type
        self.causal = mt in CAUSAL_MODEL_TYPES
        self.read_offset = read_offset_for(name, mt) if read_offset is None else int(read_offset)
        if self.read_offset not in (0, -1):
            raise ValueError(f"read_offset must be 0 or -1, got {self.read_offset}")
        if self.causal and self.read_offset != -1:
            raise ValueError("a causal LM must have read_offset -1")
        self.head = head.to(device=self.device)

    # convenient views ---------------------------------------------------------------------
    W = property(lambda self: self.head.W)
    b = property(lambda self: self.head.b)
    W_t = property(lambda self: self.head.W_t)
    b_t = property(lambda self: self.head.b_t)
    gamma = property(lambda self: self.head.gamma)
    beta = property(lambda self: self.head.beta)
    ln_eps = property(lambda self: self.head.ln_eps)
    activation = property(lambda self: self.head.activation)
    d = property(lambda self: self.head.d)
    vocab_size = property(lambda self: self.head.W.shape[0])

    # encoder ------------------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, texts: list[str], max_length: int = 128, **kw) -> dict[str, torch.Tensor]:
        """Tokenize ``texts`` (padded, truncated) and return ``input_ids``/``attention_mask`` on device."""
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                             return_tensors="pt", **kw)
        return {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}

    @torch.no_grad()
    def hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Last-layer hidden states, i.e. exactly the MLM head input.

        ``input_ids`` (B, L) int64, ``attention_mask`` (B, L) or None -> h (B, L, d) float32 on ``device``.
        """
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        kw = {"use_cache": False} if self.causal else {}
        out = self.base(input_ids=input_ids, attention_mask=attention_mask, **kw)
        return out[0].to(torch.float32)

    @torch.no_grad()
    def hf_logits(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Reference logits from the unmodified HF forward pass, (B, L, V) float32."""
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        kw = {"use_cache": False} if self.causal else {}
        return self.model(input_ids=input_ids, attention_mask=attention_mask, **kw).logits.to(torch.float32)

    # head -------------------------------------------------------------------------------
    def _in(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def head_u(self, h: torch.Tensor) -> torch.Tensor:
        """u = W_t h + b_t; (..., d) -> (..., d) float32."""
        return self.head.head_u(self._in(h))

    @torch.no_grad()
    def head_g(self, h: torch.Tensor) -> torch.Tensor:
        """g = LN(GELU(u)); (..., d) -> (..., d) float32."""
        return self.head.head_g(self._in(h))

    @torch.no_grad()
    def logits_from_g(self, g: torch.Tensor) -> torch.Tensor:
        """W g + b; (..., d) -> (..., V) float32."""
        return self.head.logits_from_g(self._in(g))

    @torch.no_grad()
    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Full head; (..., d) -> (..., V) float32. Equal to the HF head output."""
        return self.head.logits(self._in(h))

    def act(self, u: torch.Tensor) -> torch.Tensor:
        """The head activation (exact-erf GELU for BERT/RoBERTa)."""
        return self.head.act(u)

    def gelu_grad(self, u: torch.Tensor) -> torch.Tensor:
        """Elementwise derivative of the head activation at ``u`` (same shape/dtype/device as ``u``)."""
        return self.head.gelu_grad(u)


def load_mlm(name: str = "bert-base-uncased", random_init: bool = False, seed: int = 0,
             device: str | torch.device | None = None, local_files_only: bool = False,
             read_offset: int | None = None) -> ReadoutModel:
    """Load a masked or causal LM and split its head.

    The HF class is ``AutoModelForCausalLM`` for :data:`CAUSAL_MODEL_TYPES` and
    ``AutoModelForMaskedLM`` otherwise. ``read_offset`` overrides :func:`read_offset_for`.

    ``random_init=True`` builds the same architecture from the pretrained config with fresh
    weights from HF's own initialiser under ``torch.manual_seed(seed)`` (global RNG state is
    restored afterwards); input/output embeddings are tied exactly as HF ties them
    (``config.tie_word_embeddings``). The pretrained tokenizer is reused. The model is in eval
    mode, fp32, on ``device`` (default: MPS if available, else CPU); no gradients are tracked.
    Raises ``NotImplementedError`` for architectures without a head adapter.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer
    from transformers.utils import logging as hf_logging

    device = torch.device(device) if device is not None else default_device()
    verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=local_files_only)
        config = AutoConfig.from_pretrained(name, local_files_only=local_files_only)
        if config.model_type not in _ADAPTERS:
            raise NotImplementedError(
                f"no MLM-head adapter for model_type {config.model_type!r}; supported: {sorted(_ADAPTERS)}"
            )
        auto = AutoModelForCausalLM if config.model_type in CAUSAL_MODEL_TYPES else AutoModelForMaskedLM
        if random_init:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                model = auto.from_config(config, dtype=torch.float32)
        else:
            model = auto.from_pretrained(name, dtype=torch.float32, local_files_only=local_files_only)
    finally:
        hf_logging.set_verbosity(verbosity)
    model.requires_grad_(False)
    model.to(device).eval()
    return ReadoutModel(model, tok, device, name=name, random_init=random_init, read_offset=read_offset)


load_model = load_mlm

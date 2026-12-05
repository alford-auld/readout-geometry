"""Phase-Space Encoder model (spec §4-§6, §8). MLX, fp32.

All Gaussian algebra lives in ops.py; this file only builds parameters, attention and the
read-outs around it. Conventions:
    ids       (B, L) int32
    pad_mask  (B, L) bool, True = real token (same as data.py / baselines)
    State     fields (B, L, n)

Interpretation choices that are not fixed by the spec are marked "[interp]".
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from . import ops
from .config import MASK_ID, N_SPECIAL, ModelConfig
from .state import State, violations

NEG = -1e9                 # log-prob given to special tokens: exp(NEG - lse) == 0 in fp32
EMB_INIT_STD = 1.0         # [interp] E_U ~ N(0, EMB_INIT_STD^2): K a = O(1) for K ~ N(0, 1/n)
SIGMA_M_INIT = 0.5         # [interp] initial POVM measurement resolution
MASK_NU_FACTOR = 10.0      # nu_mask ~ 10 * hbar/2 at init
SCORE_VAR_EPS = 1e-6       # [interp] floor on projection variances in the v1/v2 scores


def _inv_softplus(y: float) -> float:
    return y + math.log(-math.expm1(-y))


def _masked_mean(x: mx.array, m: mx.array) -> mx.array:
    """Mean of x (B, L, ...) over real positions m (B, L) and all trailing axes."""
    w = m.astype(x.dtype).reshape(m.shape + (1,) * (x.ndim - m.ndim))
    cnt = mx.maximum(mx.sum(w) * (x.size // m.size), 1.0)
    return mx.sum(x * w) / cnt


def real_violations(state: State, pad_mask: mx.array, hbar) -> mx.array:
    """state.violations counted over real positions only (pads replaced by a safe state)."""
    m = pad_mask[..., None]
    safe = State(state.a, state.b, mx.where(m, state.sa, hbar), mx.where(m, state.c, 0.0),
                 mx.where(m, state.sb, hbar))
    return violations(safe, hbar)


def rademacher_probes(key, n_probes: int, B: int, L: int, L_max: int, n: int) -> mx.array:
    """Rademacher probes (P, B, L, n). Drawn at length max(L, L_max) and sliced, so the probe of
    a real position does not depend on how many pad columns follow it."""
    Lg = max(L, L_max)
    bern = mx.random.bernoulli(0.5, (n_probes, B, Lg, n), key=key)
    return mx.where(bern, 1.0, -1.0).astype(mx.float32)[:, :, :L]


def gaussian_log_probs(mu: mx.array, var: mx.array, E: mx.array) -> mx.array:
    """log p(v) proportional to -1/2 sum_j (mu_j - E_vj)^2 / var_j, normalized over v >= N_SPECIAL.

    Evaluated as one matmul of [mu/var, -1/(2 var)] against [E; E**2] (the linear and quadratic
    terms; the mu^2/var term is constant in v and cancels). Specials get log-prob NEG (p = 0).
    """
    w = 1.0 / var
    lhs = mx.concatenate([mu * w, -0.5 * w], axis=-1)            # (..., 2n)
    rhs = mx.concatenate([E, E * E], axis=-1)                    # (V, 2n)
    logits = lhs @ rhs.T                                          # (..., V)
    special = mx.arange(E.shape[0]) < N_SPECIAL
    logits = mx.where(special, NEG, logits)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# §4 Embedding
# ---------------------------------------------------------------------------

class Embedding(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        V, n = cfg.vocab_size, cfg.n_modes
        self.rho_min = cfg.rho_min
        self.E_U = mx.random.normal((V, n)) * EMB_INIT_STD
        self.P = mx.zeros((V, n))
        self.log_hbar = mx.array(float(cfg.log_hbar_init))
        self.a_mask = mx.zeros((n,))
        # nu_mask = hbar/2 * (1 + softplus(raw)) >= hbar/2: thermal, valid by construction
        self.nu_mask_raw = mx.full((n,), _inv_softplus(MASK_NU_FACTOR - 1.0))
        if not cfg.learn_hbar:
            self.freeze(keys=["log_hbar"], strict=True)

    @property
    def hbar(self) -> mx.array:
        return mx.exp(self.log_hbar)

    def __call__(self, ids: mx.array) -> State:
        hbar = self.hbar
        h2 = hbar / 2.0
        a = self.E_U[ids]
        rho = self.rho_min + nn.softplus(self.P[ids])
        sa = h2 * mx.exp(-2.0 * rho)
        sb = h2 * mx.exp(2.0 * rho)
        is_mask = (ids == MASK_ID)[..., None]
        nu = h2 * (1.0 + nn.softplus(self.nu_mask_raw))
        a = mx.where(is_mask, self.a_mask, a)
        sa = mx.where(is_mask, nu, sa)
        sb = mx.where(is_mask, nu, sb)
        zeros = mx.zeros_like(a)
        return State(a, zeros, sa, zeros, sb)


# ---------------------------------------------------------------------------
# §5.1 Block A
# ---------------------------------------------------------------------------

def rope_tables(L: int, dim: int, base: float = 10000.0):
    half = dim // 2
    inv_freq = base ** (-mx.arange(half, dtype=mx.float32) / half)
    ang = mx.arange(L, dtype=mx.float32)[:, None] * inv_freq[None, :]
    return mx.cos(ang), mx.sin(ang)                               # (L, dim/2)


def rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Half-split RoPE on the last axis of x (..., L, dim)."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def rope_var(v: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """[interp] Diagonal variances through the RoPE rotation (squared cos/sin, as in mix)."""
    h = v.shape[-1] // 2
    v1, v2 = v[..., :h], v[..., h:]
    c2, s2 = cos * cos, sin * sin
    return mx.concatenate([c2 * v1 + s2 * v2, s2 * v1 + c2 * v2], axis=-1)


def score_v1_direct(q, k, sk):
    """Direct (O(L^2 n_h)) v1 formula from the spec; for tests. Shapes (..., L, n_h)."""
    diff = q[..., :, None, :] - k[..., None, :, :]
    return -0.5 * mx.sum(diff * diff / sk[..., None, :, :], axis=-1) \
        - 0.5 * mx.sum(mx.log(sk), axis=-1)[..., None, :]


def score_v1(q, k, sk):
    """v1 as separable matmuls: -1/2 [q^2 @ (1/sk)^T - 2 q @ (k/sk)^T + sum(k^2/sk + log sk)]."""
    isk = 1.0 / sk
    kt = mx.swapaxes
    key_term = mx.sum(k * k * isk + mx.log(sk), axis=-1)          # (..., L)
    return -0.5 * ((q * q) @ kt(isk, -1, -2) - 2.0 * (q @ kt(k * isk, -1, -2))
                   + key_term[..., None, :])


def score_v2(q, k, sq, sk):
    s = sq[..., :, None, :] + sk[..., None, :, :]
    diff = q[..., :, None, :] - k[..., None, :, :]
    return -0.5 * mx.sum(diff * diff / s + mx.log(s), axis=-1)


def attention_allowed(pad_mask: mx.array, attn_window: int | None) -> mx.array:
    """(B, 1, L, L) bool: key j real (and |i - j| <= window); i == j always allowed."""
    L = pad_mask.shape[1]
    idx = mx.arange(L)
    eye = idx[:, None] == idx[None, :]
    allowed = pad_mask[:, None, None, :]
    if attn_window is not None:
        allowed = allowed & (mx.abs(idx[:, None] - idx[None, :]) <= attn_window)
    return allowed | eye


class BlockA(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        n, H, nh = cfg.n_modes, cfg.n_heads, cfg.head_dim
        assert n % H == 0 and nh % 2 == 0
        self.n, self.H, self.nh, self.score = n, H, nh, cfg.score
        self.zero_c = cfg.zero_c
        self.W_q = nn.Linear(2 * n, H * nh, bias=False)
        self.W_k = nn.Linear(2 * n, H * nh, bias=False)
        self.W_v = nn.Linear(2 * n, n, bias=False)
        self.g = mx.zeros((n,))                                    # Lambda gain softplus(g)

    def _heads(self, x, B, L):
        return x.reshape(B, L, self.H, self.nh).transpose(0, 2, 1, 3)

    def _modes(self, x, B, L):                                     # (B, L, n) -> (B, H, L, n/H)
        return x.reshape(B, L, self.H, self.n // self.H).transpose(0, 2, 1, 3)

    def attention(self, state: State, pad_mask, attn_window=None):
        a, b, sa, c, sb = state
        B, L, _ = a.shape
        mu = mx.concatenate([a, b], axis=-1)
        cos, sin = rope_tables(L, self.nh)
        q = rope(self._heads(self.W_q(mu), B, L), cos, sin)
        k = rope(self._heads(self.W_k(mu), B, L), cos, sin)
        if self.score == "v0":
            scores = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.nh)
        else:
            sdiag = mx.concatenate([sa, sb], axis=-1)
            sk = rope_var(self._heads(sdiag @ (self.W_k.weight ** 2).T, B, L), cos, sin)
            sk = sk + SCORE_VAR_EPS
            if self.score == "v1":
                scores = score_v1(q, k, sk)
            elif self.score == "v2":
                sq = rope_var(self._heads(sdiag @ (self.W_q.weight ** 2).T, B, L), cos, sin)
                scores = score_v2(q, k, sq + SCORE_VAR_EPS, sk)
            else:
                raise ValueError(f"unknown score {self.score!r}")
        allowed = attention_allowed(pad_mask, attn_window)
        scores = mx.where(allowed, scores, -mx.inf)
        return mx.softmax(scores, axis=-1, precise=True)          # (B, H, L, L)

    def __call__(self, state: State, pad_mask, hbar, attn_window=None):
        a, b, sa, c, sb = state
        B, L, n = a.shape
        alpha = self.attention(state, pad_mask, attn_window)
        Lam = nn.softplus(self.g) / sb                             # (B, L, n)
        v = self.W_v(mx.concatenate([a, b], axis=-1))
        lam = alpha @ self._modes(Lam, B, L)                       # (B, H, L, n/H)
        num = alpha @ self._modes(Lam * v, B, L)
        back = lambda x: x.transpose(0, 2, 1, 3).reshape(B, L, n)
        lam, beta = back(lam), back(num / lam)
        new = ops.kalman_measure(state, lam, beta, hbar)
        if self.zero_c:
            new = ops.zero_correlation(new)
        return new, mx.concatenate([beta, mx.log(lam)], axis=-1)


# ---------------------------------------------------------------------------
# §5.2 Block B
# ---------------------------------------------------------------------------

class FiLM(nn.Module):
    """[gamma, beta] = [gamma0, beta0] + U GELU(W ctx); gamma clipped to +-gamma_max."""

    def __init__(self, ctx_dim: int, rank: int, width: int, gamma_max: float, gamma_init: float = 0.0):
        super().__init__()
        self.width, self.gamma_max = width, gamma_max
        self.gamma0 = gamma_init * mx.random.normal((width,)) if gamma_init else mx.zeros((width,))
        self.beta0 = mx.zeros((width,))
        self.W = nn.Linear(ctx_dim, rank)
        self.U = nn.Linear(rank, 2 * width, bias=False)
        self.U.weight = mx.zeros_like(self.U.weight)

    def __call__(self, ctx):
        d = self.U(nn.gelu(self.W(ctx)))
        gamma = mx.clip(self.gamma0 + d[..., :self.width], -self.gamma_max, self.gamma_max)
        return gamma, self.beta0 + d[..., self.width:]


class BlockB(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        n, m, rF = cfg.n_modes, cfg.hidden, cfg.film_rank
        self.shear, self.zero_c, self.r_max = cfg.shear, cfg.zero_c, cfg.r_max
        self.n_anc = cfg.n_ancilla
        self.A1 = mx.zeros((n, n))                                 # Cayley skew params
        self.W_r = nn.Linear(2 * n, n)
        self.W_r.weight = mx.zeros_like(self.W_r.weight)          # r = 0 exactly at init
        self.W_r.bias = mx.zeros_like(self.W_r.bias)
        if cfg.shear == "wide":
            self.A2 = mx.zeros((n, n))
            self.K_kick = mx.random.normal((m, n)) / math.sqrt(n)
            self.K_drift = mx.random.normal((m, n)) / math.sqrt(n)
            self.film_kick = FiLM(2 * n, rF, m, cfg.gamma_max, cfg.gamma_init)
            self.film_drift = FiLM(2 * n, rF, m, cfg.gamma_max, cfg.gamma_init)
        elif cfg.shear == "mode":
            self.A2 = mx.zeros((n, n))
            self.k_kick = mx.ones((n,))                            # [interp] per-mode k init 1
            self.k_drift = mx.ones((n,))
            self.film_kick = FiLM(2 * n, rF, n, cfg.gamma_max, cfg.gamma_init)
            self.film_drift = FiLM(2 * n, rF, n, cfg.gamma_max, cfg.gamma_init)
        elif cfg.shear == "ancilla":
            w = n + cfg.n_ancilla
            self.A_anc = mx.zeros((w, w))
            self.k_kick = mx.ones((w,))
            self.k_drift = mx.ones((w,))
            self.film_kick = FiLM(2 * n, rF, w, cfg.gamma_max, cfg.gamma_init)
            self.film_drift = FiLM(2 * n, rF, w, cfg.gamma_max, cfg.gamma_init)
        else:
            raise ValueError(f"unknown shear {cfg.shear!r}")
        # Phase rotation (a, b) -> R(theta)(a, b), last op of the block. Parameters exist only
        # when enabled, so phase_rot="none" keeps the parameter tree (and checkpoints) unchanged.
        self.phase_rot = cfg.phase_rot
        if cfg.phase_rot in ("mode", "ctx"):
            self.theta0 = mx.zeros((n,))                            # identity at init
        if cfg.phase_rot == "ctx":
            self.W_theta = nn.Linear(2 * n, n)
            self.W_theta.weight = mx.zeros_like(self.W_theta.weight)
            self.W_theta.bias = mx.zeros_like(self.W_theta.bias)
        elif cfg.phase_rot not in ("none", "mode"):
            raise ValueError(f"unknown phase_rot {cfg.phase_rot!r}")

    def _z(self, s: State) -> State:
        return ops.zero_correlation(s) if self.zero_c else s

    def squeeze_r(self, ctx):
        return self.r_max * mx.tanh(self.W_r(ctx))

    def rot_theta(self, ctx):
        """Rotation angles (..., n) (unbounded: the rotation is periodic), or None if off."""
        if self.phase_rot == "mode":
            return self.theta0
        if self.phase_rot == "ctx":
            return self.theta0 + self.W_theta(ctx)
        return None

    def _rotate(self, s: State, ctx) -> State:
        if self.phase_rot == "none":
            return s
        return self._z(ops.rotate(s, self.rot_theta(ctx)))

    def __call__(self, state: State, ctx, hbar, cov_mode="hutchinson", n_probes=2,
                 probes=(None, None)):
        z = self._z
        r = self.squeeze_r(ctx)
        s = z(ops.mix(state, ops.cayley(self.A1)))
        s = z(ops.squeeze(s, r))
        if self.shear == "ancilla":
            gk, bk = self.film_kick(ctx)
            gd, bd = self.film_drift(ctx)
            s = ops.ancilla_block(s, ops.cayley(self.A_anc), (self.k_kick, gk, bk),
                                  (self.k_drift, gd, bd), self.n_anc, hbar)
            return self._rotate(z(s), ctx), r
        gk, bk = self.film_kick(ctx)
        if self.shear == "wide":
            s = z(ops.wide_kick(s, self.K_kick, gk, bk, cov_mode, n_probes, probes=probes[0]))
        else:
            s = z(ops.mode_kick(s, self.k_kick, gk, bk))
        s = z(ops.mix(s, ops.cayley(self.A2)))
        gd, bd = self.film_drift(ctx)
        if self.shear == "wide":
            s = z(ops.wide_drift(s, self.K_drift, gd, bd, cov_mode, n_probes, probes=probes[1]))
        else:
            s = z(ops.mode_drift(s, self.k_drift, gd, bd))
        return self._rotate(s, ctx), r


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    def __init__(self, cfg: ModelConfig, checkpoint: bool = False):
        super().__init__()
        self.cfg = cfg
        self.checkpoint = checkpoint
        self.embedding = Embedding(cfg)
        self.blocks_a = [BlockA(cfg) for _ in range(cfg.n_blocks)]
        self.blocks_b = [BlockB(cfg) for _ in range(cfg.n_blocks)]

    @property
    def hbar(self):
        return self.embedding.hbar

    def __call__(self, ids, pad_mask, attn_window=None, cov_mode=None, n_probes=None,
                 key=None, return_aux=False):
        cfg = self.cfg
        cov_mode = cov_mode or cfg.cov_mode
        n_probes = n_probes or cfg.n_probes
        if cov_mode not in ops.COV_MODES:
            raise ValueError(f"unknown cov_mode {cov_mode!r}")
        pad_mask = pad_mask.astype(mx.bool_)
        B, L = ids.shape
        hbar = self.hbar
        state = self.embedding(ids)
        need_probes = cov_mode == "hutchinson" and cfg.shear == "wide"
        if need_probes:
            # Explicit key -> reproducible. key=None falls back to MLX's global RNG.
            keys = mx.random.split(key, 2 * cfg.n_blocks) if key is not None \
                else [None] * (2 * cfg.n_blocks)
        aux = {"violations_embed": real_violations(state, pad_mask, hbar)} if return_aux else None
        rot = cfg.phase_rot != "none"
        names = ("viol_A", "lam", "abs_r") + (("abs_theta",) if rot else ())
        stats = {k: [] for k in names + ("viol_B", "sa", "sb", "abs_c", "max_log_ratio")}

        def layer(i, probes, hbar, *fields):
            st, ctx = self.blocks_a[i](State(*fields), pad_mask, hbar, attn_window)
            extra = ()
            if return_aux:
                blk = self.blocks_b[i]
                vals = [real_violations(st, pad_mask, hbar).astype(mx.float32),
                        _masked_mean(mx.exp(ctx[..., cfg.n_modes:]), pad_mask),
                        _masked_mean(mx.abs(blk.squeeze_r(ctx)), pad_mask)]
                if rot:
                    th = mx.broadcast_to(blk.rot_theta(ctx), ctx.shape[:-1] + (cfg.n_modes,))
                    vals.append(_masked_mean(mx.abs(th), pad_mask))
                extra = (mx.stack(vals),)
            st, _ = self.blocks_b[i](st, ctx, hbar, cov_mode, n_probes, probes)
            return tuple(st) + extra

        for i in range(cfg.n_blocks):
            probes = (None, None)
            if need_probes:
                probes = tuple(rademacher_probes(keys[2 * i + j], n_probes, B, L, cfg.max_len,
                                                 cfg.n_modes) for j in (0, 1))
            fn = lambda h, *f, i=i, p=probes: layer(i, p, h, *f)
            if self.checkpoint:
                # Recompute the block in the backward pass (B is invertible and cheap; only the
                # block inputs are stored). Cuts activation memory roughly by n_blocks.
                fn = nn.utils.checkpoint(self, fn)
            out = fn(hbar, *state)
            state = State(*out[:5])
            if return_aux:
                for k, v in zip(names, out[5]):
                    stats[k].append(v)
                m = pad_mask
                stats["viol_B"].append(real_violations(state, m, hbar))
                stats["sa"].append(_masked_mean(state.sa, m))
                stats["sb"].append(_masked_mean(state.sb, m))
                stats["abs_c"].append(_masked_mean(mx.abs(state.c), m))
                lr = mx.abs(mx.log(state.sa) - mx.log(state.sb))
                stats["max_log_ratio"].append(mx.max(mx.where(m[..., None], lr, 0.0)))
        if not return_aux:
            return state
        aux.update({k: mx.stack(v) for k, v in stats.items()})
        aux["viol_A"] = aux["viol_A"].astype(mx.int32)
        aux["violations"] = aux["viol_A"] + aux["viol_B"]          # per block
        aux["hbar"] = hbar
        return state, aux


# ---------------------------------------------------------------------------
# §6 Outputs
# ---------------------------------------------------------------------------

class POVMDecoder(nn.Module):
    """log p(v | i) = -1/2 sum_j (a_j - E_vj)^2 / (sa_j + sigma_m^2) - log Z_i (§6.1)."""

    def __init__(self):
        super().__init__()
        self.log_sigma_m = mx.array(math.log(SIGMA_M_INIT))

    def __call__(self, a, sa, E_U):
        sm2 = mx.exp(2.0 * self.log_sigma_m)
        return gaussian_log_probs(a, sa + sm2, E_U)


def log_kernel(mu1, S1, mu2, S2):
    """log N(mu1_i; mu2_j, S1_i + S2_j) for all pairs, diagonal covariances. (B1, B2)."""
    S = S1[:, None, :] + S2[None, :, :]
    d = mu1[:, None, :] - mu2[None, :, :]
    return -0.5 * mx.sum(d * d / S + mx.log(S) + math.log(2 * math.pi), axis=-1)


class SentenceHead(nn.Module):
    """Sigma_K = tau (sum_i Lambda_i)^-1, mu_K = (sum Lambda)^-1 sum Lambda_i b_i (§6.2)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.g_s = mx.zeros((cfg.n_modes,))
        self.log_tau = mx.array(float(cfg.log_tau_init))

    def __call__(self, state: State, pad_mask):
        m = pad_mask.astype(state.b.dtype)[..., None]
        Lam = nn.softplus(self.g_s) / state.sb * m
        S = mx.sum(Lam, axis=1)
        mu = mx.sum(Lam * state.b, axis=1) / S
        return mu, mx.exp(self.log_tau) / S

    log_kernel = staticmethod(log_kernel)


class RecDecoder(nn.Module):
    """L_rec readout: z (B, n) + learned positions -> 2-layer MLP -> (B, L, n) -> Gaussian
    readout against E_U with a learnable isotropic variance (specials excluded)."""

    def __init__(self, cfg: ModelConfig, hidden: int | None = None):
        super().__init__()
        n = cfg.n_modes
        hidden = hidden or 2 * n
        self.pos = mx.random.normal((cfg.max_len, n)) * 0.02
        self.l1 = nn.Linear(2 * n, hidden)
        self.l2 = nn.Linear(hidden, n)
        self.log_var = mx.array(0.0)

    def __call__(self, z, L: int, E_U):
        B, n = z.shape
        x = mx.concatenate([mx.broadcast_to(z[:, None, :], (B, L, n)),
                            mx.broadcast_to(self.pos[None, :L], (B, L, n))], axis=-1)
        out = self.l2(nn.gelu(self.l1(x)))
        var = mx.broadcast_to(mx.exp(self.log_var), out.shape)
        return gaussian_log_probs(out, var, E_U)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class PhaseSpaceEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None, checkpoint: bool = False):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.encoder = Encoder(self.cfg, checkpoint=checkpoint)
        self.decoder = POVMDecoder()
        self.sentence_head = SentenceHead(self.cfg)
        self.rec_decoder = RecDecoder(self.cfg)

    @property
    def E_U(self):
        return self.encoder.embedding.E_U

    @property
    def hbar(self):
        return self.encoder.hbar

    def forward(self, ids, pad_mask, attn_window=None, cov_mode=None, n_probes=None, key=None):
        """-> (final State, aux dict of per-block violation counts and statistics)."""
        return self.encoder(ids, pad_mask, attn_window, cov_mode, n_probes, key, return_aux=True)

    def encode(self, ids, pad_mask, attn_window=None, cov_mode=None, n_probes=None, key=None):
        """-> final State (no aux)."""
        return self.encoder(ids, pad_mask, attn_window, cov_mode, n_probes, key)

    def log_probs(self, state: State):
        """(B, L, V) POVM log-probabilities from a state."""
        return self.decoder(state.a, state.sa, self.E_U)

    def log_probs_at(self, state: State, flat_idx: mx.array):
        """(N, V) POVM log-probabilities at flat positions flat_idx (N,) into B*L. Evaluating the
        readout only at loss positions avoids materializing the (B, L, V) tensor."""
        n = state.a.shape[-1]
        a = state.a.reshape(-1, n)[flat_idx]
        sa = state.sa.reshape(-1, n)[flat_idx]
        return self.decoder(a, sa, self.E_U)

    def token_logits(self, ids, pad_mask, attn_window=None, cov_mode=None, n_probes=None,
                     key=None):
        return self.log_probs(self.encode(ids, pad_mask, attn_window, cov_mode, n_probes, key))

    def sentence_from_state(self, state: State, pad_mask):
        return self.sentence_head(state, pad_mask.astype(mx.bool_))

    def sentence(self, ids, pad_mask, cov_mode=None, n_probes=None, key=None):
        """-> (mu_K, Sigma_K), each (B, n)."""
        return self.sentence_from_state(self.encode(ids, pad_mask, None, cov_mode, n_probes, key),
                                        pad_mask)

    def embed(self, ids, pad_mask, cov_mode="exact"):
        return self.sentence(ids, pad_mask, cov_mode)[0]

    def rec_log_probs(self, z, L: int):
        """(B, L, V) reconstruction log-probabilities from a sentence vector z (B, n)."""
        return self.rec_decoder(z, L, self.E_U)

    log_kernel = staticmethod(log_kernel)


def count_params(model: nn.Module) -> dict:
    from mlx.utils import tree_flatten
    flat = tree_flatten(model.parameters())
    vocab = sum(v.size for k, v in flat if k.endswith("embedding.E_U") or k.endswith("embedding.P"))
    total = sum(v.size for _, v in flat)
    return {"vocab": vocab, "non_embedding": total - vocab, "total": total}

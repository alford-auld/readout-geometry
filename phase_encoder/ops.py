"""Gaussian phase-space operations (spec §3, §5.1-§5.4). Pure functions, fp32.

All states hold fields of shape (..., n); batch dims broadcast. See state.py for the
contract. Conventions:
    K        (m, n)        hidden weights of a wide gradient module
    gamma    (..., m)      context-modulated output gains (sign-unrestricted)
    beta     (..., m)      context-modulated biases
    d        (..., m)      gamma * sig * (1 - sig), so that A = K^T diag(d) K
"""
import mlx.core as mx

from .state import State

COV_MODES = ("exact", "hutchinson", "diag")


# ---------------------------------------------------------------------------
# Cayley transform
# ---------------------------------------------------------------------------

@mx.custom_function
def _inv(M):
    # mx.linalg.inv runs on the CPU only and has no VJP; we supply the VJP ourselves.
    return mx.linalg.inv(M, stream=mx.cpu)


@_inv.vjp
def _inv_vjp(primals, cotangent, output):
    # d(M^-1) = -M^-1 dM M^-1  =>  grad_M = -M^-T G M^-T
    Minv_T = mx.swapaxes(output, -1, -2)
    return (-(Minv_T @ cotangent @ Minv_T),)


@_inv.jvp
def _inv_jvp(primals, tangents):
    # MLX passes bare arrays (not 1-tuples) for a single-argument custom function.
    M = primals[0] if isinstance(primals, (tuple, list)) else primals
    dM = tangents[0] if isinstance(tangents, (tuple, list)) else tangents
    Minv = _inv(M)
    return -(Minv @ dM @ Minv)


def cayley(A_raw: mx.array) -> mx.array:
    """Q = (I - A)(I + A)^{-1} with A = A_raw - A_raw^T, so Q in SO(n). Shape (..., n, n)."""
    A = A_raw - mx.swapaxes(A_raw, -1, -2)
    eye = mx.eye(A.shape[-1], dtype=A.dtype)
    return (eye - A) @ _inv(eye + A)


# ---------------------------------------------------------------------------
# Elementary maps
# ---------------------------------------------------------------------------

def _swap(state: State) -> State:
    """Exchange the roles of (a, sa) and (b, sb). Used to express drift as a kick."""
    return State(state.b, state.a, state.sb, state.c, state.sa)


def mix(state: State, Q: mx.array) -> State:
    """Passive mixing a <- Q a, b <- Q b; covariances projected onto the block diagonal.

    Each channel s in (sa, c, sb) is propagated with Q**2: s'_j = sum_k Q_jk^2 s_k.
    """
    Qt = mx.swapaxes(Q, -1, -2)
    Q2t = Qt * Qt
    if Q.ndim == 2:
        def mv(x, M):
            return x @ M
    else:  # batched Q (..., n, n)
        def mv(x, M):
            return (x[..., None, :] @ M)[..., 0, :]
    return State(mv(state.a, Qt), mv(state.b, Qt), mv(state.sa, Q2t), mv(state.c, Q2t),
                 mv(state.sb, Q2t))


def squeeze(state: State, r: mx.array) -> State:
    """a <- e^r a, b <- e^-r b, sa <- e^2r sa, sb <- e^-2r sb, c unchanged."""
    e = mx.exp(r)
    ei = mx.exp(-r)
    return State(state.a * e, state.b * ei, state.sa * (e * e), state.c, state.sb * (ei * ei))


def rotate(state: State, theta: mx.array) -> State:
    """Per-mode phase rotation (passive, symplectic): with C = cos t, S = sin t,
        a' = C a + S b,   b' = -S a + C b,
    and the covariance exactly by Sigma' = R Sigma R^T, R = [[C, S], [-S, C]]:
        sa' = C^2 sa + S^2 sb + 2CS c
        sb' = S^2 sa + C^2 sb - 2CS c
        c'  = CS (sb - sa) + (C - S)(C + S) c
    Every coefficient is built from the same rounded (C, S), so the update is an exact
    congruence by a matrix of determinant C^2 + S^2 = 1 +- eps: D' = (C^2 + S^2)^2 D. The
    variances are sums of non-negative terms whenever |c| is not near sqrt(sa sb) (no
    cancellation of the form (sa+sb)/2 - (sa-sb)/2 cos 2t, which loses the small variance
    entirely when sa/sb is extreme). theta (..., n) broadcasts against the state.
    """
    a, b, sa, c, sb = state
    C = mx.cos(theta)
    S = mx.sin(theta)
    CC, SS, CS = C * C, S * S, C * S
    cs2c = 2.0 * CS * c
    return State(C * a + S * b, C * b - S * a,
                 CC * sa + SS * sb + cs2c,
                 CS * (sb - sa) + (C - S) * (C + S) * c,
                 SS * sa + CC * sb - cs2c)


def rotate_inverse(a: mx.array, b: mx.array, theta: mx.array):
    """Means-only inverse of rotate: rotation by -theta."""
    C = mx.cos(theta)
    S = mx.sin(theta)
    return C * a - S * b, S * a + C * b


def kalman_measure(state: State, lam: mx.array, beta: mx.array, hbar) -> State:
    """Per-mode Kalman measurement of b (noise variance 1/lam) plus hbar^2 lam / 4 back-action
    on sa (spec §5.1). Preserves D >= hbar^2/4 exactly: D'' = delta (D + hbar^2/4 lam sb)."""
    a, b, sa, c, sb = state
    denom = 1.0 + lam * sb
    kappa = lam / denom
    r = beta - b
    a_new = a + kappa * c * r
    b_new = b + kappa * sb * r
    sa_new = sa - kappa * c * c + (hbar * hbar / 4.0) * lam
    c_new = c / denom
    sb_new = sb / denom
    return State(a_new, b_new, sa_new, c_new, sb_new)


def zero_correlation(state: State) -> State:
    """c := 0 (H3 ablation). Valid since D = sa sb - c^2 only grows."""
    return state._replace(c=mx.zeros_like(state.c))


# ---------------------------------------------------------------------------
# Wide gradient modules (§5.2, §5.3)
# ---------------------------------------------------------------------------

def wide_potential_grad(x: mx.array, K: mx.array, gamma: mx.array, beta: mx.array):
    """grad = K^T (gamma * sigmoid(K x + beta)), d = gamma * sig * (1 - sig).

    x (..., n), K (m, n), gamma/beta (..., m). Returns (grad (..., n), d (..., m)).
    """
    sig = mx.sigmoid(x @ K.T + beta)
    grad = (gamma * sig) @ K
    d = gamma * sig * (1.0 - sig)
    return grad, d


def hessian_diag(K: mx.array, d: mx.array) -> mx.array:
    """diag(K^T diag(d) K) = (K**2)^T d, shape (..., n). O(nm)."""
    return d @ (K * K)


def _hessian(K: mx.array, d: mx.array) -> mx.array:
    """Materialized A = K^T diag(d) K, shape (..., n, n). Only for exact mode / tests."""
    return (K.T * d[..., None, :]) @ K


def exact_leakage(K: mx.array, d: mx.array, s: mx.array) -> mx.array:
    """u_j = sum_k A_jk^2 s_k with A materialized (O(n^2 m) per token)."""
    A = _hessian(K, d)
    return ((A * A) @ s[..., None])[..., 0]


def hutchinson_leakage(K: mx.array, d: mx.array, s: mx.array, n_probes: int = 2,
                       key=None, probes=None) -> mx.array:
    """Unbiased, unfloored Hutchinson estimate of u_j = sum_k A_jk^2 s_k.

    w^(p) = K^T (d * K (sqrt(s) * z^(p))), u_hat = mean_p (w^(p))^2. Probes are Rademacher
    of shape (P, ..., n) unless given explicitly via `probes` (any values allowed, e.g. for
    adversarial tests; then n_probes and key are ignored).
    """
    batch = mx.broadcast_shapes(s.shape, d.shape[:-1] + (K.shape[1],))
    if probes is None:
        shape = (n_probes,) + tuple(batch)
        bern = mx.random.bernoulli(0.5, shape, key=key)
        probes = mx.where(bern, 1.0, -1.0).astype(s.dtype)
    v = probes * mx.sqrt(s)                       # (P, ..., n)
    w = ((v @ K.T) * d) @ K                       # (P, ..., n)
    return mx.mean(w * w, axis=0)


def _leakage(K, d, s, h, cov_mode, n_probes, key, probes):
    """Leakage term u used in the covariance update, per cov_mode. h = diag(A)."""
    floor = h * h * s
    if cov_mode == "exact":
        return exact_leakage(K, d, s)
    if cov_mode == "hutchinson":
        return mx.maximum(hutchinson_leakage(K, d, s, n_probes, key=key, probes=probes), floor)
    if cov_mode == "diag":
        return floor
    raise ValueError(f"unknown cov_mode {cov_mode!r}; expected one of {COV_MODES}")


def wide_kick(state: State, K: mx.array, gamma: mx.array, beta: mx.array,
              cov_mode: str = "hutchinson", n_probes: int = 2, key=None, probes=None) -> State:
    """b <- b + grad Phi(a); covariance per §5.3:
        sa' = sa, c' = c + A_jj sa, sb' = sb + 2 A_jj c + u   (original c in sb').
    `probes` (P, ..., n) optionally overrides the random probes in hutchinson mode."""
    a, b, sa, c, sb = state
    grad, d = wide_potential_grad(a, K, gamma, beta)
    h = hessian_diag(K, d)
    u = _leakage(K, d, sa, h, cov_mode, n_probes, key, probes)
    return State(a, b + grad, sa, c + h * sa, sb + 2.0 * h * c + u)


def wide_drift(state: State, K: mx.array, gamma: mx.array, beta: mx.array,
               cov_mode: str = "hutchinson", n_probes: int = 2, key=None, probes=None) -> State:
    """a <- a + grad Psi(b): the kick with the roles of (a, sa) and (b, sb) swapped."""
    return _swap(wide_kick(_swap(state), K, gamma, beta, cov_mode, n_probes, key, probes))


def wide_kick_inverse(a: mx.array, b: mx.array, K, gamma, beta):
    grad, _ = wide_potential_grad(a, K, gamma, beta)
    return a, b - grad


def wide_drift_inverse(a: mx.array, b: mx.array, K, gamma, beta):
    b_, a_ = wide_kick_inverse(b, a, K, gamma, beta)
    return a_, b_


# ---------------------------------------------------------------------------
# v0.1 per-mode shears (ablation)
# ---------------------------------------------------------------------------

def mode_kick(state: State, k: mx.array, gamma: mx.array, beta: mx.array) -> State:
    """Per-mode potential gamma_j softplus(k_j a_j + beta_j); exact symplectic shear per mode.

    b <- b + gamma k sig, h = gamma k^2 sig (1 - sig);
    c' = c + h sa, sb' = sb + 2 h c + h^2 sa (exact, D unchanged).
    k, gamma, beta broadcast against (..., n).
    """
    a, b, sa, c, sb = state
    sig = mx.sigmoid(k * a + beta)
    h = gamma * k * k * sig * (1.0 - sig)
    return State(a, b + gamma * k * sig, sa, c + h * sa, sb + 2.0 * h * c + h * h * sa)


def mode_drift(state: State, k: mx.array, gamma: mx.array, beta: mx.array) -> State:
    """a <- a + d/db [gamma softplus(k b + beta)]; mode_kick with (a, sa) <-> (b, sb)."""
    return _swap(mode_kick(_swap(state), k, gamma, beta))


def mode_kick_inverse(a: mx.array, b: mx.array, k, gamma, beta):
    """Means-only inverse of mode_kick (extra helper, not in the base contract)."""
    return a, b - gamma * k * mx.sigmoid(k * a + beta)


def mode_drift_inverse(a: mx.array, b: mx.array, k, gamma, beta):
    """Means-only inverse of mode_drift (extra helper, not in the base contract)."""
    b_, a_ = mode_kick_inverse(b, a, k, gamma, beta)
    return a_, b_


# ---------------------------------------------------------------------------
# Ancilla block (§5.4)
# ---------------------------------------------------------------------------

def ancilla_block(state: State, Q: mx.array, kick_params, drift_params, m_a: int, hbar) -> State:
    """Append m_a vacuum ancillas (mean 0, sa = sb = hbar/2, c = 0), mix the n + m_a modes
    with Q, apply mode_kick then mode_drift in the wide space, mix back with Q^T, and
    discard the ancillas (partial trace).

    Q (n + m_a, n + m_a); kick_params/drift_params = (k, gamma, beta), each broadcastable
    to (..., n + m_a).
    """
    n = state.a.shape[-1]
    batch = state.a.shape[:-1]
    dtype = state.a.dtype
    zeros = mx.zeros(batch + (m_a,), dtype=dtype)
    vac = mx.full(batch + (m_a,), hbar / 2.0, dtype=dtype)

    def cat(x, y):
        return mx.concatenate([mx.broadcast_to(x, batch + (n,)), y], axis=-1)

    wide = State(cat(state.a, zeros), cat(state.b, zeros), cat(state.sa, vac),
                 cat(state.c, zeros), cat(state.sb, vac))
    wide = mix(wide, Q)
    wide = mode_kick(wide, *kick_params)
    wide = mode_drift(wide, *drift_params)
    wide = mix(wide, mx.swapaxes(Q, -1, -2))
    return State(*(x[..., :n] for x in wide))

"""Token state container and the interface contract shared by all modules.

A state is a batch of per-mode Gaussians. Every field has shape (..., n):
    a, b        means of form (U) and meaning (U-perp)
    sa, c, sb   per-mode covariance [[sa, c], [c, sb]]
Constraint (spec §3): D = sa*sb - c**2 >= hbar**2/4, sa > 0, sb > 0.
Variances are stored directly (not as logs), fp32.

ops.py contract (pure functions on mx.array, no hidden state, batch dims broadcast):

    cayley(A_raw)                         -> Q in O(n); A = A_raw - A_raw.T
    mix(state, Q)                         -> State   means by Q, covariances by Q**2
    squeeze(state, r)                     -> State   r shape (..., n)
    kalman_measure(state, lam, beta, hbar)-> State   §5.1, lam/beta shape (..., n)
    wide_potential_grad(x, K, gamma, beta)-> (grad, d)   grad=K^T(gamma*sigmoid(Kx+beta)),
                                             d=gamma*sig*(1-sig); gamma/beta shape (..., m)
    hessian_diag(K, d)                    -> (..., n)   diag(K^T diag(d) K)
    exact_leakage(K, d, s)                -> (..., n)   u_j = sum_k A_jk^2 s_k
    hutchinson_leakage(K, d, s, n_probes, key=None, probes=None) -> (..., n) unfloored estimate
    wide_kick(state, K, gamma, beta, cov_mode="hutchinson", n_probes=2, key=None) -> State
    wide_drift(state, K, gamma, beta, cov_mode="hutchinson", n_probes=2, key=None) -> State
    wide_kick_inverse(a, b, K, gamma, beta)  -> (a, b)   means only
    wide_drift_inverse(a, b, K, gamma, beta) -> (a, b)   means only
    mode_kick(state, k, gamma, beta)      -> State   v0.1 ablation: per-mode potential
    mode_drift(state, k, gamma, beta)     -> State     gamma_j*softplus(k_j*x_j+beta_j), exact cov
    ancilla_block(state, Q, kick_params, drift_params, m_a, hbar) -> State   §5.4
    zero_correlation(state)               -> State   c := 0 (H3 ablation; valid since D only grows)

cov_mode in {"exact", "hutchinson", "diag"}; the hutchinson result is floored inside
wide_kick/wide_drift (max(u_hat, A_jj^2 * s)).
"""
from typing import NamedTuple

import mlx.core as mx


class State(NamedTuple):
    a: mx.array
    b: mx.array
    sa: mx.array
    c: mx.array
    sb: mx.array

    @property
    def det(self) -> mx.array:
        return self.sa * self.sb - self.c * self.c


def violations(state: State, hbar, eps: float = 1e-4) -> mx.array:
    """Number of modes violating the constraint.

    In fp32, D = sa*sb - c**2 is only resolved to about eps32 * sa*sb, so the tolerance
    has an absolute part proportional to sa*sb in addition to the relative eps.
    """
    bound = (hbar * hbar) / 4
    tol = eps * bound + 64 * 1.1920929e-07 * state.sa * state.sb
    bad = (state.det < bound - tol) | (state.sa <= 0) | (state.sb <= 0)
    return mx.sum(bad)

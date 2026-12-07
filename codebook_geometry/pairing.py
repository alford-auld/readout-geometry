"""Pairing structures (spec sections 2.4, 5 S1.1 and S5): input-output correspondence E ~ W_U M,
attention bilinear forms B = W_Q^T W_K, their S / Omega split and Darboux pairs, and the
straddle statistic with random-pair baselines.

All linear algebra runs on CPU in float64 (numpy / scipy; spec section 10). Inputs may be torch
tensors (any device) or numpy arrays; outputs are numpy float64. Subspaces are (r, d) arrays with
orthonormal rows (same convention as :mod:`codebook_geometry.subspace`).

Attention conventions (HF T5): ``q.weight`` and ``k.weight`` have shape (n_heads * d_kv, d) with
the rows of head h at ``h*d_kv:(h+1)*d_kv``; the logit between a query-side state x and a key-side
state y is x^T W_Q^T W_K y = x^T B y (T5 has no 1/sqrt(d_kv) scaling, and its relative-position
bias is additive in the logits and not part of B).

Caveat for cross-attention: W_Q acts on the decoder residual stream and W_K on the encoder output,
so B is a bilinear form between two different spaces R^d_dec x R^d_enc that merely share the
dimension d. Transposing B swaps the two spaces, so S = (B + B^T)/2 and Omega = (B - B^T)/2 (and
hence the Darboux pairs and ||Omega||/||S||) are *formal* there: they depend on identifying the
decoder and encoder coordinate systems by index. They are meaningful for self-attention only,
where both arguments live in the same residual stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import schur

from .subspace import (
    as_np64,
    principal_angles,
    principal_angles_random_baseline,
    random_orthonormal_rows,
)

# ============================================================================================
# S1.1  input-output correspondence  E ~ W_U M
# ============================================================================================

METHODS = ("orthogonal", "scaled_orthogonal", "lstsq")


@dataclass
class CorrespondenceFit:
    """Fit of Y ~ (X - mu_x) M + mu_y with X = W_U (V, d) and Y = E (V, d).

    Row form: e_u^T ~ (w_u - mu_x)^T M + mu_y^T, i.e. column form e_u ~ M^T (w_u - mu_x) + mu_y.
    ``mu_x``, ``mu_y`` are the training-row means if ``center`` else zeros.
    ``metrics``: r2_train, r2_test, rel_resid_train, rel_resid_test, n_train, n_test.
    R^2 = 1 - SSE / SST with SST around the training mean of Y (also when not centring), so a
    no-skill fit has R^2 ~ 0 out of sample. rel_resid = ||Y - Yhat||_F / ||Y||_F (uncentred).
    """

    M: np.ndarray
    method: str
    center: bool
    mu_x: np.ndarray
    mu_y: np.ndarray
    ybar: np.ndarray
    scale: float | None
    train_idx: np.ndarray
    test_idx: np.ndarray
    metrics: dict = field(default_factory=dict)

    def predict(self, X) -> np.ndarray:
        """Predicted input-space rows for output-head rows ``X`` (n, d)."""
        return (as_np64(X) - self.mu_x) @ self.M + self.mu_y


def _r2_resid(Y, Yhat, ybar) -> tuple[float, float]:
    sse = float(np.sum((Y - Yhat) ** 2))
    sst = float(np.sum((Y - ybar) ** 2))
    return (1.0 - sse / sst if sst > 0 else float("nan"),
            float(np.sqrt(sse / np.sum(Y ** 2))) if np.any(Y) else float("nan"))


def _select_rows(n: int, rows) -> np.ndarray:
    if rows is None:
        return np.arange(n)
    rows = np.asarray(rows)
    if rows.dtype == bool:
        if rows.shape != (n,):
            raise ValueError("boolean row mask must have length V")
        return np.flatnonzero(rows)
    return rows.astype(np.int64)


def _solve(Xc, Yc, method: str, ridge: float):
    if method in ("orthogonal", "scaled_orthogonal"):
        if Xc.shape[1] != Yc.shape[1]:
            raise ValueError("Procrustes needs equal dimensions")
        Uo, s, Vh = np.linalg.svd(Xc.T @ Yc)
        R = Uo @ Vh
        if method == "orthogonal":
            return R, None
        scale = float(s.sum() / np.sum(Xc ** 2))
        return scale * R, scale
    if method == "lstsq":
        if ridge > 0:
            A = Xc.T @ Xc + ridge * np.eye(Xc.shape[1])
            return np.linalg.solve(A, Xc.T @ Yc), None
        return np.linalg.lstsq(Xc, Yc, rcond=None)[0], None
    raise ValueError(f"method must be one of {METHODS}")


def fit_correspondence(E, W_U, method: str = "lstsq", center: bool = True, rows=None,
                       test_frac: float = 0.1, seed: int = 0, ridge: float = 0.0,
                       permute: bool = False) -> CorrespondenceFit:
    """Fit E ~ W_U M (spec S1.1), reporting in- and out-of-sample fit quality.

    ``E`` (V, d) input embeddings, ``W_U`` (V, d) output head (fold the final RMSNorm gain into
    W_U beforehand if wanted: W_U diag(g)). ``method``: "orthogonal" (Procrustes, M = R),
    "scaled_orthogonal" (M = s R, global scale), "lstsq" (unconstrained; ``ridge`` > 0 adds an L2
    penalty). ``center``: subtract training-row means of both matrices (affine fit). ``rows``:
    index array or boolean mask restricting the fit to a subset (e.g. frequent tokens). A seeded
    ``test_frac`` share of the selected rows is held out (0 -> no held-out set).
    ``permute``: shuffle the rows of E among the selected rows before fitting (null baseline:
    R^2_test should be ~0, R^2_train ~ d / n_train for lstsq).
    """
    X, Y = as_np64(W_U), as_np64(E)
    if X.shape[0] != Y.shape[0]:
        raise ValueError("E and W_U must have the same number of rows (vocabulary)")
    sel = _select_rows(X.shape[0], rows)
    rng = np.random.default_rng(seed)
    Xs, Ys = X[sel], Y[sel]
    if permute:
        Ys = Ys[rng.permutation(len(sel))]
    perm = rng.permutation(len(sel))
    n_test = int(round(test_frac * len(sel)))
    te, tr = np.sort(perm[:n_test]), np.sort(perm[n_test:])
    Xtr, Ytr = Xs[tr], Ys[tr]
    ybar = Ytr.mean(0)
    if center:
        mu_x, mu_y = Xtr.mean(0), ybar
    else:
        mu_x, mu_y = np.zeros(X.shape[1]), np.zeros(Y.shape[1])
    M, scale = _solve(Xtr - mu_x, Ytr - mu_y, method, ridge)
    fit = CorrespondenceFit(M=M, method=method, center=center, mu_x=mu_x, mu_y=mu_y, ybar=ybar,
                            scale=scale, train_idx=sel[tr], test_idx=sel[te])
    r2tr, rrtr = _r2_resid(Ytr, fit.predict(Xtr), ybar)
    met = {"r2_train": r2tr, "rel_resid_train": rrtr, "n_train": len(tr), "n_test": len(te)}
    if len(te):
        r2te, rrte = _r2_resid(Ys[te], fit.predict(Xs[te]), ybar)
        met.update(r2_test=r2te, rel_resid_test=rrte)
    else:
        met.update(r2_test=float("nan"), rel_resid_test=float("nan"))
    fit.metrics = met
    return fit


def permuted_baseline(E, W_U, n_perm: int = 5, seed: int = 0, **kw) -> dict:
    """Metrics of :func:`fit_correspondence` with rows of E permuted, ``n_perm`` seeds.

    Returns dict of arrays (n_perm,) for each metric plus their means (``<key>_mean``)."""
    runs = [fit_correspondence(E, W_U, seed=seed + 1000 + i, permute=True, **kw).metrics
            for i in range(n_perm)]
    out = {k: np.array([r[k] for r in runs], dtype=float) for k in runs[0]}
    out.update({f"{k}_mean": float(np.nanmean(v)) for k, v in list(out.items())})
    return out


def map_report(M) -> dict:
    """Structure of a square map M (d, d). All distances are relative (divided by ||M||_F).

    - ``sv`` singular values (descending), ``cond`` = s_max / s_min;
    - ``sym_norm``, ``antisym_norm``: ||(M+M^T)/2||_F, ||(M-M^T)/2||_F; ``antisym_ratio`` their ratio;
    - ``identity_scale`` c = tr M / d and ``dist_scaled_identity`` = min_c ||M - c I|| / ||M||
      (H1 falsification: "M near the identity up to scale" means this is small);
    - ``dist_orthogonal`` = ||M - R|| / ||M||, R the polar (nearest orthogonal) factor;
      ``dist_scaled_orthogonal`` = min_s ||M - s R|| / ||M|| (s = mean singular value);
    - ``dist_diagonal`` = ||offdiag M|| / ||M|| (distance to the best diagonal map, e.g. a
      per-coordinate gain such as an un-folded RMSNorm weight);
    - ``polar_dist_identity`` = ||R - I||_F / sqrt(d) (is the rotation part itself ~ I?).
    """
    M = as_np64(M)
    d = M.shape[0]
    if M.shape != (d, d):
        raise ValueError("map_report needs a square matrix")
    nM = np.linalg.norm(M)
    Uo, s, Vh = np.linalg.svd(M)
    R = Uo @ Vh
    c = np.trace(M) / d
    Sm, Am = 0.5 * (M + M.T), 0.5 * (M - M.T)
    sbar = s.mean()
    return {
        "sv": s, "cond": float(s[0] / s[-1]) if s[-1] > 0 else float("inf"),
        "fro": float(nM), "sym_norm": float(np.linalg.norm(Sm)), "antisym_norm": float(np.linalg.norm(Am)),
        "antisym_ratio": float(np.linalg.norm(Am) / np.linalg.norm(Sm)) if np.any(Sm) else float("inf"),
        "identity_scale": float(c),
        "dist_scaled_identity": float(np.linalg.norm(M - c * np.eye(d)) / nM),
        "dist_orthogonal": float(np.linalg.norm(M - R) / nM),
        "dist_scaled_orthogonal": float(np.linalg.norm(s - sbar) / nM),
        "orthogonal_scale": float(sbar),
        "dist_diagonal": float(np.linalg.norm(M - np.diag(np.diag(M))) / nM),
        "polar_dist_identity": float(np.linalg.norm(R - np.eye(d)) / np.sqrt(d)),
    }


def eta_to_input(eta, fit: CorrespondenceFit) -> np.ndarray:
    """Map a mean parameter eta = W_U^T p (..., d) to input space, comparable to E^T p.

    Derivation. The fit is e_u ~ M^T (w_u - mu_x) + mu_y for every unit u (column form of
    E ~ (W_U - 1 mu_x^T) M + 1 mu_y^T). For a distribution p (sum_u p_u = 1),
        E^T p = sum_u p_u e_u ~ M^T (sum_u p_u w_u - mu_x) + mu_y = M^T (eta - mu_x) + mu_y.
    So the map from output-dual space to input space is eta -> M^T (eta - mu_x) + mu_y, i.e.
    *M transposed*, not M^{-1}. It is linear in p, so it commutes with mixing: it is exactly the
    fitted model's prediction of the soft input (a) E^T p from eta. (M^{-1}, in row form
    eta^T N^{-1}, is the right map only for the reverse fit W_U ~ E N; for an orthogonal fit
    M^T = M^{-1}, for M = sR they differ by a factor s^2, and for lstsq M^{-1} additionally
    inherits regression dilution and the conditioning of M.)

    Row form here: ``eta`` (..., d) -> (eta - mu_x) @ M + mu_y.
    """
    return (as_np64(eta) - fit.mu_x) @ fit.M + fit.mu_y


def mixture_input(p, E) -> np.ndarray:
    """Soft input (a): E^T p for p (..., V) and E (V, d) -> (..., d)."""
    return as_np64(p) @ as_np64(E)


# ============================================================================================
# S5  attention bilinear forms and Darboux pairs
# ============================================================================================


@dataclass
class DarbouxResult:
    """Darboux decomposition of Omega = (B - B^T)/2 for one head, B = W_Q^T W_K.

    ``omega`` (m,) strengths >= 0, descending; ``U``, ``V`` (m, d): the pairs as rows,
    all 2m vectors mutually orthonormal, with Omega = sum_k omega_k (u_k v_k^T - v_k u_k^T).
    ``basis`` (r, d): orthonormal rows spanning span[W_Q^T, W_K^T] (contains range(B), range(B^T)).
    Norms: ``norm_B``, ``norm_S``, ``norm_Omega`` (Frobenius), ``ratio`` = ||Omega|| / ||S||.

    Identifiability: each pair is defined only up to a rotation inside its plane span(u_k, v_k)
    (u v^T - v u^T is invariant under SO(2) acting on (u, v)), and planes with (near-)equal
    omega only up to mixing within their joint span. Quantities on single directions u_k or v_k
    are therefore basis artefacts; use plane-level, rotation-invariant statistics
    (:func:`straddle_scores` ``score``; principal angles of top-pair subspaces with a clear gap
    in omega at the cutoff m).
    """

    omega: np.ndarray
    U: np.ndarray
    V: np.ndarray
    basis: np.ndarray
    norm_B: float
    norm_S: float
    norm_Omega: float

    @property
    def ratio(self) -> float:
        return self.norm_Omega / self.norm_S if self.norm_S > 0 else float("inf")

    def reconstruct(self, m: int | None = None) -> np.ndarray:
        """Dense (d, d) sum of the top-m pair terms (all if None)."""
        return reconstruct_skew(self.omega[:m], self.U[:m], self.V[:m])

    def pair_subspace(self, m: int) -> np.ndarray:
        """(2m, d) orthonormal rows spanning the top-m Darboux planes."""
        return np.vstack([self.U[:m], self.V[:m]])


def bilinear_form(W_Q, W_K) -> np.ndarray:
    """Dense B = W_Q^T W_K (d, d) for W_Q, W_K (d_kv, d). For tests and small d only."""
    return as_np64(W_Q).T @ as_np64(W_K)


def sym_antisym(B) -> tuple[np.ndarray, np.ndarray]:
    """S = (B + B^T)/2, Omega = (B - B^T)/2."""
    B = as_np64(B)
    return 0.5 * (B + B.T), 0.5 * (B - B.T)


def reconstruct_skew(omega, U, V) -> np.ndarray:
    """sum_k omega_k (u_k v_k^T - v_k u_k^T) for U, V (m, d)."""
    omega, U, V = as_np64(omega), as_np64(U), as_np64(V)
    X = (U * omega[:, None]).T @ V
    return X - X.T


def form_norms(W_Q, W_K) -> dict:
    """||B||_F, ||S||_F, ||Omega||_F and ||Omega|| / ||S|| from d_kv x d_kv products only.

    ||B||^2 = tr(W_Q W_Q^T W_K W_K^T), tr(B^2) = tr((W_K W_Q^T)^2),
    ||S||^2 = (||B||^2 + tr B^2)/2, ||Omega||^2 = (||B||^2 - tr B^2)/2.
    """
    Wq, Wk = as_np64(W_Q), as_np64(W_K)
    nB2 = float(np.sum((Wq @ Wq.T) * (Wk @ Wk.T)))
    C = Wk @ Wq.T
    trB2 = float(np.sum(C * C.T))
    nS = np.sqrt(max(0.5 * (nB2 + trB2), 0.0))
    nO = np.sqrt(max(0.5 * (nB2 - trB2), 0.0))
    return {"norm_B": float(np.sqrt(nB2)), "norm_S": float(nS), "norm_Omega": float(nO),
            "ratio": float(nO / nS) if nS > 0 else float("inf")}


def _skew_pairs_from_schur(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Darboux pairs of a small real skew matrix A (n, n) via the real Schur form.

    A = Z T Z^T with Z orthogonal and T quasi-upper-triangular; for a normal (here skew) matrix T
    is block diagonal up to round-off, with 2x2 blocks [[a11, a12], [a21, a22]] (LAPACK marks a
    2x2 block by a nonzero subdiagonal entry; a11 = a22 ~ 0, a12 ~ -a21) and 1x1 zero blocks.
    A 2x2 block on columns (z1, z2) contributes a12 z1 z2^T + a21 z2 z1^T ~ w (z1 z2^T - z2 z1^T)
    with w = (a12 - a21)/2; if w < 0 we swap (z1, z2) so that w >= 0.
    Returns omega (m,) descending, U (m, n), V (m, n) as rows.
    """
    A = 0.5 * (A - A.T)
    n = A.shape[0]
    if n == 0:
        return np.zeros(0), np.zeros((0, 0)), np.zeros((0, 0))
    T, Z = schur(A, output="real")
    om, us, vs = [], [], []
    i = 0
    while i < n:
        if i + 1 < n and T[i + 1, i] != 0.0:
            w = 0.5 * (T[i, i + 1] - T[i + 1, i])
            z1, z2 = Z[:, i], Z[:, i + 1]
            if w < 0:
                z1, z2, w = z2, z1, -w
            om.append(w)
            us.append(z1)
            vs.append(z2)
            i += 2
        else:
            i += 1
    if not om:
        return np.zeros(0), np.zeros((0, n)), np.zeros((0, n))
    om = np.array(om)
    order = np.argsort(-om, kind="stable")
    return om[order], np.array(us)[order], np.array(vs)[order]


def darboux_dense(Omega) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense route (reference): Darboux pairs of a (d, d) skew matrix via d x d real Schur."""
    return _skew_pairs_from_schur(as_np64(Omega))


def darboux_pairs(W_Q, W_K) -> DarbouxResult:
    """Darboux pairs of Omega = (W_Q^T W_K - W_K^T W_Q)/2 for one head, without any d x d Schur.

    ``W_Q``, ``W_K`` (d_kv, d). Method: QR of A = [W_Q^T, W_K^T] (d, 2 d_kv) gives Q (d, r) with
    W_Q^T = Q R_q, W_K^T = Q R_k, so B = Q b Q^T with b = R_q R_k^T (r, r) and
    Omega = Q omega_b Q^T, omega_b = (b - b^T)/2. The real Schur form of the small skew matrix
    omega_b gives pairs (z1, z2) that are lifted to u = Q z1, v = Q z2 (orthonormality is preserved
    since Q has orthonormal columns). rank Omega <= 2 d_kv, so at most d_kv pairs are nonzero.
    Norms come from the small matrices (Frobenius norm is invariant under Q).

    See the module docstring for the cross-attention caveat (the split is formal there) and
    :class:`DarbouxResult` for identifiability.
    """
    Wq, Wk = as_np64(W_Q), as_np64(W_K)
    if Wq.shape != Wk.shape:
        raise ValueError("W_Q and W_K must have the same shape (d_kv, d)")
    k = Wq.shape[0]
    Q, R = np.linalg.qr(np.hstack([Wq.T, Wk.T]))       # Q (d, r), R (r, 2k), r = min(d, 2k)
    b = R[:, :k] @ R[:, k:].T
    s_b, o_b = 0.5 * (b + b.T), 0.5 * (b - b.T)
    om, Zu, Zv = _skew_pairs_from_schur(o_b)
    return DarbouxResult(omega=om, U=Zu @ Q.T, V=Zv @ Q.T, basis=Q.T.copy(),
                         norm_B=float(np.linalg.norm(b)), norm_S=float(np.linalg.norm(s_b)),
                         norm_Omega=float(np.linalg.norm(o_b)))


def split_heads(weight, n_heads: int) -> np.ndarray:
    """HF stacked projection weight (n_heads * d_kv, d) -> (n_heads, d_kv, d), float64."""
    W = as_np64(weight)
    if W.shape[0] % n_heads:
        raise ValueError(f"{W.shape[0]} rows not divisible by n_heads={n_heads}")
    return W.reshape(n_heads, W.shape[0] // n_heads, W.shape[1])


def per_head_darboux(q_weight, k_weight, n_heads: int) -> list[DarbouxResult]:
    """Darboux decomposition for every head of one attention module (HF ``q.weight``, ``k.weight``)."""
    Q, K = split_heads(q_weight, n_heads), split_heads(k_weight, n_heads)
    return [darboux_pairs(Q[h], K[h]) for h in range(n_heads)]


def head_pair_angles(res_a: DarbouxResult, res_b: DarbouxResult, m: int) -> dict:
    """Principal angles between the top-m Darboux-plane subspaces (2m dims each) of two heads,
    with the analytic random-subspace expectation ``random_mean_cos2`` = 2m / d."""
    out = principal_angles(res_a.pair_subspace(m), res_b.pair_subspace(m))
    d = res_a.U.shape[1]
    out["random_mean_cos2"] = principal_angles_random_baseline(2 * m, 2 * m, d)["mean_cos2"]
    return out


def head_consistency_matrix(results: list[DarbouxResult], m: int) -> np.ndarray:
    """(H, H) matrix of mean cos^2 of principal angles between top-m pair subspaces of heads."""
    H = len(results)
    S = [r.pair_subspace(m) for r in results]
    C = np.eye(H)
    for i in range(H):
        for j in range(i + 1, H):
            C[i, j] = C[j, i] = principal_angles(S[i], S[j])["mean_cos2"]
    return C


# ============================================================================================
# S5.3  straddle test
# ============================================================================================


def straddle_scores(U, V, vis, hi: float = 0.5, lo: float = 0.5) -> dict:
    """Straddle statistics of pairs (u_k, v_k) against a visible subspace ``vis`` (r, d).

    ``U``, ``V``: (m, d) or (d,) unit vectors, u_k orthogonal to v_k.
    Per-vector (basis-dependent, as the spec phrases it):
      ``a`` = ||P u||^2, ``b`` = ||P v||^2, ``raw_score`` = |a - b| in [0, 1],
      ``raw_straddle`` = max(a, b) > hi and min(a, b) < lo.
    Plane-level (rotation-invariant; recommended, see :class:`DarbouxResult`):
      the compression of P to the plane span(u, v) is [[a, c], [c, b]], c = (P u).(P v); its
      eigenvalues ``lam1`` >= ``lam2`` are the cos^2 of the principal angles between the plane and
      the visible subspace. ``score`` = lam1 - lam2 = sqrt((a - b)^2 + 4 c^2) = max over in-plane
      rotations of |a - b|; 1 iff one in-plane direction is fully visible and the orthogonal one
      fully invisible, 0 iff P acts as a multiple of the identity on the plane.
      ``straddle`` = lam1 > hi and lam2 < lo (exists an in-plane basis with one direction mainly
      visible and the other mainly invisible).
    """
    U, V, P = np.atleast_2d(as_np64(U)), np.atleast_2d(as_np64(V)), as_np64(vis)
    pu, pv = U @ P.T, V @ P.T                         # (m, r)
    a, b, c = (pu ** 2).sum(1), (pv ** 2).sum(1), (pu * pv).sum(1)
    half = np.sqrt(((a - b) / 2) ** 2 + c ** 2)
    lam1, lam2 = (a + b) / 2 + half, np.clip((a + b) / 2 - half, 0.0, None)
    return {"a": a, "b": b, "raw_score": np.abs(a - b),
            "raw_straddle": (np.maximum(a, b) > hi) & (np.minimum(a, b) < lo),
            "lam1": lam1, "lam2": lam2, "score": 2 * half, "straddle": (lam1 > hi) & (lam2 < lo)}


def straddle_summary(sc: dict, weights=None) -> dict:
    """Aggregate :func:`straddle_scores` over pairs: means of ``score`` / ``raw_score`` and
    fractions of ``straddle`` / ``raw_straddle``; weighted by ``weights`` (e.g. omega) if given."""
    w = None if weights is None else as_np64(weights)
    avg = (lambda x: float(np.mean(x))) if w is None else (lambda x: float(np.sum(w * x) / np.sum(w)))
    return {"mean_score": avg(sc["score"]), "frac_straddle": avg(sc["straddle"].astype(float)),
            "mean_raw_score": avg(sc["raw_score"]), "frac_raw_straddle": avg(sc["raw_straddle"].astype(float)),
            "mean_lam1": avg(sc["lam1"]), "mean_lam2": avg(sc["lam2"])}


def random_orthonormal_pairs(m: int, d: int, rng=None, within=None) -> tuple[np.ndarray, np.ndarray]:
    """m random pairs, all 2m vectors mutually orthonormal (one Haar 2m-frame, split in halves).

    ``within`` (k, d) orthonormal rows (k >= 2m): draw the frame inside span(within), e.g. the
    head's own span of [W_Q^T, W_K^T] (``DarbouxResult.basis``) for the stricter baseline."""
    F = random_orthonormal_rows(2 * m, d, rng, within)
    return F[:m], F[m:]


def straddle_baseline(vis, m: int, n_draws: int = 1000, rng=None, within=None, weights=None,
                      hi: float = 0.5, lo: float = 0.5) -> dict:
    """Null distribution of :func:`straddle_summary` for random pairs "of the same spectrum".

    Each draw: m mutually orthonormal random pairs (in R^d, or inside ``within``), summarised with
    the same ``weights`` (the observed omegas, so the strength spectrum is matched). Returns dict
    of (n_draws,) arrays, one per summary key. Analytic reference for pairs Haar in R^d:
    E a = E b = r/d and E (lam1 + lam2) = 2 r/d.
    Compare with :func:`codebook_geometry.stats.empirical_pvalue`.
    """
    rng = np.random.default_rng(rng)
    P = as_np64(vis)
    d = P.shape[1]
    draws = []
    for _ in range(n_draws):
        U, V = random_orthonormal_pairs(m, d, rng, within)
        draws.append(straddle_summary(straddle_scores(U, V, P, hi, lo), weights))
    return {k: np.array([dr[k] for dr in draws]) for k in draws[0]}

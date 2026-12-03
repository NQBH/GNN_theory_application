"""Standard architectures written in the notation of Section 5 of the report.

All adjacency matrices have receiver rows: A[v, w] is the weight of w -> v.
Weights are passed in explicitly so that every function is deterministic.
"""

import numpy as np

from .message_passing import mlp


def _safe_inv(x):
    out = np.zeros_like(x, dtype=float)
    nz = x != 0
    out[nz] = 1.0 / x[nz]
    return out


# ---------------------------------------------------------------------------
# 5.1  Convolution, neighbourhood aggregation, attention


def gcn_operator(A):
    """D~^{-1/2} (A + I) D~^{-1/2} for a symmetric A (Kipf and Welling, Eq. 2)."""
    At = A + np.eye(len(A))
    d = At.sum(axis=1)
    r = 1.0 / np.sqrt(d)
    return r[:, None] * At * r[None, :]


def gcn_normalized_arcs(n, senders, receivers, weights):
    """Add I to an arc list, then normalize; a symmetric nonnegative input represents a GCN.
    Opposite orientations are supplied by the caller; parallel arcs are additive.
    """
    s, t = np.asarray(senders), np.asarray(receivers)
    w = np.asarray(weights, dtype=float)
    if (n < 1 or s.ndim != 1 or t.shape != s.shape or w.shape != s.shape
            or not np.issubdtype(s.dtype, np.integer) or not np.issubdtype(t.dtype, np.integer)
            or (s < 0).any() or (s >= n).any() or (t < 0).any() or (t >= n).any()
            or (w < 0).any() or not np.isfinite(w).all()):
        raise ValueError("invalid weighted arc list")
    s, t = np.r_[s, np.arange(n)].astype(np.intp), np.r_[t, np.arange(n)].astype(np.intp)
    w = np.r_[w, np.ones(n)]
    degree = np.bincount(t, weights=w, minlength=n)
    if not np.isfinite(degree).all():
        raise ValueError("unrepresentable binary64 degree")
    inv = 1.0 / np.sqrt(degree)
    return s, t, (w * inv[t]) * inv[s]


def gcn_layer(A, H, W, act=np.tanh):
    return act(gcn_operator(A) @ H @ W)


def sage_mean_layer(A, H, W, act=np.tanh):
    """h_v^+ = act(W^T [h_v, mean_{w in N(v)} h_w]); W has shape (2d, d')."""
    N = (A > 0).astype(float)
    mean = _safe_inv(N.sum(axis=1))[:, None] * (N @ H)
    return act(np.concatenate([H, mean], axis=1) @ W)


def gat_layer(A, H, W, a_recv, a_send, slope=0.2, act=np.tanh):
    """Single-head GAT on the support {(v, w): A[v, w] > 0}.

    e_vw = LeakyReLU(a_recv . W h_v + a_send . W h_w); alpha = softmax over N(v).
    Vertices with an empty neighbourhood get the zero aggregate.
    Returns (H_next, alpha, e).
    """
    Z = H @ W
    e = (Z @ a_recv)[:, None] + (Z @ a_send)[None, :]
    e = np.where(e > 0, e, slope * e)
    mask = A > 0
    e_masked = np.where(mask, e, -np.inf)
    row_max = np.max(np.where(mask, e, -np.inf), axis=1, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    ex = np.where(mask, np.exp(e_masked - row_max), 0.0)
    alpha = ex * _safe_inv(ex.sum(axis=1))[:, None]
    return act(alpha @ Z), alpha, e


def gin_layer(A, H, eps, mlp_params):
    """MLP((1 + eps) h_v + sum_w A[v, w] h_w); A counts parallel arcs."""
    return mlp(mlp_params, (1.0 + eps) * H + A @ H)


def rgcn_layer(Ar, H, W0, Wr, act=np.tanh):
    """act(W_0 h_v + sum_r sum_{w in N_r(v)} c_{v,r}^{-1} W_r h_w), c_{v,r} counts incoming arcs, including parallel arcs.

    Ar has nonnegative integer multiplicities and shape (R, n, n); Wr has shape (R, d, d')."""
    out = H @ W0
    for r in range(len(Ar)):
        c = Ar[r].sum(axis=1).astype(float)
        out = out + _safe_inv(c)[:, None] * (Ar[r] @ H @ Wr[r])
    return act(out)


# ---------------------------------------------------------------------------
# 5.3  Polynomial filters and diffusion


def poly_filter(S, X, theta):
    """sum_j theta_j S^j X, computed recursively (Eq. poly-filter)."""
    out = np.zeros_like(X, dtype=float)
    P = X.astype(float)
    for j, th in enumerate(theta):
        if j > 0:
            P = S @ P
        out = out + th * P
    return out


def dcrnn_transitions(A):
    """T_f = D_out^{-1} A^T and T_b = D_in^{-1} A, with zero rows where the
    corresponding degree vanishes."""
    d_in, d_out = A.sum(axis=1), A.sum(axis=0)
    Tf = _safe_inv(d_out)[:, None] * A.T
    Tb = _safe_inv(d_in)[:, None] * A
    return Tf, Tb


def diffusion_conv(A, X, Wf, Wb):
    """DC(X) = sum_{k<K} (T_f^k X W_{k,f} + T_b^k X W_{k,b})."""
    Tf, Tb = dcrnn_transitions(A)
    out = 0.0
    Pf, Pb = X, X
    for k in range(len(Wf)):
        if k > 0:
            Pf, Pb = Tf @ Pf, Tb @ Pb
        out = out + Pf @ Wf[k] + Pb @ Wb[k]
    return out


# ---------------------------------------------------------------------------
# 5.4  Bipartite propagation (LightGCN)


def lightgcn_scores(A, Theta, alphas, n_users):
    """H* = sum_l alpha_l S^l Theta with S = D^{-1/2} A D^{-1/2}; Y = H*_U H*_I^T."""
    d = A.sum(axis=1)
    r = np.sqrt(_safe_inv(d))
    S = r[:, None] * A * r[None, :]
    Hstar = poly_filter(S, Theta, alphas)
    return Hstar[:n_users] @ Hstar[n_users:].T


# ---------------------------------------------------------------------------
# 5.5  Directed bonds (D-MPNN)


# >>> nonbacktracking
def nonbacktracking(s, t):
    """B[a, b] = 1 iff arc b = (w -> x) feeds arc a = (u -> v): x = u and w != v.

    B is the transpose of Hashimoto's non-backtracking matrix."""
    m = len(s)
    B = np.zeros((m, m))
    for a in range(m):
        for b in range(m):
            if t[b] == s[a] and s[b] != t[a]:
                B[a, b] = 1.0
    return B
# <<< nonbacktracking


def incoming_incidence(n, t):
    """J_in[v, a] = 1 iff t(a) = v."""
    J = np.zeros((n, len(t)))
    J[t, np.arange(len(t))] = 1.0
    return J


def dmpnn_loop(X, E, s, t, Wi, Wm, Wa, L):
    """Literal D-MPNN: h_{u->v}^{l+1} = relu(h0 + W_m sum_{w in N(u)\\{v}} h_{w->u}^l)."""
    relu = lambda z: np.maximum(z, 0.0)
    m = len(s)
    H0 = relu(np.concatenate([X[s], E], axis=1) @ Wi.T)
    H = H0.copy()
    for _ in range(L):
        Hn = np.zeros_like(H)
        for a in range(m):
            u, v = s[a], t[a]
            msg = np.zeros(H.shape[1])
            for b in range(m):
                if t[b] == u and s[b] != v:
                    msg += H[b]
            Hn[a] = relu(H0[a] + Wm @ msg)
        H = Hn
    n = len(X)
    agg = np.zeros((n, H.shape[1]))
    for a in range(m):
        agg[t[a]] += H[a]
    return relu(np.concatenate([X, agg], axis=1) @ Wa.T), H


# >>> dmpnnmatrix
def dmpnn_matrix(X, E, s, t, Wi, Wm, Wa, L):
    """Matrix form: H^{l+1} = relu(H^0 + B H^l W_m^T); atoms relu([X, J_in H] W_a^T)."""
    relu = lambda z: np.maximum(z, 0.0)
    B = nonbacktracking(s, t)
    J = incoming_incidence(len(X), t)
    H0 = relu(np.concatenate([X[s], E], axis=1) @ Wi.T)
    H = H0
    for _ in range(L):
        H = relu(H0 + B @ H @ Wm.T)
    return relu(np.concatenate([X, J @ H], axis=1) @ Wa.T), H
# <<< dmpnnmatrix


# ---------------------------------------------------------------------------
# 5.5  Ordered pairs (2-tuples)


def tuple2_init(A, X, W):
    """H0[i, j] = [A_ij, 1[i = j], x_i, x_j] W: a covariant initialization."""
    n = len(A)
    eye = np.eye(n)
    Xi = np.broadcast_to(X[:, None, :], (n, n, X.shape[1]))
    Xj = np.broadcast_to(X[None, :, :], (n, n, X.shape[1]))
    F = np.concatenate([A[..., None], eye[..., None], Xi, Xj], axis=2)
    return F @ W


def tuple2_layer(H, W0, W1, W2, W3):
    """H+[i, j] = tanh(H[i, j] W0 + (sum_l (H[i, l] W1) * (H[l, j] W2)) W3).

    The sum over l joins the pairs (i, l) and (l, j): a triangular update."""
    T = np.einsum("ilc,ljc->ijc", H @ W1, H @ W2)
    return np.tanh(H @ W0 + T @ W3)


# ---------------------------------------------------------------------------
# 5.6  Geometric equivariance (EGNN)


def egnn_layer(Hf, Pos, phi_e, phi_p, phi_h, kappa=None):
    """E(d_p)-equivariant layer on the complete graph without loops (Eq. egnn).

    m_vw  = phi_e(h_v, h_w, |p_v - p_w|^2)
    p_v^+ = p_v + kappa sum_{w != v} (p_v - p_w) phi_p(m_vw)
    h_v^+ = phi_h(h_v, sum_{w != v} m_vw)
    """
    n = len(Hf)
    if n == 0:
        raise ValueError("empty point clouds are outside this example")
    kappa = (1.0 / (n - 1) if n > 1 else 0.0) if kappa is None else kappa
    diff = Pos[:, None, :] - Pos[None, :, :]
    dist2 = (diff**2).sum(-1)
    hv = np.broadcast_to(Hf[:, None, :], (n, n, Hf.shape[1]))
    hw = np.broadcast_to(Hf[None, :, :], (n, n, Hf.shape[1]))
    inp = np.concatenate([hv, hw, dist2[..., None]], axis=2).reshape(n * n, -1)
    Mvw = mlp(phi_e, inp).reshape(n, n, -1)
    off = 1.0 - np.eye(n)
    w = mlp(phi_p, Mvw.reshape(n * n, -1)).reshape(n, n) * off
    Pos_next = Pos + kappa * (w[..., None] * diff).sum(axis=1)
    agg = (Mvw * off[..., None]).sum(axis=1)
    H_next = mlp(phi_h, np.concatenate([Hf, agg], axis=1))
    return H_next, Pos_next

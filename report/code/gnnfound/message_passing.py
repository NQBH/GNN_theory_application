"""Typed message passing (Definition 4.1, def:typed-mp) and prediction heads
(Corollary 4.6, cor:heads).

One layer computes, for every arc a and vertex v,
    m_a      = phi_{tau_A(a)}( h_{t(a)}, h_{s(a)}, e_a, x_G )
    mbar_v,r = sum over relation-r arcs a with t(a) = v of m_a
    h_v^+    = psi_{tau_V(v)}( h_v, mbar_v,r_1, ..., mbar_v,r_R, x_G ).
An empty sum is zero.  The maps phi and psi are arbitrary callables, so the
same routine also runs GCN written as message passing.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Small multilayer perceptrons with fixed random weights


def init_mlp(rng, d_in, d_out, hidden=16):
    """Two-layer perceptron parameters [(W1, b1), (W2, b2)]."""
    W1 = rng.normal(size=(d_in, hidden)) / np.sqrt(d_in)
    b1 = rng.normal(size=hidden) * 0.1
    W2 = rng.normal(size=(hidden, d_out)) / np.sqrt(hidden)
    b2 = rng.normal(size=d_out) * 0.1
    return [(W1, b1), (W2, b2)]


def mlp(params, x):
    """x has shape (k, d_in); returns shape (k, d_out)."""
    (W1, b1), (W2, b2) = params
    return np.tanh(x @ W1 + b1) @ W2 + b2


# ---------------------------------------------------------------------------
# One generic layer


# >>> mplayer
def mp_layer(G, H, phi, psi, num_rel, q, d_out):
    """One typed message-passing layer.

    phi(r, h_recv, h_send, e, xg) -> (k, q) messages for k relation-r arcs.
    psi(tau, h, mbar_flat, xg)    -> (k, d_out) states for k type-tau vertices.
    Returns (H_next, M) with M[a] the message of arc a.
    """
    n, m = G.n, G.m
    M = np.zeros((m, q))
    Mbar = np.zeros((n, num_rel, q))
    for r in range(num_rel):
        idx = np.nonzero(G.tau_a == r)[0]
        if idx.size == 0:
            continue
        xg = np.broadcast_to(G.xG, (idx.size, G.xG.size))
        M[idx] = phi(r, H[G.t[idx]], H[G.s[idx]], G.XA[idx], xg)
        np.add.at(Mbar[:, r, :], G.t[idx], M[idx])  # sum over arcs entering v
    H_next = np.zeros((n, d_out))
    for tau in np.unique(G.tau_v):
        idx = np.nonzero(G.tau_v == tau)[0]
        xg = np.broadcast_to(G.xG, (idx.size, G.xG.size))
        H_next[idx] = psi(tau, H[idx], Mbar[idx].reshape(idx.size, num_rel * q), xg)
    return H_next, M
# <<< mplayer


class TypedMPNN:
    """Encoders per vertex type, messages per (layer, relation), updates per
    (layer, vertex type).  All weights are fixed random numbers: the
    equivariance of Proposition 4.4 holds for every parameter value."""

    def __init__(self, rng, num_vtypes, num_rel, d_x, d_e, d_G, widths, msg_widths):
        self.num_rel = num_rel
        self.widths = list(widths)
        self.msg_widths = list(msg_widths)
        self.enc = [init_mlp(rng, d_x, widths[0]) for _ in range(num_vtypes)]
        self.phi, self.psi = [], []
        for l, q in enumerate(msg_widths):
            d = widths[l]
            self.phi.append([init_mlp(rng, 2 * d + d_e + d_G, q) for _ in range(num_rel)])
            self.psi.append(
                [init_mlp(rng, d + num_rel * q + d_G, widths[l + 1]) for _ in range(num_vtypes)]
            )

    def forward(self, G):
        """Return the lists [H^(0), ..., H^(L)] and [M^(0), ..., M^(L-1)]."""
        H = np.zeros((G.n, self.widths[0]))
        for tau in np.unique(G.tau_v):
            idx = G.tau_v == tau
            H[idx] = mlp(self.enc[tau], G.X[idx])
        Hs, Ms = [H], []
        for l, q in enumerate(self.msg_widths):

            def phi(r, hr, hs, e, xg, l=l):
                return mlp(self.phi[l][r], np.concatenate([hr, hs, e, xg], axis=1))

            def psi(tau, h, mb, xg, l=l):
                return mlp(self.psi[l][tau], np.concatenate([h, mb, xg], axis=1))

            H, M = mp_layer(G, H, phi, psi, self.num_rel, q, self.widths[l + 1])
            Hs.append(H)
            Ms.append(M)
        return Hs, Ms


# ---------------------------------------------------------------------------
# Heads (Corollary 4.6)


def vertex_head(params, H):
    return mlp(params, H)


def arc_head(params, G, H):
    return mlp(params, np.concatenate([H[G.t], H[G.s], G.XA], axis=1))


def graph_head(zeta, rho, G, H):
    """rho( sum_v zeta_{tau_V(v)}(h_v), x_G ): invariant by Corollary 4.6(iii)."""
    total = 0.0
    for tau in np.unique(G.tau_v):
        idx = G.tau_v == tau
        total = total + mlp(zeta[tau], H[idx]).sum(axis=0)
    return mlp(rho, np.concatenate([total, G.xG])[None, :])[0]


def pair_head(params, H, users, items, C):
    """Score matrix Y[u, i] = f(h_u, h_i, c_ui) for users x items."""
    nu, ni = len(users), len(items)
    hu = np.repeat(H[users], ni, axis=0)
    hi = np.tile(H[items], (nu, 1))
    out = mlp(params, np.concatenate([hu, hi, C.reshape(nu * ni, -1)], axis=1))
    return out.reshape(nu, ni)

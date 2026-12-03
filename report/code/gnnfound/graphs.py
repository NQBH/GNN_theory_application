"""Attributed directed multigraphs, relation adjacencies and relabellings.

Report references: Definition 3.1 (def:multigraph), Definition 3.3
(def:relation-adjacency) and Definition 4.2 (def:relabelling).

Conventions
-----------
* Arcs are the primitive objects.  Arc ``a`` goes from the sender ``s[a]`` to
  the receiver ``t[a]``.  Parallel arcs and loops are allowed.
* Adjacency matrices have RECEIVER ROWS: ``A[v, w]`` is the total weight of
  the arcs ``w -> v``.
* A vertex relabelling ``pi`` is an integer array with ``pi[v]`` the new name
  of vertex ``v``.  Its matrix ``P`` has ``P[pi[v], v] = 1``, so that
  ``(P @ X)[pi[v]] = X[v]``: attributes travel with their vertices.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Multigraph:
    """G = (V, A, s, t, tau_V, tau_A, X, X^A, x_G) with V = {0, ..., n-1}."""

    n: int
    s: np.ndarray  # (m,) int, senders
    t: np.ndarray  # (m,) int, receivers
    tau_v: np.ndarray  # (n,) int, vertex types
    tau_a: np.ndarray  # (m,) int, relation types
    X: np.ndarray  # (n, d_x) vertex attributes
    XA: np.ndarray  # (m, d_e) arc attributes
    xG: np.ndarray  # (d_G,) graph attribute

    @property
    def m(self):
        return int(len(self.s))


# ---------------------------------------------------------------------------
# Permutations


def perm_matrix(pi):
    """Permutation matrix with P[pi[v], v] = 1."""
    pi = np.asarray(pi)
    P = np.zeros((len(pi), len(pi)))
    P[pi, np.arange(len(pi))] = 1.0
    return P


# >>> act
def act(pi, Y):
    """Return P_pi @ Y along the first axis, i.e. Y'[pi[v]] = Y[v]."""
    Y = np.asarray(Y)
    out = np.empty_like(Y)
    out[np.asarray(pi)] = Y
    return out
# <<< act


def act_pairs(pi, Y):
    """Relabel an array indexed by ordered pairs: Y'[pi[i], pi[j]] = Y[i, j]."""
    inv = np.argsort(pi)
    return Y[np.ix_(inv, inv)]


# >>> relabel
def relabel(G, pi, pi_a):
    """The relabelled multigraph pi . G of Definition 4.2.

    Types and attributes travel with their vertices and arcs; the names of
    the relation types and the order of feature channels stay fixed.
    """
    pi = np.asarray(pi)
    pi_a = np.asarray(pi_a)
    return Multigraph(
        n=G.n,
        s=act(pi_a, pi[G.s]),
        t=act(pi_a, pi[G.t]),
        tau_v=act(pi, G.tau_v),
        tau_a=act(pi_a, G.tau_a),
        X=act(pi, G.X),
        XA=act(pi_a, G.XA),
        xG=G.xG.copy(),
    )
# <<< relabel


# ---------------------------------------------------------------------------
# Adjacency matrices


def relation_adjacency(G, num_rel, w=None):
    """Array of shape (num_rel, n, n); entry [r, v, u] sums the weights of the
    relation-r arcs u -> v (Definition 3.3)."""
    w = np.ones(G.m) if w is None else np.asarray(w, dtype=float)
    A = np.zeros((num_rel, G.n, G.n))
    np.add.at(A, (G.tau_a, G.t, G.s), w)
    return A


def adjacency(G, w=None):
    """A = sum_r A_r, with receiver rows."""
    num_rel = int(G.tau_a.max()) + 1 if G.m else 1
    return relation_adjacency(G, num_rel, w).sum(axis=0)


def degrees(A):
    """Weighted in- and out-degree vectors: D_in = diag(A 1), D_out = diag(A^T 1)."""
    return A.sum(axis=1), A.sum(axis=0)


# ---------------------------------------------------------------------------
# Constructors


def random_multigraph(rng, n, m, num_vtypes=2, num_rel=2, d_x=3, d_e=2, d_G=2):
    """A random multigraph that contains at least one loop and one pair of
    parallel arcs (so that the checks exercise both)."""
    assert m >= 3
    s = rng.integers(0, n, size=m)
    t = rng.integers(0, n, size=m)
    t[0] = s[0]  # a loop
    s[2], t[2] = s[1], t[1]  # a parallel arc
    return Multigraph(
        n=n,
        s=s,
        t=t,
        tau_v=rng.integers(0, num_vtypes, size=n),
        tau_a=rng.integers(0, num_rel, size=m),
        X=rng.normal(size=(n, d_x)),
        XA=rng.normal(size=(m, d_e)),
        xG=rng.normal(size=d_G),
    )


def from_edges(n, edges, X=None, d_x=1):
    """Undirected simple graph -> multigraph with two arcs per edge.

    Arc 2k goes u -> v and arc 2k+1 goes v -> u for the k-th edge (u, v).
    """
    s, t = [], []
    for u, v in edges:
        s += [u, v]
        t += [v, u]
    m = len(s)
    X = np.ones((n, d_x)) if X is None else np.asarray(X, dtype=float)
    return Multigraph(
        n=n,
        s=np.array(s, dtype=int),
        t=np.array(t, dtype=int),
        tau_v=np.zeros(n, dtype=int),
        tau_a=np.zeros(m, dtype=int),
        X=X,
        XA=np.zeros((m, 1)),
        xG=np.zeros(1),
    )


def cycle_edges(n):
    return [(i, (i + 1) % n) for i in range(n)]


def path_edges(n):
    return [(i, i + 1) for i in range(n - 1)]


def random_simple_edges(rng, n, p):
    """Erdos-Renyi edge list (u < v)."""
    return [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p]


def sym_adjacency(n, edges):
    A = np.zeros((n, n))
    for u, v in edges:
        A[u, v] = A[v, u] = 1.0
    return A


def knn_arcs(coords, k):
    """Arcs w -> v from each of the k nearest neighbours w of v (Euclidean).

    Ties have probability zero for coordinates drawn from a continuous law;
    with ties, the choice would depend on the storage order.
    """
    if not 0 <= k < len(coords):
        raise ValueError("require 0 <= k < n")
    D = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    s, t = [], []
    for v in range(len(coords)):
        for w in np.argsort(D[v])[:k]:
            s.append(int(w))
            t.append(v)
    return np.array(s, dtype=int), np.array(t, dtype=int)


def chain_arcs(n):
    """Arcs between consecutive STORAGE positions: i -> i+1 and i+1 -> i."""
    s = [i for i in range(n - 1)] + [i + 1 for i in range(n - 1)]
    t = [i + 1 for i in range(n - 1)] + [i for i in range(n - 1)]
    return np.array(s, dtype=int), np.array(t, dtype=int)

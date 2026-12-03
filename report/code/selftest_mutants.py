"""Mutation self-test: a check that cannot fail proves nothing.

Each mutant below breaks one detail of an implementation.  The check that
covers that detail must then FAIL.  Run:  python selftest_mutants.py
Exit status 1 if some mutant goes undetected.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import checks.check_part1  # noqa: E402,F401  (registers the checks)
from checks import _harness  # noqa: E402
from gnnfound import architectures as ar  # noqa: E402
from gnnfound import message_passing as mp  # noqa: E402


def outcome(label):
    for lab, _, fn in _harness.REGISTRY:
        if lab == label:
            return fn()[0]
    raise KeyError(label)


def mutant(module, name, replacement, label, description):
    original = getattr(module, name)
    setattr(module, name, replacement(original))
    try:
        caught = not outcome(label)
    finally:
        setattr(module, name, original)
    print(("CAUGHT  " if caught else "MISSED  ") + f"[{label}] {description}")
    return caught


def index_dependent(orig):
    def layer(G, H, phi, psi, num_rel, q, d_out):
        H_next, M = orig(G, H, phi, psi, num_rel, q, d_out)
        return H_next + 1e-3 * np.arange(G.n)[:, None], M

    return layer


def backtracking(orig):
    def B(s, t):
        m = len(s)
        out = np.zeros((m, m))
        for a in range(m):
            for b in range(m):
                if t[b] == s[a]:
                    out[a, b] = 1.0
        return out

    return B


def swapped_degrees(orig):
    def transitions(A):
        Tf, Tb = orig(A.T)  # forward and backward exchanged
        return Tf, Tb

    return transitions


def global_softmax(orig):
    def layer(A, H, W, a1, a2, slope=0.2, act=np.tanh):
        return orig(np.ones_like(A), H, W, a1, a2, slope, act)

    return layer


def coordinate_leak(orig):
    def layer(Hf, Pos, phi_e, phi_p, phi_h, kappa=None):
        H_next, P_next = orig(Hf, Pos, phi_e, phi_p, phi_h, kappa)
        return H_next + 1e-3 * Pos[:, :1], P_next

    return layer


def no_self_loops(orig):
    def operator(A):
        d = A.sum(axis=1)
        r = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
        return r[:, None] * A * r[None, :]

    return operator


if __name__ == "__main__":
    results = [
        mutant(mp, "mp_layer", index_dependent, "prop:typed-equivariance", "update depends on storage index"),
        mutant(ar, "nonbacktracking", backtracking, "sec:dmpnn", "B allows immediate reversals"),
        mutant(ar, "dcrnn_transitions", swapped_degrees, "sec:filters", "forward and backward transitions swapped"),
        mutant(ar, "gat_layer", global_softmax, "eq:gat-bound", "softmax over all vertices instead of N(v)"),
        mutant(ar, "egnn_layer", coordinate_leak, "prop:egnn-equivariance", "raw coordinates leak into features"),
        mutant(ar, "gcn_operator", no_self_loops, "eq:gcn", "GCN without self-loops"),
    ]
    print(f"{sum(results)} of {len(results)} mutants caught")
    sys.exit(0 if all(results) else 1)

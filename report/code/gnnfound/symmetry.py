"""Group elements and comparison helpers used by the checks."""

import numpy as np


def random_perm(rng, n):
    return rng.permutation(n)


def random_orthogonal(rng, d, det=None):
    """A Haar-distributed orthogonal d x d matrix; det = +1 or -1 if requested."""
    Q, R = np.linalg.qr(rng.normal(size=(d, d)))
    Q = Q * np.sign(np.diag(R))[None, :]
    if det is not None and np.sign(np.linalg.det(Q)) != det:
        Q[:, 0] = -Q[:, 0]
    return Q


def error_measures(reference, candidate):
    """Absolute infinity error, relative infinity error, and error/max(1,||ref||)."""
    a, b = np.asarray(reference, dtype=float), np.asarray(candidate, dtype=float)
    if a.shape != b.shape or not a.size or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("expected nonempty, finite arrays of the same shape")
    err = float(np.max(np.abs(a - b)))
    norm = float(np.max(np.abs(a)))
    return err, (err / norm if norm else (float('inf') if err else 0.0)), err / max(1., norm)


def binary64_equal(a, b):
    """Elementwise identity of native float64 bit patterns, including signed zeros."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != np.float64 or b.dtype != np.float64:
        raise ValueError("expected native float64 arrays of the same shape")
    return a.view(np.uint64) == b.view(np.uint64)


def dev(a, b):
    """Historical scaled deviation; do not call this ordinary relative error."""
    return error_measures(a, b)[2]


def induced_arc_perm(s, t, s_new, t_new, pi):
    """For graphs without parallel arcs: the arc permutation pi_A with
    (s_new, t_new)[pi_A[a]] = (pi[s[a]], pi[t[a]])."""
    index = {(int(u), int(v)): k for k, (u, v) in enumerate(zip(s_new, t_new))}
    return np.array([index[(int(pi[u]), int(pi[v]))] for u, v in zip(s, t)])

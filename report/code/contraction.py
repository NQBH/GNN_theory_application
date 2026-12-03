"""Fixed finite numerical diagnostic for distance to the invariant component space.
Compare scaled additive excess; a ratio is ill-conditioned when the bound vanishes.
This script uses a tolerance, not certified arithmetic or a universal proof."""
import numpy as np
rng = np.random.default_rng(7)
relu = lambda z: np.maximum(z, 0.0)
worst_excess, n_lambda_zero, trials = -np.inf, 0, 0
for trial in range(3000):
    sizes = list(rng.integers(2, 6, size=int(rng.integers(1, 4))))
    n = int(sum(sizes)); A = np.zeros((n, n)); start = 0; blocks = []
    for s in sizes:
        idx = list(range(start, start + s)); blocks.append(idx)
        for i in idx:
            for j in idx:
                if i < j and rng.random() < 0.5:
                    A[i, j] = A[j, i] = 1
        for i in range(start, start + s - 1):
            A[i, i + 1] = A[i + 1, i] = 1
        start += s
    selfloops = rng.random() < 0.7
    At = A + (np.eye(n) if selfloops else 0)
    dvec = At.sum(1); S = At / np.sqrt(np.outer(dvec, dvec))
    Q = np.zeros((n, len(blocks)))
    for k, idx in enumerate(blocks):
        v = np.zeros(n); v[idx] = np.sqrt(dvec[idx]); Q[:, k] = v / np.linalg.norm(v)
    P = Q @ Q.T; I = np.eye(n)
    lam = np.linalg.norm((I - P) @ S @ (I - P), 2)
    if lam < 1e-9: n_lambda_zero += 1
    d = 3; X = rng.normal(size=(n, d)); D = lambda Y: np.linalg.norm((I - P) @ Y)
    D0 = D(X); bound = D0
    for l in range(int(rng.integers(1, 6))):
        X = relu(S @ X); bound *= lam
        for h in range(int(rng.integers(1, 3))):
            W = rng.normal(size=(d, d)); X = relu(X @ W); bound *= np.linalg.norm(W, 2)
    scale = max(1.0, np.linalg.norm(X))
    worst_excess = max(worst_excess, (D(X) - bound) / scale)
    trials += 1
print(f"trials={trials}, numerically small lambda (<1e-9) cases={n_lambda_zero}, max (D(X^L)-bound)/scale = {worst_excess:.2e}")
print("PASS" if worst_excess <= 1e-9 else "FAIL")

raise SystemExit(0 if worst_excess <= 1e-9 else 1)

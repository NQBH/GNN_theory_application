"""Checks for Part I of the report (Sections 3-6).

Every check is registered with the label of the statement it supports and
returns (ok, detail).  Seeds are fixed, so the output is reproducible.
"""

import numpy as np

from checks._harness import check
from gnnfound import architectures as ar
from gnnfound import graphs as gr
from gnnfound import message_passing as mp
from gnnfound.symmetry import binary64_equal, error_measures, dev, induced_arc_perm, random_orthogonal, random_perm

TOL = 1e-10  # floating-point identities hold up to rounding (Remark 4.5)


# ---------------------------------------------------------------------------
# Section 4: message passing and symmetry


@check("prop:typed-equivariance", "typed message passing commutes with relabelling")
def typed_mpnn_equivariance():
    rng = np.random.default_rng(0)
    worst, bitwise, total = np.zeros(3), 0, 0
    for _ in range(100):
        n, m = int(rng.integers(2, 12)), int(rng.integers(3, 30))
        G = gr.random_multigraph(rng, n, m, num_vtypes=2, num_rel=3)
        net = mp.TypedMPNN(rng, 2, 3, 3, 2, 2, widths=[4, 5, 3], msg_widths=[6, 4])
        pi, pi_a = random_perm(rng, n), random_perm(rng, m)
        Hs, Ms = net.forward(G)
        Hs2, Ms2 = net.forward(gr.relabel(G, pi, pi_a))
        for H, H2 in zip(Hs, Hs2):
            worst = np.maximum(worst, error_measures(gr.act(pi, H), H2))
        for M, M2 in zip(Ms, Ms2):
            worst = np.maximum(worst, error_measures(gr.act(pi_a, M), M2))
        bitwise += int(np.sum(binary64_equal(gr.act(pi, Hs[-1]), Hs2[-1])))
        total += Hs[-1].size
    return worst[2] < TOL, (
        f"100 random multigraphs with loops, parallel arcs, 2 vertex types, "
        f"3 relations, depth 2: max absolute/relative/scaled {worst[0]:.4e}/{worst[1]:.4e}/{worst[2]:.4e}; "
        f"{bitwise}/{total} final binary64 patterns identical"
    )


@check("cor:heads", "vertex, arc, pair and graph heads inherit the symmetry")
def heads():
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(30):
        n, m = 9, 20
        G = gr.random_multigraph(rng, n, m, num_vtypes=2, num_rel=2)
        net = mp.TypedMPNN(rng, 2, 2, 3, 2, 2, widths=[4, 4, 4], msg_widths=[5, 5])
        fv = mp.init_mlp(rng, 4, 3)
        fa = mp.init_mlp(rng, 4 + 4 + 2, 2)
        zeta = [mp.init_mlp(rng, 4, 5) for _ in range(2)]
        rho = mp.init_mlp(rng, 5 + 2, 1)
        pi, pi_a = random_perm(rng, n), random_perm(rng, m)
        G2 = gr.relabel(G, pi, pi_a)
        H, H2 = net.forward(G)[0][-1], net.forward(G2)[0][-1]
        worst = max(worst, dev(gr.act(pi, mp.vertex_head(fv, H)), mp.vertex_head(fv, H2)))
        worst = max(worst, dev(gr.act(pi_a, mp.arc_head(fa, G, H)), mp.arc_head(fa, G2, H2)))
        worst = max(worst, dev(mp.graph_head(zeta, rho, G, H), mp.graph_head(zeta, rho, G2, H2)))

    # Pair head on a bipartite graph; the relabelling preserves the bipartition.
    nu, ni, dc = 5, 7, 2
    n = nu + ni
    pairs = [(u, nu + i) for u in range(nu) for i in range(ni) if rng.random() < 0.4]
    s = np.array([u for u, i in pairs] + [i for u, i in pairs])
    t = np.array([i for u, i in pairs] + [u for u, i in pairs])
    m = len(s)
    G = gr.Multigraph(
        n=n,
        s=s,
        t=t,
        tau_v=np.array([0] * nu + [1] * ni),
        tau_a=np.array([0] * len(pairs) + [1] * len(pairs)),
        X=rng.normal(size=(n, 3)),
        XA=rng.normal(size=(m, 2)),
        xG=rng.normal(size=2),
    )
    net = mp.TypedMPNN(rng, 2, 2, 3, 2, 2, widths=[4, 4, 4], msg_widths=[5, 5])
    fp = mp.init_mlp(rng, 4 + 4 + dc, 1)
    C = rng.normal(size=(nu, ni, dc))
    pu, pv = random_perm(rng, nu), random_perm(rng, ni)
    pi = np.concatenate([pu, nu + pv])
    G2 = gr.relabel(G, pi, random_perm(rng, m))
    C2 = np.empty_like(C)
    C2[np.ix_(pu, pv)] = C
    users, items = np.arange(nu), np.arange(nu, n)
    Y = mp.pair_head(fp, net.forward(G)[0][-1], users, items, C)
    Y2 = mp.pair_head(fp, net.forward(G2)[0][-1], users, items, C2)
    expected = np.empty_like(Y)
    expected[np.ix_(pu, pv)] = Y  # P_U Y P_I^T
    worst_pair = dev(expected, Y2)
    ok = worst < TOL and worst_pair < TOL
    return ok, (
        f"vertex/arc/graph heads on 30 multigraphs: max deviation {worst:.1e}; "
        f"pair head under a partition-preserving relabelling: {worst_pair:.1e}"
    )


@check("ex:invariance-not-injective", "mean pooling merges {x} and {x,x}; sum pooling separates them")
def pooling():
    rng = np.random.default_rng(2)
    x = rng.normal(size=4)
    one, two = x[None, :], np.stack([x, x])
    mean_merges = np.array_equal(one.mean(0), two.mean(0))
    sum_separates = not np.allclose(one.sum(0), two.sum(0))
    Z = rng.normal(size=(7, 4))
    p = rng.permutation(7)
    invariant = np.allclose(Z.mean(0), Z[p].mean(0)) and np.allclose(Z.sum(0), Z[p].sum(0))
    ok = mean_merges and sum_separates and invariant
    return ok, (
        f"both poolings invariant: {invariant}; mean({{x}}) = mean({{x,x}}): {mean_merges}; "
        f"sum separates: {sum_separates}"
    )


@check("ex:topk-ties", "no deterministic top-1 rule on tied interchangeable items is equivariant")
def topk_ties():
    rng = np.random.default_rng(3)
    # vertex 0 = user, vertices 1 = item a, 2 = item b, with identical attributes
    X = rng.normal(size=(3, 3))
    X[2] = X[1]
    XA = rng.normal(size=(4, 2))
    XA[1], XA[3] = XA[0], XA[2]
    G = gr.Multigraph(
        n=3,
        s=np.array([0, 0, 1, 2]),
        t=np.array([1, 2, 0, 0]),
        tau_v=np.array([0, 1, 1]),
        tau_a=np.array([0, 0, 1, 1]),
        X=X,
        XA=XA,
        xG=rng.normal(size=2),
    )
    sigma, sigma_a = np.array([0, 2, 1]), np.array([1, 0, 3, 2])  # swap a and b
    G_sigma = gr.relabel(G, sigma, sigma_a)
    automorphism = all(
        np.array_equal(getattr(G, f), getattr(G_sigma, f))
        for f in ("s", "t", "tau_v", "tau_a", "X", "XA", "xG")
    )
    net = mp.TypedMPNN(rng, 2, 2, 3, 2, 2, widths=[4, 4, 4], msg_widths=[5, 5])
    fp = mp.init_mlp(rng, 8, 1)
    H = net.forward(G)[0][-1]
    scores = mp.pair_head(fp, H, np.array([0]), np.array([1, 2]), np.zeros((1, 2, 0)))[0]
    tie = abs(scores[0] - scores[1])
    pick = 1 + int(np.argmax(scores))  # argmax breaks ties by storage order
    pick_on_relabelled = 1 + int(np.argmax(scores))  # sigma.G == G, same scores
    required = int(sigma[pick])  # what equivariance would demand
    ok = automorphism and tie < TOL and pick_on_relabelled != required
    return ok, (
        f"swap of a and b is an automorphism: {automorphism}; score gap {tie:.1e}; "
        f"argmax picks vertex {pick} on G and on sigma.G = G, equivariance requires {required}"
    )


# ---------------------------------------------------------------------------
# Section 3 and 4.2: construction, preprocessing, identity tables


@check("lem:composition", "kNN construction composes to an equivariant predictor; a storage-order chain does not")
def composition():
    rng = np.random.default_rng(4)
    n, k = 12, 3
    coords, x = rng.normal(size=(n, 2)), rng.normal(size=(n, 3))
    W = rng.normal(size=(3, 3))

    def predictor(c, xx, builder):
        s, t = builder(c)
        A = np.zeros((n, n))
        np.add.at(A, (t, s), 1.0)
        mean = (A @ xx) / np.maximum(A.sum(1), 1.0)[:, None]
        return np.tanh((xx + mean) @ W)

    def knn(c):
        return gr.knn_arcs(c, k)

    def chain(c):
        return gr.chain_arcs(len(c))

    pi = random_perm(rng, n)
    d_knn = dev(gr.act(pi, predictor(coords, x, knn)), predictor(gr.act(pi, coords), gr.act(pi, x), knn))
    d_chain = dev(
        gr.act(pi, predictor(coords, x, chain)), predictor(gr.act(pi, coords), gr.act(pi, x), chain)
    )
    return d_knn < TOL and d_chain > 1e-3, (
        f"kNN graph (k={k}): deviation {d_knn:.1e}; chain over storage order: deviation {d_chain:.2f}"
    )


@check("ex:identity-tables", "identity tables must be relabelled; invariant objective, non-invariant optimizer")
def identity_tables():
    rng = np.random.default_rng(5)
    n, d = 8, 3
    A = gr.sym_adjacency(n, gr.random_simple_edges(rng, n, 0.4))
    X, Theta = rng.normal(size=(n, 2)), rng.normal(size=(n, d))
    W = rng.normal(size=(2 + d, 4))

    def f(A_, X_, T_):
        return ar.gcn_layer(A_, np.concatenate([X_, T_], 1), W)

    def g(A_, X_, T_):  # reads the first row of the table
        return ar.gcn_layer(A_, np.concatenate([X_, np.broadcast_to(T_[0], (n, d))], 1), W)

    pi = random_perm(rng, n)
    P = gr.perm_matrix(pi)
    Ap, Xp = P @ A @ P.T, gr.act(pi, X)
    joint = dev(gr.act(pi, f(A, X, Theta)), f(Ap, Xp, gr.act(pi, Theta)))
    graph_only = dev(gr.act(pi, f(A, X, Theta)), f(Ap, Xp, Theta))
    first_row = dev(gr.act(pi, g(A, X, Theta)), g(Ap, Xp, gr.act(pi, Theta)))

    # Two entities, one-dimensional embeddings, J(theta) = (|theta|^2 - 1)^2.
    swap = np.array([1, 0])

    def J(v):
        return (v @ v - 1.0) ** 2

    invariant = all(abs(J(v) - J(v[swap])) < 1e-12 for v in rng.normal(size=(200, 2)))
    rule = np.array([1.0, 0.0])  # "return (1, 0) among the minimizers"
    rule_ok = J(rule) == 0.0 and not np.allclose(rule[swap], rule)

    def gd(init, steps=3000, lr=0.05):
        v = init.copy()
        for _ in range(steps):
            v = v - lr * 4.0 * (v @ v - 1.0) * v
        return v

    fixed_init = np.array([0.3, 0.1])  # the same vector whatever the labelling
    v_star = gd(fixed_init)
    gd_breaks = J(v_star) < 1e-12 and not np.allclose(v_star[swap], v_star)
    ok = joint < TOL and graph_only > 1e-3 and first_row > 1e-3 and invariant and rule_ok and gd_breaks
    return ok, (
        f"joint relabelling {joint:.1e}; graph only {graph_only:.2f}; first-row reader {first_row:.2f}; "
        f"J invariant: {invariant}; GD from a fixed initialization returns "
        f"({v_star[0]:.4f}, {v_star[1]:.4f}), whose swap is not a relabelled output"
    )


@check("ex:normalization-leakage", "whole-series standardization makes the input at time t depend on the future")
def leakage():
    rng = np.random.default_rng(16)
    T, n, t0 = 200, 4, 120
    Y = rng.normal(size=(T, n)).cumsum(0)

    def whole_series(Y_):
        return (Y_ - Y_.mean(0)) / Y_.std(0)

    def causal(Y_, t):
        past = Y_[: t + 1]
        return (past - past.mean(0)) / past.std(0)

    Y2 = Y.copy()
    Y2[-1] += 10.0  # change one reading long after the origin t0
    leak = float(np.max(np.abs(whole_series(Y)[t0] - whole_series(Y2)[t0])))
    no_leak = float(np.max(np.abs(causal(Y, t0)[t0] - causal(Y2, t0)[t0])))
    return leak > 1e-3 and no_leak == 0.0, (
        f"changing a reading at time {T - 1} moves the standardized input at t = {t0} by "
        f"{leak:.3f} (whole series) and by {no_leak:.1f} (statistics from data up to t)"
    )


# ---------------------------------------------------------------------------
# Section 5: architectures


@check("eq:gcn", "GCN equals typed message passing with loop arcs and arc attribute (d_t d_s)^(-1/2)")
def gcn_as_mpnn():
    rng = np.random.default_rng(6)
    worst = 0.0
    for _ in range(20):
        n = int(rng.integers(3, 15))
        edges = gr.random_simple_edges(rng, n, 0.3)
        A = gr.sym_adjacency(n, edges)
        H, W = rng.normal(size=(n, 4)), rng.normal(size=(4, 3))
        dense = ar.gcn_layer(A, H, W)
        G0 = gr.from_edges(n, edges, X=H)
        s, t, e = ar.gcn_normalized_arcs(n, G0.s, G0.t, np.ones(G0.s.size))
        G = gr.Multigraph(n, s, t, np.zeros(n, int), np.zeros(len(s), int), H, e[:, None], np.zeros(0))

        def phi(r, hr, hs, ea, xg):
            return ea * hs

        def psi(tau, h, mb, xg):
            return np.tanh(mb @ W)

        sparse, _ = mp.mp_layer(G, H, phi, psi, 1, 4, 3)
        worst = max(worst, dev(dense, sparse))
    return worst < TOL, f"20 random graphs: max deviation between dense GCN and message passing {worst:.1e}"


@check("sec:conv-attention", "GCN, GraphSAGE-mean, GAT, GIN and R-GCN layers are permutation equivariant")
def layer_equivariance():
    rng = np.random.default_rng(7)
    worst = {"GCN": 0.0, "SAGE": 0.0, "GAT": 0.0, "GIN": 0.0, "R-GCN": 0.0}
    for _ in range(30):
        n, d, d2 = int(rng.integers(3, 14)), 4, 3
        A = gr.sym_adjacency(n, gr.random_simple_edges(rng, n, 0.35))
        Ad = (rng.random((n, n)) < 0.3).astype(float) * rng.integers(1, 3, size=(n, n))
        Ar = (rng.random((2, n, n)) < 0.25).astype(float)
        H = rng.normal(size=(n, d))
        pi = random_perm(rng, n)
        P = gr.perm_matrix(pi)
        Hp = gr.act(pi, H)

        def rel(M):
            return P @ M @ P.T

        W, Ws = rng.normal(size=(d, d2)), rng.normal(size=(2 * d, d2))
        a1, a2 = rng.normal(size=d2), rng.normal(size=d2)
        mlp_p = mp.init_mlp(rng, d, d2)
        W0, Wr = rng.normal(size=(d, d2)), rng.normal(size=(2, d, d2))
        pairs = {
            "GCN": (ar.gcn_layer(A, H, W), ar.gcn_layer(rel(A), Hp, W)),
            "SAGE": (ar.sage_mean_layer(Ad, H, Ws), ar.sage_mean_layer(rel(Ad), Hp, Ws)),
            "GAT": (ar.gat_layer(Ad, H, W, a1, a2)[0], ar.gat_layer(rel(Ad), Hp, W, a1, a2)[0]),
            "GIN": (ar.gin_layer(Ad, H, 0.3, mlp_p), ar.gin_layer(rel(Ad), Hp, 0.3, mlp_p)),
            "R-GCN": (
                ar.rgcn_layer(Ar, H, W0, Wr),
                ar.rgcn_layer(np.stack([rel(Ar[0]), rel(Ar[1])]), Hp, W0, Wr),
            ),
        }
        for name, (out, out2) in pairs.items():
            worst[name] = max(worst[name], dev(gr.act(pi, out), out2))
    text = ", ".join(f"{k} {v:.1e}" for k, v in worst.items())
    return max(worst.values()) < TOL, f"30 random graphs each, max deviation: {text}"


@check("eq:gat-bound", "GAT coefficients satisfy alpha_vw >= exp(-2M)/|N(v)|; no bound uniform in the degree")
def gat_bound():
    rng = np.random.default_rng(8)
    min_ratio = np.inf
    for _ in range(2000):
        k, M = int(rng.integers(1, 60)), float(rng.uniform(0.1, 4.0))
        e = rng.uniform(-M, M, size=k)
        alpha = np.exp(e) / np.exp(e).sum()
        min_ratio = min(min_ratio, float(alpha.min() / (np.exp(-2 * M) / k)))
    # through the layer itself: M = max |e_vu| over the neighbourhood of v
    n = 30
    A = (rng.random((n, n)) < 0.4).astype(float)
    H = rng.normal(size=(n, 4))
    _, alpha, e = ar.gat_layer(A, H, rng.normal(size=(4, 3)), rng.normal(size=3), rng.normal(size=3))
    layer_ok = True
    for v in range(n):
        nb = np.nonzero(A[v] > 0)[0]
        if nb.size:
            M = np.max(np.abs(e[v, nb]))
            layer_ok &= bool(np.all(alpha[v, nb] >= np.exp(-2 * M) / nb.size * (1 - 1e-12)))
    equal = [1.0 / k for k in (1, 10, 100, 1000)]
    return min_ratio >= 1.0 - 1e-12 and layer_ok, (
        f"min alpha/bound over 2000 random neighbourhoods = {min_ratio:.3f} (>= 1); "
        f"bound holds inside gat_layer: {layer_ok}; equal scores give alpha = 1/k = {equal}"
    )


@check("eq:poly-filter", "polynomial filters: spatial = spectral form, relabelling, eigenbasis ambiguity on C6")
def spectral():
    rng = np.random.default_rng(9)
    n = 10
    S = ar.gcn_operator(gr.sym_adjacency(n, gr.random_simple_edges(rng, n, 0.4)))
    X, theta = rng.normal(size=(n, 3)), rng.normal(size=4)
    lam, U = np.linalg.eigh(S)
    spatial = ar.poly_filter(S, X, theta)
    spectral_form = U @ np.diag(np.polyval(theta[::-1], lam)) @ U.T @ X
    d_forms = dev(spatial, spectral_form)
    pi = random_perm(rng, n)
    P = gr.perm_matrix(pi)
    d_perm = dev(gr.act(pi, spatial), ar.poly_filter(P @ S @ P.T, gr.act(pi, X), theta))

    A6 = gr.sym_adjacency(6, gr.cycle_edges(6))
    lam6, U6 = np.linalg.eigh(A6)
    vals, counts = np.unique(np.round(lam6, 8), return_counts=True)
    spectrum = dict(zip(vals.tolist(), counts.tolist()))
    spectrum_ok = spectrum == {-2.0: 1, -1.0: 2, 1.0: 2, 2.0: 1}
    idx = np.nonzero(np.isclose(lam6, 1.0))[0]
    c, s_ = np.cos(0.7), np.sin(0.7)
    U6b = U6.copy()
    U6b[:, idx] = U6[:, idx] @ np.array([[c, -s_], [s_, c]])
    still_basis = dev(A6 @ U6b, U6b * lam6[None, :]) < TOL and dev(U6b.T @ U6b, np.eye(6)) < TOL
    X6, th = rng.normal(size=(6, 2)), rng.normal(size=3)
    filt = [Ub @ np.diag(np.polyval(th[::-1], lam6)) @ Ub.T @ X6 for Ub in (U6, U6b)]
    filter_same = dev(filt[0], filt[1]) < TOL
    feature_change = float(np.max(np.abs(U6[:, idx] - U6b[:, idx])))
    ok = d_forms < TOL and d_perm < TOL and spectrum_ok and still_basis and filter_same and feature_change > 0.1
    return ok, (
        f"spatial vs spectral {d_forms:.1e}; relabelling {d_perm:.1e}; C6 spectrum {spectrum}; "
        f"rotated eigenbasis leaves the filter unchanged but moves eigenvector features by {feature_change:.2f}"
    )


@check("sec:filters", "DCRNN: T_f = D_out^-1 A^T and T_b = D_in^-1 A; row sums, zero rows, relabelling")
def dcrnn():
    rng = np.random.default_rng(10)
    n = 9
    A = (rng.random((n, n)) < 0.35) * rng.uniform(0.5, 2.0, size=(n, n))
    np.fill_diagonal(A, 0.0)
    A[:, 0] = 0.0  # vertex 0 sends no arcs: zero row of T_f
    A[3, :] = 0.0  # vertex 3 receives no arcs: zero row of T_b
    Tf, Tb = ar.dcrnn_transitions(A)
    d_in, d_out = A.sum(1), A.sum(0)
    sums_ok = dev(Tf.sum(1), (d_out > 0).astype(float)) < TOL and dev(Tb.sum(1), (d_in > 0).astype(float)) < TOL
    zero_rows = not Tf[0].any() and not Tb[3].any()
    X = rng.normal(size=(n, 2))
    v = int(np.argmax(d_out))
    manual = sum(A[w, v] * X[w] for w in range(n)) / d_out[v]  # receivers of arcs leaving v
    average_ok = dev((Tf @ X)[v], manual) < TOL
    pi = random_perm(rng, n)
    P = gr.perm_matrix(pi)
    Tf2, Tb2 = ar.dcrnn_transitions(P @ A @ P.T)
    relabel_ok = dev(Tf2, P @ Tf @ P.T) < TOL and dev(Tb2, P @ Tb @ P.T) < TOL
    Wf = [rng.normal(size=(2, 3)) for _ in range(3)]
    Wb = [rng.normal(size=(2, 3)) for _ in range(3)]
    d_dc = dev(gr.act(pi, ar.diffusion_conv(A, X, Wf, Wb)), ar.diffusion_conv(P @ A @ P.T, gr.act(pi, X), Wf, Wb))
    ok = sums_ok and zero_rows and average_ok and relabel_ok and d_dc < TOL
    return ok, (
        f"row sums 1 or 0: {sums_ok}; zero rows where the degree vanishes: {zero_rows}; "
        f"row v of T_f X averages over arcs leaving v: {average_ok}; "
        f"T -> P T P^T: {relabel_ok}; diffusion convolution {d_dc:.1e}"
    )


@check("sec:lightgcn", "LightGCN: rank(Y) <= d at every depth; equivariance needs the table relabelled")
def lightgcn():
    rng = np.random.default_rng(11)
    nu, ni, d = 12, 15, 3
    R = (rng.random((nu, ni)) < 0.3).astype(float)
    n = nu + ni
    A = np.zeros((n, n))
    A[:nu, nu:], A[nu:, :nu] = R, R.T
    Theta = rng.normal(size=(n, d))
    ranks = []
    for L in (1, 2, 4, 8, 16):
        Y = ar.lightgcn_scores(A, Theta, np.full(L + 1, 1.0 / (L + 1)), nu)
        ranks.append(int(np.linalg.matrix_rank(Y, tol=1e-9)))
    pu, pv = random_perm(rng, nu), random_perm(rng, ni)
    pi = np.concatenate([pu, nu + pv])
    P = gr.perm_matrix(pi)
    alphas = np.full(4, 0.25)
    Y = ar.lightgcn_scores(A, Theta, alphas, nu)
    expected = np.empty_like(Y)
    expected[np.ix_(pu, pv)] = Y
    joint = dev(expected, ar.lightgcn_scores(P @ A @ P.T, gr.act(pi, Theta), alphas, nu))
    graph_only = dev(expected, ar.lightgcn_scores(P @ A @ P.T, Theta, alphas, nu))
    ok = max(ranks) <= d and joint < TOL and graph_only > 1e-3
    return ok, (
        f"d = {d}, ranks at depths 1, 2, 4, 8, 16: {ranks}; joint relabelling {joint:.1e}; "
        f"graph relabelled, table not: {graph_only:.2f}"
    )


@check("sec:dmpnn", "D-MPNN: loop form = matrix form with B; B is Hashimoto's matrix transposed; equivariance")
def dmpnn():
    rng = np.random.default_rng(12)
    edges = gr.cycle_edges(6) + [(0, 6), (3, 7)]  # a ring with two substituents
    n = 8
    G = gr.from_edges(n, edges, X=rng.normal(size=(n, 3)))
    s, t = G.s, G.t
    m = len(s)
    E = rng.normal(size=(m, 2))
    E[1::2] = E[0::2]  # both arcs of a bond carry the bond attribute
    h = 5
    Wi = rng.normal(size=(h, 3 + 2)) / 2
    Wm = rng.normal(size=(h, h)) / 3
    Wa = rng.normal(size=(4, 3 + h)) / 2  # W_a has d_x + h columns
    L = 3
    atoms1, arcs1 = ar.dmpnn_loop(G.X, E, s, t, Wi, Wm, Wa, L)
    atoms2, arcs2 = ar.dmpnn_matrix(G.X, E, s, t, Wi, Wm, Wa, L)
    d_forms = max(dev(atoms1, atoms2), dev(arcs1, arcs2))
    hashimoto = np.array(
        [[1.0 if (t[a] == s[b] and t[b] != s[a]) else 0.0 for b in range(m)] for a in range(m)]
    )
    B = ar.nonbacktracking(s, t)
    hashimoto_ok = np.array_equal(B, hashimoto.T)

    pi = random_perm(rng, n)
    edges2 = [(int(pi[u]), int(pi[v])) for u, v in edges]
    edges2 = [edges2[k] for k in rng.permutation(len(edges2))]  # shuffle the bond list too
    G2 = gr.from_edges(n, edges2, X=gr.act(pi, G.X))
    pi_a = induced_arc_perm(s, t, G2.s, G2.t, pi)
    atoms3, arcs3 = ar.dmpnn_matrix(G2.X, gr.act(pi_a, E), G2.s, G2.t, Wi, Wm, Wa, L)
    P, Pa = gr.perm_matrix(pi), gr.perm_matrix(pi_a)
    B2 = ar.nonbacktracking(G2.s, G2.t)
    J, J2 = ar.incoming_incidence(n, t), ar.incoming_incidence(n, G2.t)
    d_eq = max(dev(gr.act(pi, atoms2), atoms3), dev(gr.act(pi_a, arcs2), arcs3))
    matrices_ok = np.array_equal(B2, Pa @ B @ Pa.T) and np.array_equal(J2, P @ J @ Pa.T)
    readout = dev(atoms2.sum(0), atoms3.sum(0))
    ok = d_forms < TOL and hashimoto_ok and d_eq < TOL and matrices_ok and readout < TOL
    return ok, (
        f"loop vs matrix form {d_forms:.1e}; B = Hashimoto^T: {hashimoto_ok}; "
        f"B -> Pa B Pa^T and J_in -> P J_in Pa^T: {matrices_ok}; atom/arc states {d_eq:.1e}; "
        f"sum readout {readout:.1e}"
    )


@check("sec:higher-order", "pair-state layers with a triangular update are equivariant: H -> P H P^T per channel")
def tuple2():
    rng = np.random.default_rng(13)
    worst = 0.0
    for _ in range(20):
        n = int(rng.integers(2, 10))
        A = gr.sym_adjacency(n, gr.random_simple_edges(rng, n, 0.4))
        X = rng.normal(size=(n, 2))
        c = 4
        Wi = rng.normal(size=(2 + 4, c))
        W0, W1, W2, W3 = [rng.normal(size=(c, c)) / 2 for _ in range(4)]
        H = ar.tuple2_layer(ar.tuple2_init(A, X, Wi), W0, W1, W2, W3)
        pi = random_perm(rng, n)
        P = gr.perm_matrix(pi)
        H2 = ar.tuple2_layer(ar.tuple2_init(P @ A @ P.T, gr.act(pi, X), Wi), W0, W1, W2, W3)
        worst = max(worst, dev(gr.act_pairs(pi, H), H2))
    return worst < TOL, f"20 random graphs, n^2 pair states with diagonal and non-edge flags: max deviation {worst:.1e}"


@check("prop:egnn-equivariance", "EGNN layers are E(3)-equivariant (rotations and reflections) and permutation equivariant")
def egnn():
    rng = np.random.default_rng(14)
    dh, de = 3, 4
    phi_e = mp.init_mlp(rng, 2 * dh + 1, de)
    phi_p = mp.init_mlp(rng, de, 1)
    phi_h = mp.init_mlp(rng, dh + de, dh)
    w_pos = w_h = w_perm = 0.0
    for trial in range(50):
        n = int(rng.integers(2, 9))
        Hf, Pos = rng.normal(size=(n, dh)), rng.normal(size=(n, 3))
        R = random_orthogonal(rng, 3, det=1 if trial % 2 else -1)
        b = rng.normal(size=3)
        H1, P1 = ar.egnn_layer(Hf, Pos, phi_e, phi_p, phi_h)
        H2, P2 = ar.egnn_layer(Hf, Pos @ R.T + b, phi_e, phi_p, phi_h)
        w_pos, w_h = max(w_pos, dev(P1 @ R.T + b, P2)), max(w_h, dev(H1, H2))
        pi = random_perm(rng, n)
        H3, P3 = ar.egnn_layer(gr.act(pi, Hf), gr.act(pi, Pos), phi_e, phi_p, phi_h)
        w_perm = max(w_perm, dev(gr.act(pi, H1), H3), dev(gr.act(pi, P1), P3))
    ok = max(w_pos, w_h, w_perm) < TOL
    return ok, (
        f"50 point clouds, half with det R = -1: positions {w_pos:.1e}, features {w_h:.1e}, "
        f"relabelling {w_perm:.1e}"
    )


@check("ex:relu-not-equivariant", "componentwise ReLU breaks rotation equivariance; coordinate sums break translation invariance")
def relu_counterexample():
    v = np.array([1.0, 0.0, 0.0])
    R = np.diag([-1.0, -1.0, 1.0])  # rotation by pi about the third axis
    is_rotation = np.isclose(np.linalg.det(R), 1.0) and np.allclose(R.T @ R, np.eye(3))
    lhs, rhs = np.maximum(R @ v, 0.0), R @ np.maximum(v, 0.0)
    rng = np.random.default_rng(17)
    Pos = rng.normal(size=(5, 3))
    shift = Pos + np.array([1.0, 0.0, 0.0])
    perm_invariant = np.isclose(Pos[:, 0].sum(), Pos[rng.permutation(5), 0].sum())
    moved = shift[:, 0].sum() - Pos[:, 0].sum()
    ok = is_rotation and np.array_equal(lhs, np.zeros(3)) and np.array_equal(rhs, -v)
    ok = ok and perm_invariant and np.isclose(moved, 5.0)
    return ok, (
        f"ReLU(Rv) = {lhs.tolist()}, R ReLU(v) = {rhs.tolist()}; sum of first coordinates is "
        f"permutation invariant ({perm_invariant}) and moves by {moved:.1f} under a unit translation"
    )


@check("sec:egnn", "a chiral configuration and its mirror image: equal distances, opposite triple products")
def mirror_images():
    rng = np.random.default_rng(15)
    Pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    Mirror = Pos * np.array([1.0, 1.0, -1.0])

    def dist(Q):
        return np.sqrt(((Q[:, None] - Q[None]) ** 2).sum(-1))

    def vol(Q):
        return float(np.linalg.det(np.stack([Q[1] - Q[0], Q[2] - Q[0], Q[3] - Q[0]])))

    same_dist = dev(dist(Pos), dist(Mirror)) < TOL
    opposite = np.isclose(vol(Pos), -vol(Mirror)) and abs(vol(Pos)) > 1.0
    so3 = all(
        np.isclose(vol(Pos @ random_orthogonal(rng, 3, det=1).T + rng.normal(size=3)), vol(Pos))
        for _ in range(20)
    )
    improper = all(
        np.isclose(vol(Pos @ random_orthogonal(rng, 3, det=-1).T + rng.normal(size=3)), -vol(Pos))
        for _ in range(20)
    )
    Hf = np.eye(4)  # four distinct atom types
    phi_e, phi_p, phi_h = mp.init_mlp(rng, 9, 3), mp.init_mlp(rng, 3, 1), mp.init_mlp(rng, 7, 4)
    head1 = ar.egnn_layer(Hf, Pos, phi_e, phi_p, phi_h)[0].sum(0)
    head2 = ar.egnn_layer(Hf, Mirror, phi_e, phi_p, phi_h)[0].sum(0)
    o3_head_blind = dev(head1, head2) < TOL
    ok = same_dist and opposite and so3 and improper and o3_head_blind
    return ok, (
        f"distance matrices equal: {same_dist}; triple products {vol(Pos):.1f} and {vol(Mirror):.1f}; "
        f"SO(3) keeps the sign: {so3}; det -1 flips it: {improper}; "
        f"an O(3)-invariant EGNN head gives equal values: {o3_head_blind}"
    )


@check("rem:collapse", "A_r keeps arc weights but forgets parallel arcs: linear messages agree, others do not")
def collapse():
    h = np.array([[1.5, -0.5], [0.3, 0.2]])
    one = (np.array([0]), np.array([1]), np.array([2.0]))  # one arc 0 -> 1 of weight 2
    two = (np.array([0, 0]), np.array([1, 1]), np.array([1.0, 1.0]))  # two parallel arcs of weight 1

    def adjacency(s, t, w):
        A = np.zeros((2, 2))
        np.add.at(A, (t, s), w)
        return A

    def aggregate(s, t, w, f):
        out = np.zeros_like(h)
        np.add.at(out, t, f(w)[:, None] * h[s])
        return out

    same_A = np.array_equal(adjacency(*one), adjacency(*two))
    linear = np.array_equal(aggregate(*one, lambda w: w), aggregate(*two, lambda w: w))
    square = aggregate(*one, lambda w: w**2)[1, 0], aggregate(*two, lambda w: w**2)[1, 0]
    count = aggregate(*one, np.ones_like)[1, 0], aggregate(*two, np.ones_like)[1, 0]
    ok = same_A and linear and square[0] != square[1] and count[0] != count[1]
    return ok, (
        f"same A: {same_A}; linear messages agree: {linear}; messages w^2 h give "
        f"{square[0]:.2f} vs {square[1]:.2f}; counting messages give {count[0]:.1f} vs {count[1]:.1f}"
    )


@check("prop:pl-not-injective", "sums of a piecewise-linear (ReLU) map collide on {x+d, x-d} and {x, x}")
def pl_not_injective():
    rng = np.random.default_rng(18)
    d, q, hidden = 3, 4, 32
    W1, b1 = rng.normal(size=(d, hidden)), rng.normal(size=hidden)
    W2, b2 = rng.normal(size=(hidden, q)), rng.normal(size=q)

    def F(x):  # a ReLU network R^3 -> R^4
        return np.maximum(x @ W1 + b1, 0.0) @ W2 + b2

    def pattern(x):
        return (x @ W1 + b1) > 0

    x = rng.normal(size=d)
    pre = x @ W1 + b1
    # step small enough that no unit changes sign: x +- delta stay in x's linear region
    margin = np.min(np.abs(pre)) / (np.linalg.norm(W1, axis=0).max() * 2.0)
    direction = rng.normal(size=d)
    delta = margin * direction / np.linalg.norm(direction)
    same_region = np.array_equal(pattern(x), pattern(x + delta)) and np.array_equal(pattern(x), pattern(x - delta))
    collision = dev(F(x + delta) + F(x - delta), 2.0 * F(x))
    distinct = np.linalg.norm(delta) > 0.0
    # the identity map (first GIN layer) collides exactly
    first_layer = np.array_equal((x + delta) + (x - delta), 2.0 * x) or dev((x + delta) + (x - delta), 2.0 * x) < TOL
    ok = same_region and distinct and collision < TOL and first_layer
    return ok, (
        f"|delta| = {np.linalg.norm(delta):.2e}, activation pattern unchanged: {same_region}; "
        f"F(x+d)+F(x-d) vs 2F(x): {collision:.1e}; identity map: collision {first_layer}"
    )

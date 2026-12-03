"""Exact finite checks of scalar quotient error for a row-stochastic kernel.

Run: python3 -B quotient_check.py
No input, random seeds or third-party packages. Small finite tests, not a proof.
All score and radius comparisons are made as scaled integers. Fractions are
used to expose only the final comparison; no tolerance is used.
"""
from fractions import Fraction
from itertools import product
import platform


def weak_rows(n, d):
    """Integer rows of width n with nonnegative entries and row sum d."""
    if n == 1:
        yield (d,)
        return
    for t in range(d + 1):
        yield from ((t, *v) for v in weak_rows(n - 1, d - t))


def all_partitions(n):
    """Restricted growth strings enumerate each unlabeled partition once."""
    def rec(prefix):
        if len(prefix) == n:
            yield prefix
            return
        for x in range(max(prefix) + 2):
            yield from rec((*prefix, x))
    yield from rec((0,))


def profiles(p, part):
    # Row i receives from column j; compute its mass in each input cell.
    return tuple(tuple(sum(row[j] for j, cell in enumerate(part) if cell == a)
                       for a in range(max(part) + 1)) for row in p)


def predicted(q, part, d):
    """Diameter formula, including self-pairs in singleton blocks."""
    l1 = max(sum(abs(x-y) for x, y in zip(u, v))
             for i, u in enumerate(q) for j, v in enumerate(q)
             if part[i] == part[j])
    return Fraction(l1, 4*d)


def optimum_on_grid(q, part, d, granularity):
    """Direct search over signals and all necessary scalar block centers.

    A signal entry is a multiple of 1/g. The scores are multiples of 1/(d*g).
    The center of any shortest interval covering these scores lies on the finer
    1/(2*d*g) grid. We search every center, without using TV or a radius formula.
    """
    g = granularity
    cells = [tuple(j for j, b in enumerate(part) if b == a)
             for a in sorted(set(part))]
    scale = 2*d*g
    worst = 0
    for z in product(range(g+1), repeat=len(q[0])):
        scores = [2*sum(w*h for w, h in zip(row, z)) for row in q]
        radius = max(min(max(abs(scores[i]-c) for i in cell)
                         for c in range(scale+1)) for cell in cells)
        worst = max(worst, radius)
    return Fraction(worst, scale)


def main():
    n, d = 3, 2
    rows = tuple(weak_rows(n, d))
    parts = tuple(all_partitions(n))
    matrix_count = panel_count = exact_count = 0
    histogram = {}
    for p in product(rows, repeat=n):
        matrix_count += 1
        for part in parts:
            q = profiles(p, part)
            value = predicted(q, part, d)
            # Boolean signals already attain the theoretical maximum;
            # also check interior signals on all ternary grids.
            assert optimum_on_grid(q, part, d, 1) == value
            assert optimum_on_grid(q, part, d, 2) == value
            # Build Q directly from one receiving row of each cell and check
            # each indicator of an input cell against the original matrix P.
            reps = [part.index(a) for a in range(max(part)+1)]
            quotient = [q[j] for j in reps]
            commutes = all(sum(row[j] for j in range(n) if part[j] == a)
                           == quotient[part[i]][a]
                           for i, row in enumerate(p)
                           for a in range(len(reps)))
            assert commutes == (value == 0)
            exact_count += int(commutes)
            histogram[value] = histogram.get(value, 0) + 1
            panel_count += 1
    # Single nontrivial receiving cell of size 3 with three possible input cells.
    # Such profiles always extend to full five-vertex matrices (add two singletons).
    d = 3
    tris = 0
    for q in product(tuple(weak_rows(3, d)), repeat=3):
        assert optimum_on_grid(q, (0,0,0), d, 1) == predicted(q, (0,0,0), d)
        tris += 1
    e = ((3,0,0), (0,3,0), (0,0,3))
    adaptive = optimum_on_grid(e, (0,0,0), 3, 1)
    # Test the fixed stochastic center on the denominator-3 grid; the proof
    # in the audit shows the same optimum over the continuous simplex.
    fixed = min(max(Fraction(sum(abs(a-b) for a,b in zip(v,z)),6)
                    for v in e) for z in weak_rows(3,3))
    assert (adaptive, fixed) == (Fraction(1,2), Fraction(2,3))
    print("Python", platform.python_version(), "(standard library; all comparisons exact)")
    print("3-vertex denominator-2 stochastic matrices:", matrix_count)
    print("set partitions per matrix:", len(parts), "; matrix/partition instances:", panel_count)
    print("signals per cell: Boolean and {0,1/2,1}; commute with quotient:", exact_count)
    print("instance counts by optimum:", ", ".join(f"{v}: {histogram[v]}" for v in sorted(histogram)))
    print("additional denominator-3 ordered triples of three-cell profiles:", tris)
    print("three simplex vertices: adaptive radius", adaptive, "; best fixed stochastic row", fixed)
    print("All exact comparisons passed.")


if __name__ == "__main__":
    main()

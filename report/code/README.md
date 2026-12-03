# Computational companion to Graph Neural Networks: Theory and Applications

Use Python 3 with NumPy for the architecture and contraction examples; the native cross-check and rational demonstrations require only the Python standard library plus a C and C++ compiler. Tested on Python 3.12.14, NumPy 2.3.5, GCC/G++ 14.2.0 (Debian). The core checks require no GPU, data download or training. The separate ESOL analysis requires RDKit and a checksum-pinned CSV; see [ESOL_README.md](ESOL_README.md). Numerical outputs below are examples or diagnostics.

Run the complete dataset-free suite from this directory:

    python3 -B verify.py

The driver uses the current Python, NumPy, a single BLAS thread and a temporary directory for the native executables. For the independently checkable native examples alone, run `python3 -B crosscheck.py` (standard-library Python, GCC-compatible C and C++ drivers). For the propagation quotient or Hamming codebook calculations alone, use `python3 -B quotient_check.py` or `python3 -B cut_oracle.py`. The optional measured-data calculation is separate.

The compiler flags default to `-std=c23` and `-std=c++2c`. Select compiler executables with CC/CXX; the variables CSTD/CPPSTD can specify a single equivalent vendor spelling, e.g. `CPPSTD=-std=c++26` for compilers supporting it. There is no fallback. On the actual GCC 14.2 installation, the C23 driver reported `__STDC_VERSION__=202000L`; G++ reported `__cplusplus=202400L`, `__cpp_static_assert=202306L`. Every C++ program requires the C++26 language feature for user-generated static-assert diagnostics (P2741R3). The WL implementation uses ranges and a span to sort only the neighbour suffix, leaving the centre colour intact. The C23 program uses checked multiplication/addition from `<stdckdint.h>` and the native bool keyword. GCC macros describe the implemented subset; no claim of complete future or current ISO conformance is intended.

| File | Quantity |
|---|---|
| gnnfound/{graphs,message_passing,symmetry}.py | Relabelled arcs, receiver-row adjacency, typed sum messages, heads |
| gnnfound/architectures.py | Dense reference operators, including LightGCN scores, diffusion filters, directed simple molecular bonds and complete point clouds; these are not paper training pipelines |
| checks/check_part1.py, selftest_mutants.py | Numerical architecture fixtures and six adverse modifications |
| boundary_checks.py | Direct values for a parallel-arc relation mean, a singleton EGNN, and k=0 construction |
| regression_checks.py, native_boundaries.py | Signed-zero and error-definition controls, weighted GCN arc fixtures, decimal input boundaries and extreme signed sums |
| contraction.py | Fixed-seed floating-point test of bias-free propagation; excess divided by max(1,output norm) |
| native/incoming.c | Integer typed aggregation on directed arc streams |
| native/wl.cpp | Joint exact interning of local vertex and correlated ordered-pair colours for pairs of undirected simple graphs |
| native/lipschitz.cpp | Exact scalar Lipschitz fit, minimum worst absolute error, witness pair and fitted vector |
| native/modern.hpp | Bounded decimal tokenizer and compile-time dialect/feature and integer-width checks shared by the C++ programs |
| crosscheck.py, panel_oracle.py | Build the three native programs; independent matrix, signature and exact continuous-feasibility checks |
| cut_oracle.py | Exhaustive one-bit codebook minima for binary words of lengths 1 through 5 |
| quotient_check.py | Exact small-matrix exhaustive checks for stochastic propagation through a partition |
| verify.py | Executes the dataset-free suite; errors give a nonzero exit |
| examples.py | Forced vs optional matching on atom masses, horizon-specific observed-label MAE, historical-surrogate vs future ranking, and micro vs group errors |

**Numerical conventions.** For nonempty finite reference and candidate arrays with identical shapes, the equivariance fixture reports the maxima across layers and graph instances of absolute maximum-entry error, ordinary relative error (absolute error divided by the reference maximum magnitude), and scaled error (division by the larger of one and that magnitude). Against a zero reference the ordinary relative error is zero for an exact match and infinity otherwise. The untyped historical diagnostic named `dev` uses the scaled expression. Final binary64 entries are compared as raw 64-bit patterns; a signed-zero fixture prevents replacement with numeric equality. The sparse GCN helper accepts a **symmetric** nonnegative weighted input for the undirected GCN interpretation (symmetry is a caller assumption). The caller supplies both orientations and any original loop once per occurrence; the helper adds one unit loop per vertex. Parallel weights are additive. We assume representable finite arithmetic for these examples. `graph_trace` requires a nonnegative integral depth and rejects booleans.

**Native token grammar.** Whitespace-separated, optionally signed decimal integers, each at most 63 bytes including its sign. Extra tokens, embedded NULs, joined fields, missing tokens and out-of-range values are rejected. The three programs run under the default C locale.

**Arc input.** First n m R; next n signed integer states; then m rows sender receiver relation weight, zero-based indices. 1 <= n <= 4096, 0 <= m <= 100000, 1 <= R <= 32, states and weights in [-10000,10000]. Example:

    cc -std=c23 -O2 -Wall -Wextra -Wpedantic -Werror native/incoming.c -o incoming
    printf '3 4 2\n1 2 4\n0 1 0 3\n0 1 0 3\n1 1 1 2\n1 2 0 -1\n' | ./incoming

Rows: (0,0), (6,4), (-2,0). Parallel arcs count separately. Malformed or out-of-bound input is rejected.

**Refinement input.** First number of rounds L (0..12); then two undirected graphs, each n m followed by m distinct unordered edge pairs on vertices 0..n−1 without loops (1 <= n <= 32). One row per round: t equality-of-vertex-histograms equality-of-correlated-pair-histograms, where 1 means equal. Self, edge and nonedge are distinct initial pair colours; the two graph orders may differ. Example:

    c++ -std=c++2c -O2 -Wall -Wextra -Wpedantic -Werror native/wl.cpp -o wl
    printf '1\n2 1\n0 1\n2 0\n' | ./wl

Expected rows: (0,1,0), (1,0,0). For two graphs of order at most n, the pair routine visits O(n^3) replacements per round; sorting and exact dictionary comparisons cost additional time, and storing full keys can require O(n^3) integers plus container overhead. No sparse-WL complexity or runtime advantage is claimed.

**Minimax panel input.** First `n p q` for Lipschitz constant K=p/q (1 ≤ n ≤ 64; 0 ≤ p ≤ 1,000,000; 1 ≤ q ≤ 1,000,000). Follow with n signed integer labels (absolute value ≤ 1,000,000) and an n-by-n integer matrix (entries in [0,1,000,000]). A pseudometric is required; negative entries, asymmetry, a nonzero diagonal, or failure of the triangle inequality are rejected. Distinct records may have zero distance. No rounding or sampling of decoder values is used. Output: reduced rational minimum radius, indices of a lower-bound witness (zero-based; self-pair for radius zero), and one reduced rational fitted value per record.

    c++ -std=c++2c -O2 -Wall -Wextra -Wpedantic -Werror native/lipschitz.cpp -o panel
    printf '3 1 1\n0 2 5\n0 0 1\n0 0 1\n1 1 0\n' | ./panel

The radius is 2, records 0 and 2 witness it, and the fitted vector is (2,2,3). Changing the first line to `3 3 1` gives radius 1 with fit (1,1,4). The program uses signed 64-bit integers: the positive pair deficit in q-scaled units is at most 2·10^12, and the candidate fitted-value numerators on denominator 2q have magnitude at most 6·10^12. Validating all triangle inequalities costs O(n³); after validation, the certificate takes O(n²) arithmetic operations plus O(n) fraction reductions. The distance matrix occupies O(n²) space. These bounded-word costs do not assert a bound for arbitrary input precision.

The Python panel oracle verifies the returned witness and every fitted inequality, then independently tests feasibility over **real** decoded scores, using constraints on differences. It exhausts all directed simple cycles on a graph having one vertex per record plus an anchor. Negative weight forbids a potential; if none exists, shortest-path potentials (with a zero-cost auxiliary source) give a feasible assignment. For strictly smaller error, an anchor edge carries the pair (ordinary rational weight, −1), interpreted lexicographically; finitely many nonnegative cycle sums permit a common sufficiently small positive perturbation precisely when no lexicographically negative cycle exists. Thus the check rules out errors strictly smaller than the proposed radius, without assuming the pair formula or imposing a grid on the predictions. The exhaustive input family consists of 19 labelled pseudometrics of orders 1, 2 and 3 with entries 0,1,2, all response vectors in {−1,0,1} and K in {0,1/2,1}. This yields 1,305 panels. Five other panels cover the report's worked example and numerical extremes, and six malformed inputs are checked for rejection. Factorial cycle enumeration is intended only as a tiny independent oracle.

**Conventions and provenance.** The project incorporates the supplied user audit's R1 NumPy files with narrow changes: count incoming relation arcs including multiplicity in R-GCN, validate k and return integer empty indices in kNN, handle singleton point clouds, and reject a run that finds no checks. Use nonempty graphs for graph-level heads; non-backtracking examples use simple bonds in both orientations; dense GAT/GraphSAGE treat coincident arcs as one support entry. A kNN cutoff tie may depend on array index. The contraction diagnostic adapts the user's verify_contraction.py; boundary_checks.py, native/*, crosscheck.py and examples.py were prepared for this report. Historical R2 logs are not the execution record for these programs.


**Exact finite transport.** finite_transport.py accepts nonnegative rational atomic masses and ground costs in its transport function; supply integer or Fraction inputs, not approximations to decimal data. Multiply by the least common denominator of the masses, then replicate units. Dummy zero-cost rows can complete the rectangular matching of all smaller-side units to a square balanced assignment, charging the unmatched-unit price separately. A fractional assignment is a convex combination of permutation assignments (the doubly stochastic matrix theorem); hence its linear optimum has an integral representative. Splitting atoms into identical equal-mass copies does not change the fractional optimum, since plans project by summation and lift by proportional splitting within copies. The bit-mask dynamic program minimizes over injections and divides by the mass denominator. The largest side is limited to ten units; beyond that bound the implementation refuses the instance. With B larger-side units, the recursion visits at most 2^B subsets, considers at most B extensions per subset, and uses exact rational arithmetic; those are combinatorial counts, not a bit-complexity guarantee. The optional-deletion reduction used in code follows the proof in the report. In graph_trace the outer probability coupling stays balanced and its ground cost stays *uncapped*. The finite check uses every ordered triple of the eight labelled graphs with two vertices, no edge or its single edge, and labels in {-1,1}; duplicate isomorphism types are deliberately retained.

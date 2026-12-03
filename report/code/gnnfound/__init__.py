"""gnnfound: small NumPy implementations accompanying the report
"Graph Neural Networks: Mathematical Foundations, Architectural Comparisons,
and Applications".

Modules
-------
graphs           multigraphs, adjacency with receiver rows, relabellings
message_passing  typed message passing (Definition 4.1) and heads
architectures    GCN, GraphSAGE, GAT, GIN, R-GCN, filters, DCRNN diffusion,
                 LightGCN, D-MPNN, 2-tuple layers, EGNN
symmetry         permutations, orthogonal matrices, comparison helpers
"""

__all__ = ["graphs", "message_passing", "architectures", "symmetry"]

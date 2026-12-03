"""Exact small rational transport for teaching the recursively lifted costs.

Integer counts denote units of a common rational mass; maximum larger-side
count 10. At a lift optional deletion costs 1 on either side. Graph readout
moves all probability mass at the untruncated ground cost.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import lcm
from operator import index


def transport(mass_a, mass_b, costs, optional=False):
    a,b=list(map(F,mass_a)),list(map(F,mass_b))
    if any(x<0 for x in a+b) or len(costs)!=len(a) or any(len(r)!=len(b) for r in costs):
        raise ValueError('nonnegative masses and correctly shaped cost required')
    if any(F(v)<0 for r in costs for v in r):raise ValueError('negative cost')
    den=lcm(*(v.denominator for v in a+b))
    if max(sum(a),sum(b))*den>10:raise ValueError('more than ten mass units')
    left=[i for i,s in enumerate(a) for _ in range(int(s*den))]
    right=[j for j,s in enumerate(b) for _ in range(int(s*den))]
    c=[[min(F(2),F(v)) if optional else F(v) for v in r] for r in costs]
    if len(left)>len(right):
        left,right=right,left
        c=list(zip(*c))
    @lru_cache(maxsize=None)
    def assign(i,used):
        if i==len(left):return F(0)
        return min(c[left[i]][j]+assign(i+1,used|1<<k) for k,j in enumerate(right)
                   if not used>>k & 1)
    return (assign(0,0)+len(right)-len(left))/den


def graph_trace(G,H,L,optional):
    """Each graph: (simple undirected 0/1 adjacency, rational scalar labels).
    Also works on nonnegative weighted adjacencies with row sums <= graph order."""
    if isinstance(L, bool): raise ValueError('nonnegative integer depth required')
    try: L = index(L)
    except TypeError as exc: raise ValueError('nonnegative integer depth required') from exc
    if L < 0: raise ValueError('nonnegative integer depth required')
    A,x=G; B,y=H; n,m=len(x),len(y)
    for M,size in ((A,n),(B,m)):
        if size<1 or len(M)!=size or any(len(row)!=size or any(F(a)<0 for a in row)
                       or sum(map(F,row))>size for row in M):raise ValueError('invalid adjacency')
    D=[[abs(F(i)-F(j)) for j in y] for i in x]
    vals=[]
    for t in range(L+1):
        vals.append(transport([F(1,n)]*n,[F(1,m)]*m,D))
        if t<L:
            D=[[D[i][j]+transport([F(a)/n for a in A[i]],[F(b)/m for b in B[j]],D,optional)
                for j in range(m)] for i in range(n)]
    return vals


def main():
    from examples import triangle_example
    K=[[0,1],[1,0]];E=[[0,0],[0,0]]
    graphs=[(K,[1,1]),(E,[0,0]),(K,[-1,-1])]
    for bad in (-1, 1.5, True):
        try: graph_trace(graphs[0],graphs[2],bad,True)
        except ValueError: pass
        else: raise AssertionError(('invalid depth accepted',bad))
    for opt in (False,True):
        traces=[graph_trace(graphs[i],graphs[j],3,opt) for i,j in ((0,2),(0,1),(1,2))]
        if list(zip(*traces))!=triangle_example(3,optional=opt):raise AssertionError('trace')
    # Triangle test: all ordered triples of the small corpus; a complete check
    # on this corpus only. Each graph is either edgeless or K2, scalar +/-1.
    graphs=[(a,[x,y]) for a in (K,E) for x in (-1,1) for y in (-1,1)]
    d=[[graph_trace(g,h,2,True)[2] for h in graphs] for g in graphs]
    count=0
    for i in range(8):
        for j in range(8):
            for k in range(8):
                if d[i][k]>d[i][j]+d[j][k]:raise AssertionError('triangle')
                count+=1
    print('General rational assignment DP: three invalid depths rejected; worked traces to depth 3 agree;'
          f' {count} ordered triangle tests passed on 8 labelled graphs at depth 2.')


if __name__=='__main__':main()

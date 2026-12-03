"""Independent exact panel test: enumerate simple cycles, never optimize the pair formula.

Use a difference-constraint graph on n fitted values and one origin; an edge u->v
with weight c imposes f[v]-f[u]<=c. Closed constraints are feasible iff every
directed cycle has nonnegative weight. Strict response bounds can be represented
by (c,-1) with lexicographic order: a common small positive epsilon exists iff
each simple cycle has nonnegative lexicographic total. All simple cycles are
enumerated on the tiny declared corpus. Comparing feasible closed with infeasible
strict radius checks continuous real-valued optimality, not just a grid of fits.
"""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from subprocess import run


def feasible(d,y,K,r,strict=False):
    n=len(y); root=n
    # All costs share a common denominator; Python Fraction keeps exact arithmetic.
    edges={(i,j):(K*d[i][j],0) for i in range(n) for j in range(n) if i!=j}
    sign=-int(strict)
    for i,t in enumerate(y):
        edges[root,i]=(t+r,sign);edges[i,root]=(r-t,sign)
    for size in range(2,n+2):
        for vertices in combinations(range(n+1),size):
            # Cyclic rotation is irrelevant; either orientation can be an obstruction.
            for tail in permutations(vertices[1:]):
                path=(vertices[0],)+tail
                costs=[edges[u,v] for u,v in zip(path,path[1:]+path[:1])]
                if (sum(x for x,_ in costs),sum(z for _,z in costs))<(0,0):return False
    return True


def case(program,y,d,K):
    n=len(y)
    raw=f'{n} {K.numerator} {K.denominator}\n'+' '.join(map(str,y))+'\n'+''.join(
        ' '.join(map(str,row))+'\n' for row in d)
    proc=run([program],input=raw,text=True,capture_output=True,check=True)
    rad, wit, fit=(line.split() for line in proc.stdout.splitlines())
    if not (len(rad)==2 and len(wit)==3 and len(fit)==n+1 and
            [rad[0],wit[0],fit[0]]==['radius','witness','fit']):raise AssertionError(proc.stdout)
    r=F(rad[1]); i,j=map(int,wit[1:]); z=list(map(F,fit[1:]))
    # Validate every proposed certificate independently of how it was constructed.
    if not (0<=i<n and 0<=j<n and r>=0 and abs(y[i]-y[j])-K*d[i][j]==2*r and
            all(abs(z[a]-z[b])<=K*d[a][b] for a in range(n) for b in range(n)) and
            max(abs(v-t) for v,t in zip(z,y))==r):raise AssertionError((y,d,K,proc.stdout))
    if not feasible(d,y,K,r) or feasible(d,y,K,r,strict=True):
        raise AssertionError(('continuous optimum disproved',y,d,K,proc.stdout))
    return r,z


def check_panels(program):
    ks=(F(0),F(1,2),F(1)); count=0; shapes=0
    for n in range(1,4):
        pairs=list(combinations(range(n),2))
        for ds in product(range(3),repeat=len(pairs)):
            d=[[0]*n for _ in range(n)]
            for (i,j),v in zip(pairs,ds):d[i][j]=d[j][i]=v
            if any(d[i][j]>d[i][k]+d[k][j] for i,j,k in product(range(n),repeat=3)):continue
            shapes+=1
            for y in product((-1,0,1),repeat=n):
                for K in ks:case(program,y,d,K); count+=1
    d=[[0,0,1],[0,0,1],[1,1,0]]
    for K,expect in [(F(0),F(5,2)),(F(1),F(2)),(F(3),F(1)),(F(3,2),F(7,4))]:
        actual,z=case(program,[0,2,5],d,K)
        if actual!=expect:raise AssertionError((actual,expect))
    # The radius and extremal signed labels stress the documented integer envelope.
    case(program,[-10**6,10**6],[[0,0],[0,0]],F(999999,1000000))
    invalid=['0 0 1','1 0 0 0 0','1 1 1 2 1','2 1 1 0 1 0 1 2 0',
             '3 1 1 0 0 0 0 1 3 1 0 1 3 1 0','1 0 1 0 0 extra']
    for raw in invalid:
        p=run([program],input=raw,text=True,capture_output=True)
        if p.returncode!=2 or p.stdout:raise AssertionError(('invalid input accepted',raw,p))
    return {'pseudometric_matrices':shapes,'exhaustive_panels':count,'additional_panels':5,
            'malformed_rejected':len(invalid)}

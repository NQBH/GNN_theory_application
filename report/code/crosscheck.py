"""Compare compiled integer algorithms against structurally different Python oracles."""
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path
import os, random, subprocess, tempfile, sys

HERE=Path(__file__).resolve().parent
rng=random.Random(20261201)


def run(cmd,data=None):
    p=subprocess.run(cmd,cwd=HERE,input=data,text=True,capture_output=True,check=True)
    return p.stdout


def compare(actual,expected):
    if actual!=expected:raise AssertionError((actual,expected))


def check_arcs(program):
    checks=0
    # Covers empty arc sets, signed weights, loops and duplicates. Inputs bounded
    # as in C. Dense receiver-row integer matrix is the independent oracle.
    for n in range(1,9):
        for rep in range(8):
            r=3;x=[rng.randrange(-4,5) for _ in range(n)]
            arcs=[(rng.randrange(n),rng.randrange(n),rng.randrange(r),rng.randrange(-3,4))
                  for _ in range(rep*2)]
            if arcs:arcs += [arcs[0],(0,0,0,1)]
            dense=[[[0]*n for _ in range(n)] for _ in range(r)]
            for s,t,k,w in arcs:dense[k][t][s]+=w
            expected=[[sum(a*b for a,b in zip(dense[k][t],x)) for k in range(r)] for t in range(n)]
            pi=list(range(n));rng.shuffle(pi)
            for perm in (list(range(n)),pi):
                y=[0]*n;oracle=[None]*n
                for v in range(n):y[perm[v]]=x[v];oracle[perm[v]]=expected[v]
                raw=f'{n} {len(arcs)} {r}\n'+' '.join(map(str,y))+'\n'+''.join(
                    f'{perm[s]} {perm[t]} {k} {w}\n' for s,t,k,w in reversed(arcs))
                result=[list(map(int,line.split())) for line in run([program],raw).splitlines()]
                compare(result,oracle);checks+=1
    return checks


def wl_reference(n,edges,L):
    # Nested tuples are literal mathematical signatures; no colour interning,
    # hashes as fingerprints, or graph-specific colour IDs enter the comparison.
    adj=[set() for _ in range(n)]
    for i,j in edges:adj[i].add(j);adj[j].add(i)
    v=[0]*n
    p={(i,j): (0 if i==j else (1 if j in adj[i] else 2)) for i in range(n) for j in range(n)}
    trace=[]
    for t in range(L+1):
        trace.append((Counter(v),Counter(p.values())))
        if t<L:
            v=[(v[i],tuple(sorted(v[j] for j in adj[i]))) for i in range(n)]
            p={(i,j):(p[i,j],tuple(sorted((p[k,j],p[i,k]) for k in range(n)))) for i,j in p}
    return trace


def comparison(program,g,h,L):
    a=wl_reference(*g,L);b=wl_reference(*h,L)
    raw=f'{L}\n'
    for n,edges in (g,h):raw+=f'{n} {len(edges)}\n'+''.join(f'{i} {j}\n' for i,j in edges)
    actual=[list(map(int,line.split())) for line in run([program],raw).splitlines()]
    expect=[[t,int(c==d),int(p==q)] for t,((c,p),(d,q)) in enumerate(zip(a,b))]
    compare(actual,expect)
    return actual


def check_wl(program):
    # Exhaust all 8 labelled simple graphs on 3 vertices in ordered pairs.
    edges=list(combinations(range(3),2))
    family=[(3,[e for e,take in zip(edges,mask) if take]) for mask in product((0,1),repeat=3)]
    for g,h in product(family,repeat=2):comparison(program,g,h,2)
    K=(6,[(i,j) for i in range(3) for j in range(3,6)])
    prism=(6,[(0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(0,3),(1,4),(2,5)])
    compare(comparison(program,K,prism,2),[[0,1,1],[1,1,0],[2,1,0]])
    # independent pointwise equality target on a nontrivial vertex relabelling
    pi=[4,2,0,1,5,3]
    compare(comparison(program,prism,(6,[(pi[i],pi[j]) for i,j in prism[1]]),2),
            [[0,1,1],[1,1,1],[2,1,1]])
    return len(family)**2+2


def main():
    # Tested language modes. Override standard switches if your compiler calls
    # its C++26 draft mode -std=c++26 rather than -std=c++2c.
    cc=os.environ.get('CC','cc');cxx=os.environ.get('CXX','c++')
    with tempfile.TemporaryDirectory() as tmp:
        c=str(Path(tmp)/'incoming');cpp=str(Path(tmp)/'wl');panel=str(Path(tmp)/'lipschitz')
        for compiler,flag,src,target in [(cc,os.getenv('CSTD','-std=c23'),'native/incoming.c',c),
                                          (cxx,os.getenv('CPPSTD','-std=c++2c'),'native/wl.cpp',cpp),
                                          (cxx,os.getenv('CPPSTD','-std=c++2c'),'native/lipschitz.cpp',panel)]:
            command=[compiler,flag,'-O2','-Wall','-Wextra','-Wpedantic','-Werror',src,'-o',target]
            lang='c' if src.endswith('.c') else 'c++'
            macros=run([compiler,flag,'-dM','-E','-x',lang,'-'],'')
            selected=[line for line in macros.splitlines() if line.split()[1] in
                      ('__STDC_VERSION__','__cplusplus','__cpp_static_assert')]
            print(run([compiler,'--version']).splitlines()[0],flag,src,'; '.join(sorted(selected)))
            run(command)
        print('receiver-row comparisons (native vs dense oracle):',check_arcs(c))
        print('WL pairs (native vs nested Python signatures; rounds 0,1,2):',check_wl(cpp))
        from native_boundaries import check_boundaries
        print('Native token and accumulation boundary controls:',check_boundaries(c,cpp,panel))
        from panel_oracle import check_panels
        print('Lipschitz certificates vs exact real-feasibility oracle:',check_panels(panel))
    from examples import main as examples
    examples()
    print('All cross-checks passed.')


if __name__=='__main__':main()

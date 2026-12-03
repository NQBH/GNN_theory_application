"""Exact bounded checks of the two new arguments; no training or statistical fitting."""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'report'/'code'))
from finite_transport import graph_trace

def transport_check():
    empty=((0,0),(0,0)); edge=((0,1),(1,0))
    gs=list(product((empty,edge),product((-1,1),repeat=2)))
    coefficients=[F(1)]; diameter=F(2)  # scalar attributes in [-1,1]
    for _ in range(6):
        coefficients.append(max(1,coefficients[-1],diameter/2))
        diameter+=max(1,diameter)
    for g,h in product(gs,repeat=2):
        f=graph_trace(g,h,6,False);d=graph_trace(g,h,6,True)
        for depth,(x,y) in enumerate(zip(f,d,strict=True)):
            if not y<=x<=coefficients[depth]*y:raise AssertionError((g,h,depth,x,y))
    x=graph_trace((edge,(1,1)),(edge,(-1,-1)),10,False)
    y=graph_trace((edge,(1,1)),(edge,(-1,-1)),10,True)
    for k,(a,b) in enumerate(zip(x,y,strict=True)):
        if a!=2*F(3,2)**k or b!=2+k:raise AssertionError((k,a,b))
    print(f"Transport: {len(gs)**2*7} ordered graph-pair/depth checks; complementary edge graphs checked at depths 0..10; ratio at depth 10 = {x[-1]/y[-1]}.")

def partition_check():
    # Six distinguishable indices; two nonempty fixed cells; all enumerated loss tables in {0,1,2}^6.
    cells=((0,1,2),(3,4,5));I=set(range(6)); checked=0;strict=0
    for t in combinations(range(6),2):
        T=set(t);S=I-T
        tv=sum(abs(F(len(T.intersection(c)),len(T))-F(len(S.intersection(c)),len(S))) for c in cells)/2
        for h in product(range(3),repeat=6):
            tau=max(max(h[i] for i in c)-min(h[i] for i in c) for c in cells)
            gap=abs(sum(F(h[i],len(T)) for i in T)-sum(F(h[i],len(S)) for i in S))
            bound=(1-tv)*tau+tv*2
            if gap>bound:raise AssertionError((h,t,gap,bound))
            strict+=gap<bound;checked+=1
    # Same trained prediction at both nodes for each possible split; swap stability=1.
    gaps=[]
    for k in (0,1):
        loss=lambda label: 1+2*abs(k-label)
        gaps.append(loss(1-k)-loss(k))
    if gaps!=[2,2]:raise AssertionError(gaps)
    print(f"Fixed partition: {checked} bounded split/loss cases, {checked-strict} equalities; two-node expected test minus train gap = {F(sum(gaps),2)}.")
if __name__=="__main__":
    transport_check();partition_check()

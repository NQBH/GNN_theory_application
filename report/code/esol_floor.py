"""Finite representation diagnostic for a specific MoleculeNet ESOL CSV (no model fit).
Usage: python esol_floor.py delaney-processed.csv > esol_floor_results.json
Get the source bytes from URL below; matching SHA-256 is required.
Dependencies: Python 3.12 and RDKit 2026.09.3 (pip: rdkit==2026.9.3).
"""
import csv, hashlib, json, platform, sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from rdkit import Chem, rdBase

URL = 'https://raw.githubusercontent.com/deepchem/deepchem/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv'
HASH = '8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189'

def intern(signatures):
    ids = {s:i for i,s in enumerate(sorted(set(signatures)))}
    return [ids[s] for s in signatures],len(ids)

def isomorphism(offset_a, offset_b, labels, adj):
    """Return a witness for the encoded labeled graphs; verify every edge and nonedge."""
    a,e=offset_a; b,f=offset_b
    if e-a!=f-b: return None
    old=list(range(a,e)); new=list(range(b,f))
    A={i:dict(adj[i]) for i in old+new}
    key=lambda i:(labels[i],tuple(sorted((t,labels[j]) for j,t in adj[i])))
    candidates={i:[j for j in new if key(i)==key(j)] for i in old}
    order=sorted(old,key=lambda i:(len(candidates[i]),-len(A[i])))
    mapped={}; used=set()
    def visit(k):
        if k==len(order):
            if len(set(mapped.values()))!=len(new): raise AssertionError('Not a bijection')
            if any(labels[i]!=labels[mapped[i]] for i in old): raise AssertionError('Atom mismatch')
            if any(A[i].get(j)!=A[mapped[i]].get(mapped[j]) for i in old for j in old):
                raise AssertionError('Bond mismatch')
            return [mapped[i]-b for i in old]
        i=order[k]
        for j in candidates[i]:
            if j in used or any(A[i].get(k1)!=A[j].get(v) for k1,v in mapped.items()): continue
            mapped[i]=j;used.add(j)
            r=visit(k+1)
            if r is not None:return r
            used.remove(j);del mapped[i]
        return None
    return visit(0)

def main(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HASH:
        raise ValueError('CSV differs from pinned version')
    with open(path, newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    labels=[]; adj=[]; offsets=[0]; y=[]; names=[]; canon=[]
    for row in rows:
        m=Chem.MolFromSmiles(row['smiles'].strip())
        if m is None or m.GetNumAtoms()==0: raise ValueError('Invalid or empty molecular record')
        a=offsets[-1]; offsets.append(a+m.GetNumAtoms())
        for atom in m.GetAtoms():
            labels.append((atom.GetAtomicNum(),atom.GetFormalCharge(),int(atom.GetIsAromatic())))
            adj.append([])
        for b in m.GetBonds():
            i=a+b.GetBeginAtomIdx(); j=a+b.GetEndAtomIdx(); t=str(b.GetBondType())
            adj[i].append((j,t)); adj[j].append((i,t))
        y.append(Fraction(row['measured log solubility in mols per litre'].strip()))
        names.append(row['Compound ID'].strip())
        canon.append(Chem.MolToSmiles(m,isomericSmiles=True))
    c,n=intern(labels); rounds=[]; ell=0; prev=None
    while True:
        groups=defaultdict(list)
        for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
            groups[tuple(sorted(c[a:b]))].append(i)
        ss=Fraction(0); nontriv=[]
        for ids in groups.values():
            mu=sum((y[i] for i in ids),Fraction(0))/len(ids)
            loss=sum((y[i]-mu)**2 for i in ids)
            if len(ids)>1:
                # Independent pairwise identity for within-class SSE on every tied class.
                pair=sum((y[i]-y[j])**2 for h,i in enumerate(ids) for j in ids[h+1:])/len(ids)
                if pair!=loss: raise ArithmeticError('Pairwise variance mismatch')
                nontriv.append(ids)
            ss+=loss
        mse=ss/len(rows)
        if prev is not None and mse>prev: raise ArithmeticError('Refinement increased loss')
        rounds.append(dict(round=ell,node_colors=n,graph_classes=len(groups),tied_classes=len(nontriv),
                           tied_rows=sum(map(len,nontriv)),minimum_mse=str(mse),rmse=float(mse)**.5))
        sig=[(c[i],tuple(sorted((t,c[j]) for j,t in nb))) for i,nb in enumerate(adj)]
        d,m=intern(sig)
        if m==n: break # Old color is included, so unchanged cardinality implies identical partition.
        c,n=d,m;ell+=1;prev=mse
    details=[]
    for g in nontriv:
        details.append([{'row':i+1,'id':names[i],'y':str(y[i]),'canonical_isomeric_smiles':canon[i]} for i in g])
    witnesses=[]
    for g in nontriv:
        i=g[0]
        for j in g[1:]:
            pi=isomorphism(offsets[i:i+2],offsets[j:j+2],labels,adj)
            witnesses.append(dict(row_from=i+1,row_to=j+1,local_atom_permutation=pi))
    return dict(isomorphisms=witnesses,data_url=URL,sha256=HASH,python=platform.python_version(),rdkit=rdBase.rdkitVersion,
                rows=len(rows),atoms=len(adj),rounds=rounds,stable_ties=details)

if __name__=='__main__': print(json.dumps(main(sys.argv[1]),indent=2))

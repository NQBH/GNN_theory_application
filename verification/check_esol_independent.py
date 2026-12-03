"""Replay ESOL signatures with per-molecule data, first-seen coding and moment formula.
Takes the pinned CSV and the candidate's JSON. No candidate modules imported.
"""
import csv,json,hashlib,sys,collections,platform
from fractions import Fraction as Q
from pathlib import Path
from rdkit import Chem,rdBase
csvfile,resfile=map(Path,sys.argv[1:3])
assert hashlib.sha256(csvfile.read_bytes()).hexdigest()=="8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189"
expected=json.loads(resfile.read_text())
rows=list(csv.DictReader(csvfile.open(encoding='utf-8-sig')))
mols=[Chem.MolFromSmiles(row['smiles'].strip()) for row in rows]
ys=[Q(row['measured log solubility in mols per litre'].strip()) for row in rows]
def tag(a):return (a.GetAtomicNum(),a.GetFormalCharge(),bool(a.GetIsAromatic()))
def edge(m,i,j):
 b=m.GetBondBetweenAtoms(i,j)
 return b.GetBondType() if b else None
def first_seen(matrix):
 cache={}
 return [[cache.setdefault(z,len(cache)) for z in row] for row in matrix],len(cache)
def check_pi(w):
 i,j=w['row_from']-1,w['row_to']-1; pi=w['local_atom_permutation']; A,B=mols[i],mols[j]
 assert sorted(pi)==list(range(A.GetNumAtoms()))==list(range(B.GetNumAtoms()))
 for u in range(len(pi)):
  assert tag(A.GetAtomWithIdx(u))==tag(B.GetAtomWithIdx(pi[u]))
  for v in range(u):
   assert edge(A,u,v)==edge(B,pi[u],pi[v])
 return (min(i,j),max(i,j))
ties={check_pi(w) for w in expected['isomorphisms']};assert len(ties)==13
labs,n=first_seen([[tag(a) for a in m.GetAtoms()] for m in mols])
neighbors=[ [[(b.GetOtherAtomIdx(a.GetIdx()),b.GetBondTypeAsDouble()) for b in a.GetBonds()] for a in m.GetAtoms()] for m in mols]
# The CSV's discrete bond alphabet maps injectively to bond order.
type_map={b.GetBondTypeAsDouble():set() for m in mols for b in m.GetBonds()}
for m in mols:
 for b in m.GetBonds():type_map[b.GetBondTypeAsDouble()].add(str(b.GetBondType()))
assert all(len(v)==1 for v in type_map.values()) and len(set(next(iter(v)) for v in type_map.values()))==len(type_map)
for d,r in enumerate(expected['rounds']):
 panels=collections.defaultdict(list)
 for i,c in enumerate(labs):panels[tuple(sorted(collections.Counter(c).items()))].append(i)
 loss=sum(sum(ys[i]**2 for i in c)-sum(ys[i] for i in c)**2/len(c) for c in panels.values())/len(rows)
 assert d==r['round'] and n==r['node_colors'] and len(panels)==r['graph_classes'] and loss==Q(r['minimum_mse'])
 assert (float(loss)**0.5)==r['rmse']
 nextlabs,nextn=first_seen([[(col[u],tuple(sorted((t,col[v]) for v,t in nb))) for u,nb in enumerate(nbs)] for col,nbs in zip(labs,neighbors)])
 if nextn==n:
  assert d==len(expected['rounds'])-1
  assert {tuple(c) for c in panels.values() if len(c)>1}==ties
  break
 labs,n=nextlabs,nextn
else:raise ValueError('No stable partition certified')
canon=[Chem.MolToSmiles(m,isomericSmiles=True) for m in mols]
canon_match=[(i,j) for i,j in ties if canon[i]==canon[j]]
unequal=[(i,j) for i,j in ties if ys[i]!=ys[j]]
assert len(canon_match)==11 and len(unequal)==6 and set(unequal)<=set(canon_match)
pair_contrib={(i,j):(ys[i]-ys[j])**2/2 for i,j in ties}
largest=max(pair_contrib,key=pair_contrib.get); largest_sse=pair_contrib[largest]
assert sum(pair_contrib.values())==loss*len(rows)
print(json.dumps({'checked_isomeric_smiles_equal_pairs':len(canon_match),'checked_unequal_target_pairs':len(unequal),'all_unequal_targets_share_canonical_smiles':True,'largest_sse_pair_rows':[i+1 for i in largest],'largest_pair_sse':str(largest_sse),'fraction_sse_largest_pair':str(largest_sse/(len(rows)*loss)),'rows':len(rows),'atoms':sum(map(len,labs)),'rounds_compared_inclusive':[0,d],'final_node_colors':n,'graph_classes':len(panels),'isomorphic_pairs':len(ties),'exact_stable_sse':str(loss*len(rows)),'exact_stable_mse':str(loss),'stable_rmse':float(loss)**0.5,'python':platform.python_version(),'rdkit':rdBase.rdkitVersion,'bond_labels':sorted((k,next(iter(v))) for k,v in type_map.items())},indent=2))

"""Compare three scalar losses on the released ESOL graph-isomorphism partition.

The partition is input evidence, not recomputed here. To reproduce it, use
esol_floor.py and the separate atom-permutation verifier. Needs only Python.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse, csv, hashlib, json

def calculate(path, cert):
    if hashlib.sha256(path.read_bytes()).hexdigest() != '8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189':
        raise ValueError('unexpected CSV digest')
    with path.open(encoding='utf-8-sig', newline='') as f:
        y = [F(row['measured log solubility in mols per litre'].strip()) for row in csv.DictReader(f)]
    records = json.loads(cert.read_text())['isomorphisms']
    pairs = [(row['row_from'], row['row_to']) for row in records]
    if len({i for p in pairs for i in p}) != 2*len(pairs) or any(i<1 or i>len(y) for p in pairs for i in p):
        raise ValueError('expected disjoint two-element cells in bounds')
    gaps = [abs(y[i-1]-y[j-1]) for i,j in pairs]
    return {'n':len(y), 'pair_cells':len(pairs),'different_labels':sum(g>0 for g in gaps),
            'min_mean_absolute_error':str(sum(gaps,F(0))/len(y)),
            'min_mean_squared_error':str(sum((g*g/2 for g in gaps),F(0))/len(y)),
            'min_max_absolute_error':str(max(gaps,default=F(0))/2),
            'worst_pair_rows':[p for p,g in zip(pairs,gaps) if g>0 and g==max(gaps)]}
if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);p.add_argument('certificate',type=Path)
    a=p.parse_args();print(json.dumps(calculate(a.csv,a.certificate),indent=2))

"""Finite examples for the report. These use exact rational arithmetic."""
from fractions import Fraction as F
from itertools import product
from collections import Counter
from math import prod


def one_site_transport(a, b, d, *, optional):
    """Transport of single-atom measures a*delta_x and b*delta_y.

    Equal unit cost for deleting/creating. Compare the complete feasible interval
    0 <= z <= min(a,b) with the forced mass constraint z=min(a,b).
    """
    z = min(a, b)
    return min(d*z + a+b-2*z, a+b) if optional else d*z + a+b-2*z


def triangle_example(layers, *, optional):
    """Uniform +/-1 features on K2; zero features on the two isolated vertices.
    Each vertex sees half a Dirac or no mass; outer graph coupling is balanced."""
    direct, side = F(2), F(1)
    rows = [(direct, side, side)]
    for _ in range(layers):
        direct += one_site_transport(F(1, 2), F(1, 2), direct, optional=optional)
        side += one_site_transport(F(1, 2), F(0), side, optional=optional)
        rows.append((direct, side, side))
    return rows


def protocol_examples():
    # None deliberately cannot enter subtraction: apply the observation mask first.
    records=[(0,1,2,1,True), (1,1,3,1,True),
             (0,2,1,2,True), (1,2,None,1,False), (0,3,None,0,False)]
    def mae(h):
        values=[abs(y-yhat) for _,k,y,yhat,valid in records if k==h and valid]
        return F(sum(values),len(values)) if values else None
    if (mae(1),mae(2),mae(3)) != (F(3,2), F(1), None): raise AssertionError('horizon/mask')
    # Scores represented as e^s. Positive historic item has e^s=1.
    # The exponential of 3 times the pairwise training loss is a rational product.
    def rank_and_product(candidates):
        return (max(candidates,key=candidates.get),prod(1+v for v in candidates.values()))
    a=rank_and_product(dict(p=F(1),a=F(2,3),b=F(2,3)))
    b=rank_and_product(dict(p=F(1),a=F(3,2),b=F(1,100)))
    if (a,b)!=(('p',F(50,9)),('a',F(101,20))) or not b[1]<a[1]:raise AssertionError('rank')
    # Illustrative regression records grouped by already assigned scaffold bins.
    # No chemical toolkit, scaffold extraction or real molecules are implied.
    groups=['x','x','x','y']; absolute_errors=[0,0,0,4]
    micro=F(sum(absolute_errors),len(groups))
    macro=F(sum(F(sum(e for e,g in zip(absolute_errors,groups) if g==k),v)
                for k,v in Counter(groups).items()),len(set(groups)))
    if (micro,macro)!=(1,2):raise AssertionError('weights')
    return {'traffic_MAE_by_horizon':(mae(1),mae(2),mae(3)),'retrieval_top1_loss_products':(a,b),
            'molecular_synthetic_micro_macro_MAE':(micro,macro)}


def main():
    for opt in (False,True):
        t=triangle_example(2,optional=opt)
        if t[-1] != (F(4) if opt else F(9,2),F(2),F(2)): raise AssertionError('triangle')
        print('optional deletion' if opt else 'forced match', t[-1])
    print(protocol_examples())


if __name__=='__main__':main()

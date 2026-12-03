"""Exact Hamming objective over one- or two-word codebooks, m up to five."""
from itertools import combinations_with_replacement
from math import comb

def codebook_optimum(m):
    words=range(1<<m)
    return min(sum(min((x^a).bit_count(),(x^b).bit_count()) for x in words)
               for a,b in combinations_with_replacement(words,2))

if __name__=='__main__':
    results=[]
    for m in range(1,6):
        score=codebook_optimum(m)
        formula=m*((1<<(m-1))-comb(m-1,(m-1)//2))
        if score!=formula:raise AssertionError((m,score,formula))
        results.append((m,score))
    print('One-bit Hamming codebook: (word length, minimum total mistakes)',results)

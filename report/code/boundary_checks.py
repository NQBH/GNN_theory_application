"""Direct expected-value checks (not relabelling-only tests) for three edge cases."""
import numpy as np
from gnnfound.architectures import rgcn_layer, egnn_layer
from gnnfound.graphs import knn_arcs
from gnnfound.message_passing import init_mlp


def main():
    # Two parallel arcs from 1, one from 2, relation r=0, all entering 0.
    ar=np.zeros((1,3,3),int)
    ar[0,0,1:]=[2,1]
    h=np.array([[0.],[3.],[9.]])
    got=rgcn_layer(ar,h,np.zeros((1,1)),np.ones((1,1,1)),act=lambda z:z)
    np.testing.assert_array_equal(got,np.array([[5.],[0.],[0.]]))
    rng=np.random.default_rng(85);pos=np.array([[2.,3.,7.]])
    init=lambda i,o:init_mlp(rng,i,o)
    _,nextpos=egnn_layer(np.ones((1,1)),pos,init(3,2),init(2,1),init(3,1))
    np.testing.assert_array_equal(nextpos,pos)
    s,t=knn_arcs(pos,0)
    if not (s.size==t.size==0 and s.dtype.kind=='i' and t.dtype.kind=='i'):
        raise AssertionError('empty arc index')
    print('3 boundary fixtures passed: parallel-arc mean, singleton point, zero-neighbour kNN.')


if __name__=='__main__':main()

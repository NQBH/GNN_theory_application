"""Adversarial finite controls for the measured quantities and weighted arc normalization."""
import numpy as np
from gnnfound.architectures import gcn_normalized_arcs, gcn_operator
from gnnfound.symmetry import binary64_equal, error_measures


def check():
    z = np.array([0., -0.]); reversed_z = z[::-1]
    assert np.all(z == reversed_z) and not binary64_equal(z, reversed_z).any()
    assert binary64_equal(z, z).all() and error_measures(z, reversed_z) == (0., 0., 0.)
    assert error_measures([.25], [.5]) == (.25, 1., .25)
    assert error_measures([4.], [5.]) == (1., .25, .25)
    assert error_measures([0.], [1.]) == (1., float('inf'), 1.)
    def action(n, edges, x):
        s, t, weights = zip(*edges)
        ss, tt, a = gcn_normalized_arcs(n, s, t, weights)
        y = np.zeros(n); np.add.at(y,tt,a*x[ss])
        return y
    x = np.array([0.,1.])
    simple = [(1,0,2.),(0,1,2.)]
    y = action(2, simple, x)
    assert np.allclose(y, [2/3,1/3], rtol=0, atol=3e-16)
    assert not np.allclose(y, [1/3,1/3])  # omitting the numerator fails
    split = [(i,j,w) for i,j in ((0,1),(1,0)) for w in (.75,1.25)]
    assert np.allclose(action(2,split,x),y,rtol=0,atol=3e-16)
    x3 = np.array([-1.,2.,5.])
    expected = gcn_operator(np.array([[.5,2.,0.],[2.,0.,0.],[0.,0.,0.]])) @ x3
    assert np.allclose(action(3,split+[(0,0,.5)],x3),expected,rtol=0,atol=8e-16)
    print('PASS binary64 signed zero, three error conventions, zero reference; weighted edge, split parallel weights, existing loop and isolated vertex.')


if __name__ == '__main__': check()

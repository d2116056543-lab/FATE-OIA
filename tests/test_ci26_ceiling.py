import itertools
import numpy as np


def test_perfect_edit_bound_matches_brute_force():
    from fate_oia.engine.ci26_ceiling import curve
    tp,fp,fn = [2,1],[1,3],[2,1]
    scores = curve(tp,fp,fn,7)
    brute = np.zeros(8)
    for x,y,a,b in itertools.product(range(3),range(2),range(2),range(4)):
        score = ((4+2*x)/(7+x-a)+(2+2*y)/(6+y-b))/2
        brute[x+y+a+b] = max(brute[x+y+a+b],score)
    np.testing.assert_allclose(scores,brute)
    assert (np.diff(scores)>=0).all()

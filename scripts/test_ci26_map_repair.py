import numpy as np
import torch

from ci26_map_repair import grounding,swap_masks


def test_same_predicate_different_source_only():
    t = torch.arange(7*3*4).reshape(7,3,4).float()+1
    m = torch.ones(7,3)
    m[2:,1] = 0
    m[1:,2] = 0
    ids = ['a','a','b','c','d','e','f']
    s,ok = swap_masks(t,m,ids)
    assert not ok[:,1:].any() and ok[:,0].sum()==6
    assert torch.equal(s.sort(0).values,t.sort(0).values)
    for i,j in ok.nonzero().tolist():
        k = int((s[i,j,0]-1)//12)
        assert ids[i]!=ids[k] and torch.equal(s[i,j],t[k,j])
    assert torch.equal(t[~ok],s[~ok])


def test_measurement_separates_image_effect_from_template():
    x = torch.eye(4)[:3,None,:]
    v = torch.tensor([[True],[True],[False]])
    own = grounding(x,x,x.flip(0),v)
    np.testing.assert_allclose(own,[[2,2,0,0,1,1,1,1,2]])
    common = grounding(x*0+.25,x,x.flip(0),v)
    assert common[0,0]==common[0,4]

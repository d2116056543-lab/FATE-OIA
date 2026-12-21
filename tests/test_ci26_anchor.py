import numpy as np
import pytest

from fate_oia.engine.ci26_anchor import cross_fit, fit_offsets, sigmoid, source_folds


def test_group_never_contributes_its_own_labels_to_the_offset():
    names = ['g%d_%d.jpg'%(i//2,i) for i in range(200)]
    rng = np.random.default_rng(66)
    m = rng.standard_normal((len(names),3))
    y = (rng.uniform(size=m.shape)<sigmoid(m-1.)).astype(float)
    a,_,fold = cross_fit(m,y,names)
    assert np.array_equal(fold[::2],fold[1::2])
    assert np.array_equal(fold,source_folds(names))
    y[fold==1] = 1-y[fold==1]
    b,_,_ = cross_fit(m,y,names)
    assert np.array_equal(a[fold==1],b[fold==1])
    assert not np.array_equal(a[fold!=1],b[fold!=1])
    with pytest.raises(ValueError):
        cross_fit(m,y,[names[0]]*len(names))


def test_offsets_preserve_order_and_handle_empty_or_inverted_classes():
    x = np.linspace(-5.,5.,500)[:,None]*np.ones(4)
    y = np.stack((x[:,0]*0,x[:,0]*0+1,x[:,0]>0,x[:,0]<0),axis=1)
    a,b = fit_offsets(x,y)
    assert np.isfinite(a).all() and np.isfinite(b).all() and (b>=0).all()
    assert a[0]<0<a[1] and b[2]>1 and b[3]==0

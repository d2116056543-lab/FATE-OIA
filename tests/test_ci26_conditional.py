import numpy as np
import pytest

from fate_oia.engine.ci26_conditional import evaluate, predict_folds


def test_held_out_predictions_do_not_use_held_out_labels():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(150,4))
    y = (x[:,0] > 0).astype(float)
    folds = np.arange(len(x))%5
    new = y.copy()
    new[folds==2] = 1-new[folds==2]
    a = predict_folds(x,y,folds)
    b = predict_folds(x,new,folds)
    np.testing.assert_array_equal(a[folds==2],b[folds==2])
    assert np.isfinite(predict_folds(x,y*0,folds)).all()
    with pytest.raises(ValueError):
        predict_folds(x,y,folds*0)


def test_content_score_distinguishes_real_signal_from_constant_bias():
    rng = np.random.default_rng(2)
    size = (200,25)
    y = rng.integers(0,2,size=size)
    m = rng.normal(size=size)*.2
    risk = 1/(1+np.exp(-m))
    d = np.full((*size,4),.1)
    d[:,:,1] = y-.5
    result = evaluate(m,y,risk,d,np.arange(len(m))%5)
    for task in ('action','reason'):
        rows = result[task]['gain']
        assert abs(rows['read_0']['micro']) < 1.e-8
        assert rows['read_1']['micro']>.1
        assert rows['read_1']['wins']==(4 if task=='action' else 21)
    with pytest.raises(ValueError):
        evaluate(m,y,risk,d[:,:,:3],np.arange(len(m))%5)

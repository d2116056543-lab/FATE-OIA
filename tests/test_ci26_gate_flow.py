import numpy as np
import pytest

from fate_oia.engine.ci26_gate_flow import funnel, summarize


def example():
    mask = np.zeros((2,3,25),dtype=bool)
    mask[0,:,0] = mask[0,0,7] = mask[1,0,0] = True
    yes = np.zeros_like(mask)
    yes[0,0,[0,7]] = True
    y = np.zeros((2,25),dtype=bool)
    y[0,[0,7]] = True
    return dict(legal=np.ones((2,3),dtype=bool),margin=np.full((2,25),-.01),truth=y,
                crossing=mask,unsupported=np.zeros_like(mask),approved=yes,rejected_risk=mask & ~yes,
                undo=np.zeros((2,3),dtype=bool),permission=mask.copy(),grant=yes.copy())


def test_same_image_same_bit_counted_once_at_each_gate():
    rows = example()
    rows['grant'][0,0,0] = False
    stats = funnel(rows)
    assert stats['cross_events'][0] == 4
    assert stats['approval_shared_correct'].tolist() == [1,1]
    assert stats['online_grant_shared_correct'].tolist() == [0,0]
    a = summarize(stats)['action']
    assert a['cross']['correct'] == a['cross']['harm'] == 1
    assert a['approval']['lost_correct'] == 0 and a['approval']['prevented_harm'] == 1
    assert a['online_grant']['lost_correct'] == 1


def test_undo_is_not_a_supported_new_write():
    rows = example()
    rows['undo'][0,0] = True
    with pytest.raises(ValueError,match='Undo'):
        funnel(rows)
    rows = example()
    rows['permission'][0,0,0] = False
    with pytest.raises(ValueError,match='Approval'):
        funnel(rows)

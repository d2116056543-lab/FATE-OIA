import numpy as np
import torch

from fate_oia.engine.ci26_compare import approval_audit, paid_assessment, reserve_paths, reserve_report
from fate_oia.models.ci26_policy import start
from test_ci26_repair import repair_fixture


def test_counterfactual_approver_changes_no_permission_or_proposal():
    pol,s,y,ref = repair_fixture()
    _,path = pol(s,ref,counts=torch.arange(len(y))%3)
    a = path[0]
    mask = a['ins']['permission'].clone()
    d = a['obs']['proposal'].clone()
    ctrl = paid_assessment(pol,s,start(s),ref,a)
    assert torch.equal(mask,a['ins']['permission']) and torch.equal(d,a['obs']['proposal'])
    assert not (ctrl['paid_cross']&~mask[:,0]).any()
    assert torch.equal(ctrl['first_blind'],a['after']['p'])  # neutral initialization


def test_posterior_credit_tells_avoided_harm_from_missed_opportunity():
    z = np.zeros((4,25))
    a,b,y = z.copy(),z.copy(),z.astype(bool)
    a[:2,0] = 1.
    b[2:,5] = 1.
    y[0,0] = y[2,5] = True
    report = approval_audit(dict(orig=z,y=y,first=a,first_blind=b,paid_cross=(a+b)>0,
                                 risk=z,paid_posterior=y.astype(float)),np.full(25,.5))
    assert report['added_by_update']==dict(would_correct=[1,0],would_harm=[1,0])
    assert report['vetoed_by_update']==dict(would_correct=[0,1],would_harm=[0,1])
    assert report['change_due_to_update']['corrected']==[1,1]
    assert report['change_due_to_update']['harmed']==[1,1]


@torch.no_grad()
def test_planning_and_corroboration_have_separate_equal_cost_controls():
    from test_ci26_reserve import enabled
    pol,s,y,ref = enabled()
    counts = torch.arange(len(y))%3
    live,(a,b) = pol(s,ref,counts=counts)
    rows = reserve_paths(pol,s,ref,a,b)
    def lock(scene,state,t,ins,on,price):
        return (a['ins'],a['obs']['active'][:,0],None) if not t else (ins,on,None)
    ctrl,_ = pol(s,ref,counts=counts,mode='preplanned',override=lock)
    assert torch.equal(rows['preplanned_off'],ctrl['p'])
    assert torch.equal(rows['preplanned_keep'][counts<2],live['p'][counts<2])
    assert not rows['held_paid'][counts<2].any()


def test_reserve_funnel_separates_holding_from_routing_and_unique_changes():
    z = np.zeros((4,25))
    y = z.astype(bool)
    y[0,0] = y[2,5] = True
    data = dict(orig=z,y=y,ctrl_preplanned=z,preplanned_keep=z,preplanned_off=z,no_reserve=z,live=y.astype(float))
    for name in ('held','held_paid','held_planned','held_granted','eligible_credit','used_credit','extra_cross',
                 'extra_approved','held_committed'):
        data[name] = y.copy() if name!='held_committed' else z.astype(bool)
    data['held'][1,7] = data['held_committed'][1,7] = True
    r = reserve_report(data,np.full(25,.5))
    assert r['funnel']['held']==dict(bits=[1,2],wrong=[1,1],images=3)
    assert r['funnel']['extra_approved']['bits']==[1,1]
    assert r['feedback_without_reserve']['corrected']==[0,0]
    assert r['feedback_with_reserve']['corrected']==[1,1]

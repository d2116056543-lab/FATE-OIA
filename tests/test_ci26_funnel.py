import numpy as np
import torch

from fate_oia.engine.ci26_funnel import hurdles, summarize


def test_hurdles_separate_oF1_veto_weak_identity_and_missing_support():
    base = torch.zeros((4,25),dtype=torch.bool)
    base[3,9] = True
    permission = torch.zeros((4,2,25),dtype=torch.bool)
    permission[:,:,9] = True
    support = torch.ones_like(base)
    support[2,9] = False
    pi = torch.zeros_like(permission,dtype=torch.float)
    pi[:,:,9] = torch.tensor([[.13,.2],[.01,.02],[.8,.7],[.001,.001]])
    approved = torch.zeros_like(permission)
    approved[3,:,9] = True
    raw = dict(approved=approved,risk_support=support,pi=pi)
    ref = dict(f=torch.full((25,),.1),overall=torch.full((25,),.6))
    first = base^approved.any(1)
    result = hurdles(base,support|True,permission,permission,raw,raw,first,first,ref)
    y = torch.zeros_like(base)
    y[:3,9] = True
    out = summarize(dict(orig=base.numpy(),y=y.numpy(),**{k:v.numpy() for k,v in result.items()}),.5)['steps']
    assert out['cross']['rare']['add_right']==3 and out['supported']['rare']['add_right']==2
    assert out['blocked_only_overall']['rare']['add_right']==1 and out['no_class_case']['rare']['add_right']==1
    assert out['threshold_exception']['reason']['del_right']==0
    assert out['final']['rare']==dict(add_right=0,add_wrong=0,del_right=1,del_wrong=0)


@torch.no_grad()
def test_menu_grants_cover_real_first_edits():
    from fate_oia.engine.ci26_compare import batch_stats
    from test_ci26_reserve import enabled
    pol,s,y,ref = enabled()
    pol.navigation_ready.fill_(True)
    data = batch_stats((None,pol,dict(ref=ref)),None,scene=s)
    assert np.array_equal(data['funnel_first'],data['first_approved'])
    assert np.array_equal(data['funnel_final'],(data['live']>=s['tau'].numpy())!=(data['orig']>=s['tau'].numpy()))

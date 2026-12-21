import torch

from fate_oia.engine.ci26_learn import activate, order, stage_loss
from fate_oia.engine.ci26_losses import replay_future
from fate_oia.models.ci26_policy import choose, start
from fate_oia.models.ci26_reserve import available, corroborate, weak
from test_ci26_residual import residual_fixture


def enabled():
    pol,s,y,ref = residual_fixture()
    pol.reserve = pol.repair['reserve'] = True
    return pol,s,y,ref


def test_no_credit_for_denied_crossings_wrong_direction_missing_authority_or_support():
    z = torch.tensor([[-.3,-.3,-.3,.3,.3,.3,-.3,-.3]])
    st = dict(z=z,p=z.sigmoid())
    s = dict(tau=torch.full_like(z,.5))
    d = torch.tensor([[[.2,.3,-.2,-.2,-.4,.1,.2,.2]]])
    inst = dict(permission=torch.ones_like(d,dtype=torch.bool))
    inst['permission'][...,6] = False
    supported = torch.ones_like(z,dtype=torch.bool)
    supported[:,7] = False
    paid = torch.ones((1,1),dtype=torch.bool)
    held = weak(s,st,inst,d,paid,supported)
    assert not weak(s,st,inst,d,~paid,supported).any()
    torch.testing.assert_close(held,torch.tensor([[[.2,0.,0.,-.2,0.,0.,0.,0.]]]))


def test_corroboration_requires_two_fresh_blocks_and_a_second_vote():
    st = dict(reserve=torch.tensor([[.2,-.2,.4,-.2]]),spent=torch.ones(1,dtype=torch.long),used=torch.tensor([[2,3]]))
    ins = dict(centers=torch.tensor([[[2,3],[4,3],[4,5],[6,7]]]),legal=torch.tensor([[True,True,True,False]]),
               permission=torch.ones(1,4,4,dtype=torch.bool))
    ins['permission'][0,2,3] = False
    credit = available(st,ins)
    assert not credit[:,[0,1,3]].any() and credit[0,2,3]==0
    delta = torch.tensor([[[.2,.2,.4,-.1]]]).expand_as(credit)
    bound = torch.full((4,),.5)
    out = corroborate(delta,credit,bound)
    torch.testing.assert_close(out[0,2],torch.tensor([.4,.2,.5,-.1]))
    assert not corroborate(delta*0,credit,bound).any()


def test_two_disjoint_weak_reads_can_flip_only_after_independent_authorization(monkeypatch):
    pol,s,y,ref = enabled()
    s['p0'] = torch.full_like(s['p0'],torch.sigmoid(torch.tensor(-.3)).item())
    s['original'].fill_(-.3)
    st = start(s)
    active = torch.ones(len(y),dtype=torch.bool)
    for step in pol.steps:
        def writer(e,ins):
            return .2*ins['permission']*(e!=0).any(-1,keepdim=True),ins['query']*0
        monkeypatch.setattr(step.proposal,'forward',writer)
        monkeypatch.setattr(step.approval,'after',lambda s,st,inst,obs: torch.full_like(obs['proposal'],8.))
    def pick(st,t,sites):
        ins = choose(pol.menu(s,st,t),torch.full((len(y),),2))
        cells = torch.tensor(sites).expand_as(ins['centers'])
        return pol.rebind(s,st,t,dict(ins,centers=cells,sites=pol.reader.center[cells]))
    a = pick(st,0,[0,1])
    now,r = pol.perform(s,st,0,a,active,ref)
    assert torch.equal(now['p'],st['p']) and (now['reserve'][:,0]>0).all()
    b = pick(now,1,[2,3])
    final,rec = pol.perform(s,now,1,b,active,ref)
    assert rec['decision']['approved'][:,:,0].all() and (final['p'][:,0]>.5).all()
    assert torch.equal(final['p'][:,1:],st['p'][:,1:]) and not final['reserve'].any()
    for ctrl in ('no_content','no_reserve'):
        assert torch.equal(pol.perform(s,now,1,b,active,ref,mode=ctrl)[0]['p'],st['p'])
    for bad in (pick(now,1,[1,2]),dict(b,permission=b['permission']&False)):
        assert torch.equal(pol.perform(s,now,1,bad,active,ref)[0]['p'],st['p'])
    pol.steps[1].approval.support.zero_()
    assert torch.equal(pol.perform(s,now,1,b,active,ref)[0]['p'],st['p'])


def test_preplan_and_history_controls_cannot_read_the_new_reserve():
    pol,s,y,ref = enabled()
    st = start(s)
    counts = torch.full((len(y),),2)
    for mode in ('no_feedback','preplanned','wrong_feedback','no_reserve','no_content'):
        last,path = pol(s,ref,counts=counts,mode=mode)
        assert (last['spent']==2).all() and not path[1]['obs']['credit'].any()
        if mode=='no_content':
            assert torch.equal(last['p'],s['p0'])
    inst,go,_ = pol.select(s,st,0,ref,force=counts>0)
    _,_,_,_,pre = replay_future(pol,s,st,ref,inst,go)
    assert not pre['obs']['credit'].any()


def test_active_learning_stages_and_realized_traces_agree_with_reserve():
    pol,s,y,ref = enabled()
    for t,name in order(pol.opt):
        params = activate(pol,t,name)
        offsets = torch.stack((torch.zeros_like(y),torch.ones_like(y)),1)
        loss,info,evt = stage_loss(pol,s,ref,t,name,y,torch.arange(len(y)),1,offsets)
        loss.backward()
        assert torch.isfinite(loss) and any(p.grad is not None and p.grad.norm()>0 for p in params)
        assert all(p.grad is None for p in pol.parameters() if not p.requires_grad)
        if t:
            torch.testing.assert_close(evt['proposal'],evt['standalone']+evt['used_credit'])
            assert not (evt['extra_cross']&(evt['used_credit']==0)).any()
        elif name=='route':
            torch.testing.assert_close(evt['terminal'],evt['preplanned']+evt['feedback'],rtol=1.e-5,atol=1.e-5)

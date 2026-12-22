import torch
from test_ci26_repair import repair_fixture

from fate_oia.engine.ci26_joint import coupled_loss,transfer
from fate_oia.engine.ci26_locked import displaced,rank_locked
from fate_oia.models.ci26_policy import choose,start


def aligned():
    pol,s,y,ref = repair_fixture()
    pol.repair['aligned'] = True
    for step in pol.steps:
        step.proposal.nominate.aligned = True
    return pol,s,y,ref


def test_both_guided_operators_rank_the_sites_they_actually_address():
    policy,s,y,_ = aligned()
    st = start(s)
    for t in (0,1):
        menu = policy.menu(s,st,t)
        index = (4*torch.arange(25))[None].expand(len(y),-1)
        ins = choose(menu,index)
        assert torch.equal(ins['centers'],choose(menu,index+1)['centers'])
        for offset in (1,3,31,77,127):
            cells = (ins['centers']+offset)%144
            other = policy.rebind(s,st,t,dict(ins,centers=cells))
            assert (ins['address_logp'][...,0]>=other['address_logp'][...,0]-1.e-6).all()
        ids = menu['sites'][...,None]+policy.reader.offset
        assert (ids//80//5*16+ids%80//5==menu['centers'][...,None]).all()


def test_same_band_controls_never_pay_for_the_same_region_twice():
    policy,s,y,_ = aligned()
    st = start(s)
    st['used'] = torch.tensor([[0,1]]).expand(len(y),2)
    menu = policy.menu(s,st,1)
    moved,sites,ok = displaced(policy.reader,menu,st)
    assert ok.any()
    band = lambda x:(x//16)*3+(x%16)*3//16
    assert torch.equal(band(moved[ok]),band(menu['centers'][ok]))
    assert (moved[ok][:,0]!=moved[ok][:,1]).all()
    assert (moved[ok]>1).all()
    assert not (moved[ok][:,:,None]==menu['centers'][ok][:,None]).any()
    assert torch.equal(sites-policy.reader.center[moved],menu['sites']-policy.reader.center[menu['centers']])


def test_challenge_cannot_win_by_degrading_counterfactual():
    a,b = [torch.zeros(2,2,requires_grad=True) for _ in range(2)]
    good = torch.tensor([.1,.6],requires_grad=True)
    bad = torch.tensor([.6,.1],requires_grad=True)
    loss,_ = rank_locked(a,b,good,bad,torch.ones(2,dtype=torch.bool))
    loss.backward()
    assert good.grad is None and bad.grad is None
    assert (a.grad[0]<0).all() and (a.grad[1]>0).all()
    assert torch.equal(a.grad,-b.grad)


def test_two_stage_observation_reaches_maps_and_visual_content_not_initial_logits():
    pol,s,y,_ = aligned()
    s['p0'] = s['p0'].detach()
    s['original'].requires_grad_()
    for k in ('nodes','prior','label_map','detail'):
        s[k].requires_grad_()
    loss,stats = coupled_loss(pol,s,y,2)
    assert stats['r1_pairs']>0 and stats['r2_pairs']>0
    loss.backward()
    for k in ('nodes','prior','label_map','detail'):
        assert s[k].grad is not None and torch.isfinite(s[k].grad).all() and s[k].grad.abs().max()>0
    assert s['original'].grad is None or s['original'].grad.abs().max()==0
    for t in (0,1):
        step = pol.steps[t]
        assert step.proposal.nominate.poles.weight.grad.norm()>0
        assert step.proposal.content.weight.grad.norm()>0
        assert step.predict.mean[-1].weight.grad.norm()>0
        assert all(p.grad is None for p in step.approval.parameters())
    assert pol.steps[1].proposal.nominate.history.weight.grad.norm()>0


def test_saturated_joint_actions_keep_both_reads_and_gradients_finite():
    pol,s,y,_ = aligned()
    z = s['original'].detach().clone().float()
    z[0,:4] = torch.tensor([17.5857257843,-96.,18.,0.])
    s['original'] = z.requires_grad_()
    s['p0'] = z.detach().sigmoid()
    assert s['p0'][0,0] == 1
    loss,stats = coupled_loss(pol,s,y,2)
    assert torch.isfinite(loss) and all(torch.isfinite(torch.as_tensor(v)) for v in stats.values())
    loss.backward()
    assert z.grad is None
    for step in pol.steps:
        grad = step.proposal.nominate.poles.weight.grad
        assert torch.isfinite(grad).all() and grad.norm()>0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in pol.parameters())


def test_deployed_reader_still_uses_calibrated_actions():
    _,s,_,_ = aligned()
    s['p0'] = s['p0'].double()
    s['p0'][:,:4] = torch.tensor([.1,.9,.25,1.],dtype=torch.double)
    st = start(s)
    assert torch.isfinite(st['z']).all()
    assert torch.allclose(st['z'][:,:4].double().sigmoid(),s['p0'][:,:4])
    assert torch.equal(st['z'][:,4:],s['original'][:,4:])
    assert torch.equal(st['p'],s['p0'])


def test_transfer_does_not_randomize_the_trained_readers_or_fit_unavailable_outcomes():
    student,_,_,_ = aligned()
    policy,_,_,_ = aligned()
    for st in student.steps:
        del st.route,st.approval,st.proposal.shadow
    with torch.no_grad():
        student.steps[1].proposal.content.weight.fill_(.2)
        policy.steps[1].approval.offset.fill_(.75)
    assert transfer(student,policy)==len(student.state_dict())
    assert torch.equal(student.steps[1].proposal.content.weight,policy.steps[1].proposal.content.weight)
    assert (policy.steps[1].approval.offset==.75).all()

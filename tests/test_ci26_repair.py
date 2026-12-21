import torch
import pytest
import numpy as np


def test_net_choice_does_not_veto_an_affordable_one_read():
    from fate_oia.engine.ci26_attribution import net_choice
    g = torch.tensor([[[.004,0.,0.,0.],[.0041,0.,0.,0.],[.09,0.,-.02,0.]]])
    fees = torch.tensor([[.0025,.0045,.0025]])
    legal = torch.ones_like(fees,dtype=torch.bool)
    idx,go = net_choice(g,legal,fees,torch.ones(4))
    assert go.item() and idx.item()==0
    assert not net_choice(g,legal,fees+.01,torch.ones(4))[1].item()
    assert not net_choice(g,~legal,fees,torch.ones(4))[1].item()


def test_locked_controls_only_change_bought_content_and_never_spend_more():
    from fate_oia.engine.ci26_attribution import content_control, price_control
    from fate_oia.models.ci26_policy import start
    policy,s,_,ref = repair_fixture()
    policy.navigation_ready.fill_(True)
    st = start(s)
    final,path = policy(s,ref,counts=torch.arange(6)%3)
    assert torch.equal(content_control(policy,s,st,ref,path,'live'),final['p'])
    assert torch.equal(content_control(policy,s,st,ref,path,'no_content'),s['p0'])
    for mode in ('displaced','block_center','unconditional','compressed'):
        p = content_control(policy,s,st,ref,path,mode)
        assert torch.equal(p[::3],s['p0'][::3]) and torch.isfinite(p).all()
    priced,_,_ = price_control(policy,s,st,ref)
    assert priced['spent'].max()<=2


def test_undo_and_new_decisions_are_disjoint():
    from fate_oia.engine.ci26_attribution import split_effects
    before = torch.tensor([[.9,.4],[.3,.7]])
    after = torch.tensor([[.9,.6],[.8,.1]])
    undo = torch.tensor([False,True])
    writes = torch.tensor([[False,True],[False,False]])
    a,b = split_effects(before,after,undo,writes)
    assert torch.equal(a[0],after[0]) and torch.equal(a[1],before[1])
    assert torch.equal(b[1],after[1]) and torch.equal(b[0],before[0])
    with pytest.raises(AssertionError):
        split_effects(before,after,undo,~writes)


def test_continuous_pair_advantage_does_not_claim_joint_approval():
    from fate_oia.engine.ci26_eval import paired_proposals
    data = dict(y=np.eye(3,25,dtype=bool),labels=np.array([[0,5],[1,8],[-1,0]]),
                pair_eligible=np.array([True,True,False]),pair_granted=np.array([True,False,False]),
                pair_accepted=np.zeros(3,dtype=bool),pair_actual=np.array([[1.,-1.],[1.,-.2],[0.,0.]]),
                pair_control=np.array([[.1,-.1],[.9,-.8],[0.,0.]]))
    a = paired_proposals(data)
    assert (a['eligible'],a['both_point_to_truth'],a['both_conditions'],a['both_approved'])==(2,2,1,0)
    data['pair_eligible'][:] = False
    assert paired_proposals(data)['mean_signed_advantage'] is None


def test_local_peak_refinement_stays_within_the_original_paid_block():
    from fate_oia.engine.ci26_spatial_check import refine
    pol,s,_,_ = repair_fixture()
    cells=torch.tensor([[[0,143]]])
    attn=torch.zeros(1,1,3600)
    attn[...,0:3]=1.
    c=refine(attn,cells,pol.reader)
    assert c[0,0,0]!=pol.reader.center[0] and c[0,0,1]==pol.reader.center[143]
    ids = c[...,None]+pol.reader.offset
    assert ((ids//80//5*16+ids%80//5)==cells[...,None]).all()


def test_candidate_counts_ignore_illegal_and_do_not_multiply_by_menu_size():
    from fate_oia.engine.ci26_probe import candidate_counts
    pred = torch.zeros(2, 25, dtype=torch.bool)
    y = pred.clone()
    y[0, 0] = True
    y[1, 6] = True
    changes = torch.zeros(2, 4, 25, dtype=torch.bool)
    changes[0, :, 0] = True
    changes[0, 1, 5] = True
    changes[1, 3, 6] = True
    legal = torch.ones(2, 4, dtype=torch.bool)
    legal[1, 3] = False
    c = candidate_counts(changes, legal, pred, y)
    assert c['events'] == [4, 1]
    assert c['distinct_wrong'] == [1, 0]
    assert c['distinct_correct'] == [0, 1]
    assert c['paired_candidate'] == 1 and c['paired_both_correctable'] == 0


def test_source_binding_and_exact_replay(tmp_path):
    from fate_oia.engine.ci26_replay import verify_replay, verify_origin
    raw = dict(training_count=16082, test_count=4572, seed=20260806, split_sha='ordered',
               base_scope='official_train_all', task_init='random', feature_cache=False,
               smoke=False, batch=15, accum=2, identity='source', public_backbone='dino')
    verify_origin(raw, 'ordered', 20260806, 'dino')
    for change in (dict(training_count=11272), dict(seed=1), dict(split_sha='other'),
                   dict(feature_cache=True), dict(smoke=True), dict(public_backbone='wrong')):
        with pytest.raises(ValueError):
            verify_origin(dict(raw, **change), 'ordered', 20260806, 'dino')
    a = dict(names=np.array(['A', 'B']), tau=np.array([.5]), orig=np.array([[.2], [.8]]),
             y=np.array([[True], [False]]))
    np.savez(tmp_path/'a.npz', **a)
    np.savez(tmp_path/'b.npz', **a)
    assert verify_replay(tmp_path/'a.npz', tmp_path/'b.npz', 2)==2
    for key in ('orig', 'tau', 'names', 'y'):
        v = a[key][::-1] if key in ('names','y') else a[key]+1.e-9
        np.savez(tmp_path/'b.npz', **dict(a, **{key:v}))
        with pytest.raises(ValueError, match=key):
            verify_replay(tmp_path/'a.npz', tmp_path/'b.npz', 2)


def test_taskwise_grant_is_executable_not_an_optimistic_score():
    from fate_oia.engine.ci26_screen import grant_tasks, opportunity
    g = torch.tensor([[[.01,.005,-.1,.3],[-.2,.1,.006,.003],[-.1,.2,-.1,.05]]])
    priced, allowed = grant_tasks(g)
    torch.testing.assert_close(priced,torch.tensor([[[.01,.005,0.,0.],[0.,0.,.006,.003],[0.]*4]]))
    assert allowed.shape==(1,3,25)
    assert allowed[0,0,:4].all() and not allowed[0,0,4:].any()
    assert allowed[0,1,4:].all() and not allowed[0,1,:4].any()
    assert not allowed[0,2].any()
    m = torch.tensor([[0.,.1,.5,1.4]+[1.]*21])
    permit = torch.eye(25,dtype=torch.bool)[None]
    permit[:,0] = False
    score = opportunity(m,permit,torch.ones(25)*.15)
    assert score.shape == (1,25) and not score[0,0] and score[0,1] > score[0,2] > score[0,3]


def test_strength_probe_is_streamed_and_excludes_same_source_pairs():
    from fate_oia.engine.ci26_strength import moments, fit, apply, matched
    torch.manual_seed(123)
    x = torch.randn(20, 2, 5)
    y = x[..., 2] > 0
    full = moments(x, y)
    by_part = moments(x[:7], y[:7]) + moments(x[7:], y[7:])
    torch.testing.assert_close(by_part, full)
    predictions = apply(x, fit(full))
    assert predictions.shape == y.shape and torch.isfinite(predictions).all()
    out = matched(np.array([.10, .13, .17, -.12, .29]), np.array([1, 0, 0, 0, 0]),
                  np.array(['aa','aa','bb','cc','dd']))
    assert list(zip(*out)) == [(0, 2)]


def repair_fixture():
    from pathlib import Path
    import yaml
    from test_ci26 import fixture
    from fate_oia.models.ci26_repair import build_policy
    base,s,y,ref = fixture()
    from fate_oia.models.ci26_scene import coarse
    s['label_attention'] = torch.rand(len(y),25,3600).softmax(-1)
    s['label_map'] = coarse(s['label_attention'])*3600
    opt = dict(base.opt,repair=yaml.safe_load(Path('configs/ci26_repair.yaml').read_text(encoding='utf8')))
    cfg = yaml.safe_load(Path(opt['base']).read_text(encoding='utf8'))
    names = [v['name'] for v in yaml.safe_load(Path(cfg['primary']['scene_predicates']).read_text(encoding='utf8'))['predicates']]
    pol = build_policy(names,cfg,opt)
    for step in pol.steps:
        step.approval.support.fill_(8)
        step.approval.shadow.support.fill_(8)
    return pol,s,y,ref


def test_taskwise_credit_and_neutral_evidence_prior():
    from fate_oia.engine.ci26_learn import path_changes
    from fate_oia.models.ci26_repair import continuation_terms
    from fate_oia.models.ci26_policy import start
    zero = torch.zeros(2,25)
    plan,live = zero.clone(),zero.clone()
    plan[0,8] = 1
    live[0,8] = 1
    live[1,0] = 1
    changes = path_changes(zero,plan,live)
    assert changes.tolist()==[[[False,True],[False,False]],[[False,False],[True,False]]]
    z = torch.ones(2,1,13,requires_grad=True)
    reach = torch.tensor([[[False,True]],[[True,False]]])
    _,_,_,p,f = continuation_terms(z,reach)
    assert (p+f)[0,0,:2].eq(0).all() and (p+f)[0,0,2:].gt(0).all()
    assert (p+f)[1,0,2:].eq(0).all() and (p+f)[1,0,:2].gt(0).all()
    (p+f).sum().backward()
    assert z.grad[0,0,[1,3,5,6,9,10]].eq(0).all()
    policy,s,y,ref = repair_fixture()
    st = start(s)
    menu = policy.menu(s,st,0)
    assert not torch.equal(menu['score'],policy.menu(s,st,0,'no_label_prior')['score'])
    risk=policy.steps[0].approval
    obs=policy.observe(s,st,0,menu,menu['legal'])
    assert torch.equal(risk.after(s,st,menu,obs),risk.before(s,st)[:,None].expand_as(obs['proposal']))


def test_navigation_cannot_charge_impossible_or_unpurchased_feedback():
    from fate_oia.models.ci26_policy import start
    policy,s,_,ref = repair_fixture()
    policy.navigation_ready.fill_(True)
    with torch.no_grad():
        policy.steps[0].route.navigation[-1].bias.fill_(1.)
    s['p0'][:,:4] = 0.
    st = start(s)
    m = policy.menu(s,st,0)
    price = policy.price(s,st,0,m,ref)
    assert not price['gain'][...,:2].any()
    assert price['gain'][...,2:].abs().sum()>0
    _,_,myopic = policy.select(s,st,0,ref,mode='myopic')
    assert not myopic['step_plan'].any() and not myopic['policy_feedback'].any()
    policy.opt['cost_per_read'] = 1.e5
    end,path=policy(s,ref)
    assert not end['spent'].any() and not path[0]['price']['policy_feedback'].any()
    assert torch.equal(end['p'],s['p0'])


def test_repair_observation_contract_and_calibration_continuity():
    from fate_oia.models.ci26_policy import start,choose
    policy,s,y,ref = repair_fixture()
    st = start(s)
    m = policy.menu(s,st,0)
    poison = dict(s,detail=torch.full_like(s['detail'],float('nan')))
    other = policy.menu(poison,st,0)
    assert all(torch.equal(v,other[k]) for k,v in m.items())
    assert torch.equal(policy.price(s,st,0,m,ref)['gain'],policy.price(poison,st,0,other,ref)['gain'])
    ins = choose(m,torch.arange(6))
    paid = ins['legal']
    assert not policy.observe(poison,st,0,ins,~paid)['values'].any()
    obs = policy.observe(s,st,0,ins,paid)
    swapped = dict(ins,centers=ins['centers'].flip(2),sites=ins['sites'].flip(2),key=ins['key'].flip(2),score=ins['score'].flip(2))
    rev = policy.observe(s,st,0,swapped,paid)
    torch.testing.assert_close(obs['proposal'],-rev['proposal'],atol=1.e-5,rtol=1.e-5)
    assert not obs['proposal'][~ins['permission']].any()
    assert not policy.observe(s,st,0,ins,paid,values=obs['values'][:,:,:1].expand_as(obs['values']))['proposal'].any()
    assert not policy.observe(s,st,0,ins,paid,'no_content')['proposal'].any()
    r = policy.steps[0].approval
    states = [dict(st,z=torch.full_like(st['z'],v),p=torch.full_like(st['p'],.5+v)) for v in (-1.e-6,1.e-6)]
    assert (r.before(s,states[0])-r.before(s,states[1])).abs().max() < 1.e-3
    initial,_ = policy(s,ref,budget=0)
    assert torch.equal(initial['p'],s['p0'])
    final,path = policy(s,ref,counts=torch.arange(6)%3)
    assert torch.equal(final['spent'],torch.arange(6)%3)
    for r in path:
        d = r['decision']
        assert not (d['approved']&~r['ins']['permission']).any()
        fixed = ~(d['approved'][:,0]|d['undo'][:,0,None])
        assert torch.equal(r['before']['p'][fixed],r['after']['p'][fixed])


def test_repair_has_separate_training_sources_and_all_necessary_gradients():
    from fate_oia.engine.ci26_learn import ORDER, activate, stage_loss, reader_splits
    from types import SimpleNamespace
    policy,s,y,ref = repair_fixture()
    ds = SimpleNamespace(samples=[SimpleNamespace(file_name=str(i//2)+'_img.jpg') for i in range(100)])
    groups = dict(B=list(range(100)), C=list(range(10)), base_only=list(range(10,70)),
                  proposal=list(range(70,80)),approval=list(range(80,90)),route=list(range(90,100)))
    parts = reader_splits(ds,groups,policy.opt['repair'])
    assert sorted(sum([parts[k] for k in ('proposal','approval','route')],[]))==list(range(10,100))
    assert parts['B']==groups['B'] and parts['C']==groups['C']
    assert len({(t,stage) for t,stage in ORDER}) == len(ORDER)
    for t,stage in ORDER:
        params = activate(policy,t,stage)
        loss,info,events = stage_loss(policy,s,ref,t,stage,y,torch.arange(len(y)),1)
        assert torch.isfinite(loss) and events['prob'].min()>=0
        loss.backward()
        assert any(p.grad is not None and p.grad.norm()>0 for p in params)
        assert all(p.grad is None for p in policy.parameters() if not p.requires_grad)
        assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        if stage=='proposal':
            assert policy.steps[t].proposal.nominate.poles.weight.grad.norm()>0
        if stage=='route' and not t:
            assert 'preplanned' in events and 'terminal' in events and 'feedback' in events
            torch.testing.assert_close(events['terminal'],events['preplanned']+events['feedback'],atol=1e-5,rtol=1e-5)

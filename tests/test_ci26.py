from pathlib import Path
import torch
import yaml
import pytest
from fate_oia.engine.ci26_losses import activate, ORDER, stage_loss
from fate_oia.engine.ci26_deploy import reference
from fate_oia.models.ci26_policy import ActivePolicy, gain_terms, innovation, start, choose, rank
from fate_oia.models.ci26_scene import footprint


def test_full_train_once_including_auxiliary_roles_and_tail():
    from types import SimpleNamespace
    from fate_oia.engine.ci26_base import split_data, window_weights
    from fate_oia.engine.train_ci26 import check_batch_names, shuffled

    class Images:
        def __init__(self, count, prefix):
            self.samples = [SimpleNamespace(file_name='%s%d_%d.jpg'%(prefix,i//2,i%2),
                            action=[0]*4, reason=[0]*21) for i in range(count)]

        def __len__(self):
            return len(self.samples)

    opt = yaml.safe_load(Path('configs/vetra_ci26.yaml').read_text(encoding='utf8'))
    ds, test = Images(16082,'train'), Images(4572,'test')
    splits, manifest = split_data(ds,test,opt)
    assert sorted(i for role,ids in splits.items() if role!='B' for i in ids)==splits['B']==list(range(16082))
    assert manifest['train']['B']['count']==16082
    names = [ds.samples[i].file_name for i in shuffled(splits['B'],20260807)]
    assert len(set(names))==16082
    sizes = [check_batch_names([{'file_name':names[k:k+15]} for k in range(i,min(i+30,len(names)),15)],names,i)
             for i in range(0,len(names),30)]
    assert sizes==[30]*536+[2] and window_weights([2],6)==([1.],1.)
    with pytest.raises(RuntimeError,match='membership'):
        check_batch_names([{'file_name':[names[0],names[0]]}],names,0)
    test.samples[0].file_name = names[0]
    with pytest.raises(ValueError,match='Duplicate'):
        split_data(ds,test,opt)


def test_terminal_loss_keeps_training_events(tmp_path,monkeypatch):
    import errno
    import json
    from fate_oia.engine.ci26_base import log

    def broken(*args,**kwargs):
        raise OSError(errno.EINVAL,'invalid terminal')

    with monkeypatch.context() as patch:
        patch.setattr('builtins.print',broken)
        log(tmp_path,'base_update',update=840)
    rows = [json.loads(line) for line in (tmp_path/'events.jsonl').read_text().splitlines()]
    assert rows[0]['update']==840 and rows[1]['event']=='stdout_lost'
    with pytest.raises(FileNotFoundError):
        log(tmp_path/'missing','base_update')


def fixture(n=6):
    torch.manual_seed(26)
    torch.set_num_threads(2)
    config = lambda f:yaml.safe_load(Path(f).read_text(encoding='utf8'))
    opt = config('configs/vetra_ci26.yaml')
    cfg = config(opt['base'])
    names = [v['name'] for v in config(cfg['primary']['scene_predicates'])['predicates']]
    model = ActivePolicy(names,cfg,opt)
    a = torch.randn(n,25)*.025
    s = dict(p0=a.sigmoid().double(),tau=torch.full((25,),.5,dtype=torch.double),nodes=torch.randn(n,25,384),
             original=a,visual=torch.rand(n,16,144),prior=torch.rand(n,32,144),role=torch.rand(n,4,4,2,144),
             detail=torch.randn(n,3,3600,384,dtype=torch.float16))
    y = torch.randint(0,2,(n,25)).float()
    return model,s,y,reference(y,a>=0,opt)


def test_gain_and_rank():
    b = torch.rand(8,25)>.5
    p = torch.rand(8,25)
    g = torch.rand(8,25,2)
    f = torch.rand(25)
    rate,select = gain_terms(b,p,g)
    torch.testing.assert_close(rate*(2*p-f)+select,(1-2*b.float())*((2-f)*p*g[...,1]-f*(1-p)*g[...,0]))
    gains = torch.tensor([[[1.,1,0,0],[1.,1.,.1,-.01],[2.,1.,0.,0.]],[[0.,0,0,0]]*3])
    pick,active = rank(gains,torch.ones(2,3,dtype=torch.bool),.01,torch.ones(4))
    assert pick[0]==2 and active.tolist()==[True,False]


def test_footprint_and_null():
    xy = torch.rand(3,4,4,3,8,2)
    weights = torch.rand_like(xy[...,0])
    torch.testing.assert_close(footprint(xy,weights).sum(-1),weights.sum(-1),atol=1.e-5,rtol=1.e-5)
    x = torch.randn(4,3,2,192)
    m = torch.randn_like(x)
    sigma = torch.rand_like(x[:,:,0])+.2
    assert innovation(x,x,sigma).count_nonzero()==0
    assert innovation(x[:,:,:1].expand_as(x),m,sigma).count_nonzero()==0
    assert torch.equal(innovation(x,m,sigma),-innovation(x.flip(2),m.flip(2),sigma))
    valid = (torch.arange(192)<160).expand_as(sigma)
    assert not innovation(x,m,sigma,valid=valid)[...,160:].any()


def test_dataflow():
    policy,s,y,ref = fixture()
    zero,_ = policy(s,ref,budget=0)
    assert torch.equal(zero['p'],s['p0'])
    st = start(s)
    menu = policy.menu(s,st,0)
    poisoned = dict(s, detail=torch.full_like(s['detail'],float('nan')))
    other = policy.menu(poisoned,st,0)
    assert all(torch.equal(menu[k],other[k]) for k in menu)
    assert not torch.equal(menu['interaction'],policy.menu(s,st,0,'wrong_identity')['interaction'])
    assert not torch.equal(menu['interaction'],policy.menu(s,st,0,'wrong_sign')['interaction'])
    assert (menu['centers'][:,:,0]!=menu['centers'][:,:,1]).all()
    assert (menu['permission'].sum(-1)<=2).all()
    a = choose(menu,torch.zeros(len(y),dtype=torch.long))
    obs = policy.observe(s,st,0,a,a['legal'])
    d = obs['proposal']
    assert d[~a['permission']].count_nonzero()==0
    assert torch.equal(policy.steps[0].proposal(-obs['e'],a)[0],-d)
    assert not obs['e'][...,160:].any()
    swapped = dict(a,key=a['key'].flip(2),centers=a['centers'].flip(2),score=a['score'].flip(2))
    exchanged = policy.observe(s,st,0,swapped,a['legal'])
    torch.testing.assert_close(exchanged['proposal'],-d)
    assert policy.observe(poisoned,st,0,a,a['legal'],'state_only')['proposal'].abs().sum()>0
    assert not policy.observe(poisoned,st,0,a,~a['legal'])['values'].any()
    finished,r = policy(s,ref,counts=torch.arange(len(y))%3)
    assert torch.equal(finished['p'],s['p0'])  # all support cells intentionally empty
    assert torch.equal(finished['spent'],torch.arange(len(y))%3)
    assert r[0]['after']['h'][1:].count_nonzero()>0
    assert not r[0]['after']['h'][0].any()
    m2 = policy.menu(s,r[0]['after'],1)
    assert not (m2['legal']&(m2['overlap']==2)&(m2['op']==r[0]['after']['op'][:,None])).any()


def test_independent_authorization_and_rollback():
    model,s,y,ref = fixture()
    ref['f'].fill_(.5)
    ref['overall'].fill_(.5)
    st = start(s)
    a = choose(model.menu(s,st,0),torch.zeros(len(y),dtype=torch.long))
    risk = model.steps[0].approval
    risk.support.fill_(10)
    obs = model.observe(s,st,0,a,a['legal'])
    before = st['p']>=s['tau']
    obs['proposal'] = (1-2*before[:,None].float())*a['permission']*1.2
    logits = (2*before.float()-1)*10
    logits[:,0] *= -1
    risk.after = lambda *args: logits[:,None]
    out = model.approve(s,st,0,a,obs,ref)
    assert out['approved'][:,:,0].all() and not out['approved'][:,:,1:].any()
    no_credit = dict(ref,f=torch.zeros_like(ref['f']))
    denied = model.approve(s,st,0,a,obs,no_credit)
    assert before[:,0].any() and not denied['approved'][before[:,0],0,0].any()
    assert torch.equal(out['p'][:,0,1:],st['p'][:,1:])
    nxt = model.advance(st,a,obs,out)
    risk.after = lambda *args: (2*before[:,None].float()-1)*10
    obs['proposal'].zero_()
    undo = model.approve(s,nxt,0,a,obs,ref)
    assert undo['undo'].all() and torch.equal(undo['p'][:,0],s['p0'])
    assert model.advance(nxt,a,obs,undo)['spent'].eq(2).all()


def test_stages():
    model,s,y,ref = fixture()
    for t,stage in ORDER:
        params = activate(model,t,stage)
        loss,info,events = stage_loss(model,s,ref,t,stage,y,torch.arange(len(y)),0)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        assert any(p.grad is not None and p.grad.norm()>0 for p in params)
        assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        assert events['prob'].min()>=0
        if stage=='proposal':
            assert model.steps[t].proposal.nominate.poles.weight.grad.norm()>0
        if stage=='approval':
            model.steps[t].approval.support.fill_(5)


def test_free_budget_reachability_and_feedback():
    model,s,y,ref = fixture()
    ref['f'].fill_(.5)
    ref['overall'].fill_(.5)
    # Only label 0 in the first three rows is close enough; all predictions are negative.
    s['original'].fill_(-5.)
    s['original'][:3,0] = -.2
    s['p0'] = s['original'].sigmoid().double()
    for step in model.steps:
        step.approval.support.fill_(10)
        for p in step.approval.parameters():
            p.data.zero_()
        step.proposal.write.weight.data.zero_()
        for p in step.route.parameters():
            p.data.zero_()
    st = start(s)
    menu = model.menu(s,st,0)
    price = model.price(s,st,0,menu,ref)
    assert not price['g'][...,1:,:].any() and not price['g'][3:].any()
    assert price['g'][:3,:,0].any()
    model.steps[0].route.immediate[-1].bias.data.fill_(-3.)
    end,path = model(s,ref)
    assert end['spent'].tolist()==[2,2,2,0,0,0]
    assert torch.equal(end['p'],s['p0']) and end['h'][:3].abs().sum()>0
    prior = path[0]['after']
    blank = dict(prior,h=prior['h']*0)
    assert not torch.equal(model.menu(s,prior,1)['interaction'],model.menu(s,blank,1)['interaction'])
    model.steps[0].route.immediate[-1].bias.data.fill_(3.)
    assert model(s,ref)[0]['spent'].tolist()==[1,1,1,0,0,0]
    model.steps[1].approval.support.zero_()
    model.steps[0].approval.support.zero_()
    assert not model(s,ref)[0]['spent'].any()


def test_exploration_and_dominance():
    from fate_oia.engine.ci26_losses import sample
    model,s,y,ref = fixture()
    menu = model.menu(s,start(s),0)
    ins,prob,_ = sample(menu,False,stratify=True)
    assert ins['index'].size()==(len(y),12)
    torch.testing.assert_close(prob[:,::3],torch.tensor([2/6,2/6,2/19,2/19]).expand(len(y),-1)/4)
    assert all(len(set(row))==4 for row in ins['question'][:,::3].tolist())
    g = torch.tensor([[[.1,.1,.1,.1],[.11,.1,.1,.1]]])
    i,on = rank(g,torch.ones(1,2,dtype=torch.bool),torch.tensor([[0.,.05]]),torch.ones(4))
    assert on.item() and i.item()==1


def test_cf_normalization_and_donors():
    from fate_oia.engine.ci26_base import window_weights
    from fate_oia.engine.ci26_audit import donor_order
    from fate_oia.engine.ci26_eval import donor_groups
    for sizes in ([6]*5,[10]*3,[15]*2,[30],[15,7]):
        scales,cf = window_weights(sizes,6)
        assert sum(scales)/len(sizes)==pytest.approx(1.)
        assert scales[-1]*cf/len(sizes)==pytest.approx(1/(5 if sum(sizes)==30 else 4))
    ids,ok = donor_order([1,1,1,2,2,0],['a','a','b','c','d','e'])
    assert ids.tolist()==[2,1,0,4,3,5] and ok.sum()==4
    blocks = donor_groups(list('aabcde'),ids)
    assert len(set(blocks))==3


def test_unsupported_history_does_not_veto_independent_write():
    model,s,y,ref = fixture()
    ref['f'].fill_(.5)
    ref['overall'].fill_(.5)
    st = start(s)
    st['z'] = st['z0'].clone()
    st['z'][:,0].neg_()
    st['p'] = st['z'].sigmoid().double()
    st['spent'].fill_(1)
    risk = model.steps[1].approval
    risk.support.fill_(4)
    risk.support[0].zero_()
    a = choose(model.menu(s,st,1),torch.full((len(y),),6))
    obs = model.observe(s,st,1,a,a['legal'])
    side = st['p']>=s['tau']
    obs['proposal'] = (1-2*side[:,None].float())*a['permission']*1.2
    risk.after = lambda *args: (1-2*side[:,None].float())*10
    d = model.approve(s,st,1,a,obs,ref)
    assert d['approved'][:,:,1].all() and not d['undo'].any()
    assert torch.equal(d['p'][:,0,0],st['p'][:,0])
    price = model.price(s,st,1,a,ref)
    assert price['reachable'][:,:,1].all() and not price['reachable'][:,:,0].any()

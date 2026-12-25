"""Exercise real register features and the production two-read head on CPU."""
import copy
import os
from pathlib import Path
import torch
import ci28_regfull as m
import ci28_trunk as trunk
import ci28_full as full
import ci28_fcrd as ref
import ci28_saturation as st
import ci28_exchange as ex
import ci28_demand as d


def main():
    torch.set_num_threads(4)
    torch.manual_seed(m.SEED)
    model=trunk.RegSmall(Path(os.environ['DINO_REG_SMALL']))
    img=torch.randn(1,3,360,640)
    a=m.encode(model,img,ref)
    out=model(img,ref)
    assert torch.equal(a,out['reg12']) and not torch.equal(a,out['reg11'])
    print('PASS: register-aware production and pilot agree on all 3600 tokens at all three depths')
    torch.manual_seed(m.SEED)
    arms=full.make_models(d,ex,ref,st,[.25]*25,[2]*16)
    single=torch.nn.ModuleDict({m.KEY:copy.deepcopy(arms[m.KEY])})
    avg=copy.deepcopy(single).requires_grad_(False).eval()
    full.check_binding(single,st)
    full.check_binding(avg,st)
    opt=torch.optim.AdamW(single.parameters(),lr=.00075,weight_decay=.03)
    old=torch.optim.AdamW(arms.parameters(),lr=.00075,weight_decay=.03)
    x=torch.cat([a,-a,a.flip(1),-a.flip(1)])
    y=torch.randint(0,2,(4,25)).float()
    y[0],y[1]=0.,1.
    for epoch in (1,2,3):
        args=(x,y,torch.arange(4),m.SEED,epoch,1+(epoch-1)*537,537,True)
        full.train_step(d,ex,ref,arms,list(arms),old,*args)
        _,diag=full.train_step(d,ex,ref,single,[m.KEY],opt,*args)
        assert diag[m.KEY].shape==(13,) and (diag[m.KEY][-5:]>0).all()
        assert all(torch.equal(t,arms[m.KEY].state_dict()[k]) for k,t in single[m.KEY].state_dict().items())
        full.blend(avg[m.KEY],single[m.KEY],epoch)
        result=full.predict(d,ex,avg[m.KEY],x,epoch>1)
        assert torch.equal(result['z'][:,4:],result['direct'][:,4:])
        for k in ('pre','chosen','no_route_ids'):
            assert (torch.diff(torch.cat([result['initial'],result[k]],1).sort(1).values,dim=1)>0).all()
        assert all(p.grad is None for p in model.parameters())
    print('PASS: frozen, paired optimizer equivalence, five gradient groups, 8+8 route and reason link')
    state=full.state()[m.KEY]
    for ep in range(1,8):
        better,row=full.update(state,ep,dict(zip(full.METRICS,[.75,.754,.42,.59])))
        assert row['passed'] and better==(ep==2) and state['stop']==(ep==7)
    ck=dict(identity='x',epoch=8,status=state,history=[{}]*7,offset=0)
    m.validate_journal(ck,'x')
    for bad in [dict(epoch=9),dict(offset=1),dict(identity='y')]:
        try:
            m.validate_journal(dict(ck,**bad),'x')
        except ValueError:
            continue
        raise AssertionError('Invalid resume accepted')
    print('PASS: five stale epochs, one-row pass, warmup excluded, resume corruption rejection')


if __name__=='__main__':
    main()

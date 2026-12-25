"""CPU contracts for matched pooling, stopping, calibration and RGB replay helpers."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

import ci28_full as full
import ci28_fcrd as ref
import ci28_demand as d
import ci28_exchange as ex
import ci28_saturation as st


def test():
    torch.manual_seed(282113)
    torch.set_num_threads(2)
    nets=full.make_models(d,ex,ref,st,np.linspace(.01,.65,25),[10]*16)
    avg=copy.deepcopy(nets).requires_grad_(False)
    for x in (nets,avg):
        full.check_binding(x,st)
        assert all(torch.equal(a,b) for a,b in zip(x['route'].parameters(),x['contrast'].parameters()))
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    raw=torch.randn(4,144,25,1152)
    y=torch.randint(0,2,(4,25)).float()
    saved=None
    for ep in (1,2,3):
        _,diag=full.train_step(d,ex,ref,nets,full.ARMS,opt,raw,y,torch.arange(4),123,ep,(ep-1)*537+1,537,True)
        assert all(torch.isfinite(v).all() and v[-1]>0 for v in diag.values())
        for tag in full.ARMS:
            full.blend(avg[tag],nets[tag],ep)
        a,b=[full.predict(d,ex,x,raw,ep>1) for x in avg.values()]
        assert torch.equal(a['global_z'],b['global_z']) and not torch.equal(a['signal'],b['signal'])
        for x in (a,b):
            assert torch.equal(x['direct'][:,4:],x['z'][:,4:])
            if ep==1:
                assert torch.equal(x['pre'],x['chosen']) and torch.equal(x['z'],x['no_route'])
        if ep==2:
            saved=copy.deepcopy(nets.state_dict())
        if ep==3:
            for k,v in avg.named_parameters():
                torch.testing.assert_close(v,.5*(saved[k]+nets.state_dict()[k]))
    loaded=full.make_models(d,ex,ref,st,np.linspace(.01,.65,25),[10]*16)
    loaded.load_state_dict(avg.state_dict())
    full.check_binding(loaded,st)
    assert torch.equal(b['z'],full.predict(d,ex,loaded['contrast'],raw,True)['z'])
    print('PASS: strict same initialization, gradients, independent fields, averaging and reloaded contrast')
    path=Path(__file__).resolve().parents[2]/'neon27/ci28_demand02'
    if (path/'verified.json').is_file():
        tau=full.threshold(path/'cal.npz')
        assert np.array_equal(tau,json.loads((path/'verified.json').read_bytes())['shared'])
        print('PASS: all 25 train-side thresholds match independent archive')
    state=full.state()['contrast']
    for ep in range(1,8):
        result=[.8,.8,.45,.6] if ep==1 else [.74,.8,.44,.6]
        better,row=full.update(state,ep,dict(zip(full.METRICS,result)))
        assert better==(ep==2) and row['passed']==(ep==1) and state['stop']==(ep==7)
    assert state['best']['epoch']==2 and state['stale']==5
    assert abs(full.learning_rate(537*4,537)-.000075)<1e-12
    z=np.zeros((2,25)); flip=np.array([[0,0,3.,-2.]]*2)
    prob=full.probabilities(z,flip)
    assert (prob[:,2]<.5).all() and (prob[:,3]>.5).all() and (prob[:,4:]==.5).all()
    print('PASS: warm-up exclusion, 5-stale stop, no metric mixing, schedule and mirror remap')


if __name__=='__main__':
    test()

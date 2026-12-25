"""Verify endpoint selection and the first post-restore optimizer step on CPU."""
import copy
import hashlib
import torch
from torch import nn
import ci28_duration as m
import ci28_full as full


def fingerprint(value):
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,dict):
            for k in sorted(x,key=str):
                h.update(str(k).encode())
                visit(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:
                visit(v)
        elif torch.is_tensor(x):
            h.update(x.detach().contiguous().numpy().tobytes())
        else:
            h.update(str(x).encode())
    visit(value)
    return h.hexdigest()


def main():
    torch.manual_seed(282113)
    a=nn.ModuleDict({'contrast':nn.ModuleDict({'field':nn.Linear(2,4),'reader':nn.Linear(4,1)})})
    avg=copy.deepcopy(a).requires_grad_(False)
    opt=torch.optim.AdamW(a.parameters(),lr=.000075,weight_decay=.03)
    def step(x,o):
        o.zero_grad(set_to_none=True)
        x['contrast']['reader'](x['contrast']['field'](torch.ones(3,2))).mean().backward()
        o.step()
    step(a,opt)
    for st in opt.state.values():
        st['step'].fill_(6444)
    row=dict(epoch=12,joint=.61,passed=False)
    status=dict(epoch=12,best=row,stale=0,stop=True)
    rec=dict(epoch=12,row=row,field=fingerprint(a['contrast']['field'].state_dict()),
             weights=fingerprint(avg['contrast'].state_dict()))
    end=dict(history=[rec],status=status)
    ck=dict(identity=m.PARENT,epoch=13,offset=0,history=end['history'],status=status,
            model=a.state_dict(),average=avg.state_dict(),optimizer=opt.state_dict())
    b,mean=copy.deepcopy(a),copy.deepcopy(avg)
    other=torch.optim.AdamW(b.parameters())
    for patch in [dict(epoch=12),dict(identity='wrong'),dict(offset=1),dict(history=[])]:
        try:
            m.restore(dict(ck,**patch),end,b,mean,other,fingerprint)
        except ValueError:
            continue
        raise AssertionError('Wrong parent accepted')
    state,n=m.restore(copy.deepcopy(ck),end,b,mean,other,fingerprint)
    assert n==4 and not state['stop'] and ck['status']['stop']
    step(a,opt)
    step(b,other)
    full.blend(avg['contrast'],a['contrast'],13)
    full.blend(mean['contrast'],b['contrast'],13)
    for x,y in [(a,b),(avg,mean),(opt,other)]:
        assert fingerprint(x.state_dict())==fingerprint(y.state_dict())
    assert m.check_steps(other.state_dict(),6445)==n
    assert abs(full.learning_rate(6445,537)-.000075)<1.e-12
    full.EPOCHS=m.END
    for scores,expected in [([.74]*5,[17]),([.751,.752,.748,.749,.748],[13,14,17])]:
        h=[]
        s=dict(status,stop=False)
        for ep,z in enumerate(scores,13):
            _,r=full.update(s,ep,dict(zip(full.METRICS,[z,.76,.475,.61])))
            h.append(dict(epoch=ep,row=r))
            assert s['stop']==(ep==17)
        assert m.endpoints(h,s)==expected
    print('PASS: restored AdamW/SWA update, 4 corruptions, fixed final and every passing epoch')


if __name__=='__main__':
    main()

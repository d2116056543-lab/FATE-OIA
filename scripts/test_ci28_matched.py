"""Unit and replay checks for the matched counterfactual screen."""
import os
import copy
from pathlib import Path
import torch
import ci28_bass as b
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref
import ci28_full as full
import ci28_graph as graph
import ci28_matched as m
import ci28_ris as p
import ci28_saturation as st
import ci28_trunk as trunk


def same(a,b):
    return all(torch.equal(t,b.state_dict()[k]) for k,t in a.state_dict().items())


def main():
    torch.set_num_threads(4)
    torch.manual_seed(282113)
    p.graph=graph.graph
    back=trunk.RegSmall(Path(os.environ['DINO_REG_SMALL']))
    a=back(torch.randn(2,3,360,640),ref)['reg12']
    raw=torch.cat([a,a.flip(2),-a.roll(3,1),a.flip(1)])
    y=torch.randint(2,(len(raw),25)).float()
    y[0],y[1]=0.,1.
    group=torch.arange(len(y))
    old,opt=b.build(d,ex,ref,st,dict(priors=[.2]*25,counts=[1]*16),'cpu')
    arms=p.build(copy.deepcopy(old['fixed']))
    nets=torch.nn.ModuleDict(dict(field=copy.deepcopy(old['old']['field']),arms=arms))
    new=[torch.optim.AdamW(x.parameters(),lr=.00075,weight_decay=.03) for x in nets.values()]
    mods=(d,ex,ref,trunk,b,p)
    x=nets['field'](raw)
    s,v=p.query(arms['graph'],raw,x)
    g,w=arms['fixed'](raw,x['z'],'fixed')
    assert torch.equal(g,p.top(s)) and torch.equal(v,w)
    r=graph.graph(raw)
    assert not r.requires_grad and (r.diagonal(dim1=1,dim2=2)==0).all() and torch.allclose(r,r.transpose(1,2))
    assert torch.equal(r.flatten(1).sort().values,p.permute(r,2).flatten(1).sort().values)
    uniform=p.select(arms['graph'],s,torch.zeros_like(r),'graph')[0]
    assert torch.allclose(g,uniform,atol=1.e-6,rtol=0.)
    assert torch.equal(g,p.select(arms['graph'],s,r,'plain')[0])
    for t in (1,389,390,391,779,1556):
        u,_=b.step((d,ex,ref,full),old,opt,raw,y,group,t)
        rate,diag=m.step(mods,nets,new,raw,y,group,t)
        assert u==rate and all(torch.isfinite(z).all() for z in diag.values())
        assert same(nets['field'],old['old']['field']) and same(arms['fixed'],old['fixed'])
        assert same(arms['fixed'].r,arms['rank'].r) and same(arms['joint'].r,arms['graph'].r)
        assert same(arms['shuffle'].r,arms['scramble'].r)
    for name in ('raw','joint','graph','shuffle','scramble'):
        assert all(q.competition.grad.abs().sum()>0 for q in (arms[name].a,arms[name].r))
    x=nets['field'](raw)
    out=p.views(mods,arms,raw,x,group,4)
    assert torch.equal(out['joint'][:,4:],out['graph'][:,4:])
    assert not torch.equal(out['joint'][:,:4],out['graph'][:,:4])
    assert not torch.equal(out['joint'],out['joint_misgraph'])
    assert (out['raw_mass']<=out['raw_plain_mass']+.01).float().mean()>.9
    assert all(torch.isfinite(v).all() for v in out.values())
    empty=y.clone().zero_()
    rate=arms['rank'].error_rate.clone()
    loss,c=p.rank_loss(arms['rank'],x['z'].detach(),out['rank'],out['rank_u'],empty)
    assert not loss and not c.any() and torch.equal(rate,arms['rank'].error_rate)
    print('PASS exact global and fixed paths, graph/null/budget, rank-only reason identity, gradients, no-pair case')


if __name__=='__main__':
    main()

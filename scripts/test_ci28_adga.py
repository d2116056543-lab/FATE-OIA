"""Mechanism tests only. Synthetic images, genuine public backbone weights, no BDD-OIA claims."""
import copy
import math
import os
from pathlib import Path
import torch

import ci28_adga as m
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref
import ci28_trunk as trunk


def mathematics():
    x=torch.randn(2,8,3600,dtype=torch.float64,requires_grad=True)
    beta=torch.linspace(-2.,2.,8,dtype=x.dtype,requires_grad=True)
    w,s=m.density(x,beta)
    full=torch.cat([x+torch.nn.functional.logsigmoid(x),
                   (beta+math.log(1800.)).view(1,8,1).expand(2,8,1)],-1).softmax(-1)
    torch.testing.assert_close(w*s.unsqueeze(-1),full[:,:,:-1],rtol=1.e-12,atol=1.e-14)
    torch.testing.assert_close(s,1.-full[:,:,-1],rtol=1.e-12,atol=1.e-14)
    for v in (-10000.,0.,10000.):
        y=torch.full_like(x,v,requires_grad=True)
        a,b=m.density(y,beta)
        if v==0.:
            torch.testing.assert_close(b,(-beta).sigmoid().expand_as(b),atol=1.e-14,rtol=1.e-12)
        da,db=torch.autograd.grad((a.square().mean()+b.mean()),(y,beta))
        assert all(torch.isfinite(q).all() for q in (a,b,da,db))
    print('PASS: explicit 3601-way distribution, null calibration, extreme-logit forward/backward')


def main():
    torch.set_num_threads(4)
    torch.manual_seed(m.SEED)
    mathematics()
    backbone=trunk.RegSmall(Path(os.environ['DINO_REG_SMALL']))
    feat=backbone(torch.randn(1,3,360,640),ref)['reg12']
    raw=torch.cat((feat,-feat,feat.flip(1),-feat.flip(1)))
    spec=dict(counts=[1]*16,priors=[.25]*25)
    parent,opt=trunk.build(d,ex,ref,None,spec,'cpu')
    nets,optimizer=m.build(parent['reg12'])
    rec=m.common(nets,raw)
    assert rec['new_max']==rec['geometry_max']==rec['reason_max']==0.
    perturbed=copy.deepcopy(nets['temperature'])
    with torch.no_grad():
        perturbed.a.temp.add_(torch.linspace(-1.,1.,8))
        expected=copy.deepcopy(perturbed)
        expected.a=expected.a.track
        torch.testing.assert_close(perturbed(raw)['z'],expected(raw)['z'],atol=2.e-6,rtol=1.e-6)
    y=torch.randint(2,(4,25)).float()
    y[0],y[1]=0.,1.
    for t in (1,2,61):
        trunk.step(d,ex,parent,opt,{k:raw for k in parent},y,t)
        trunk.step(d,ex,nets,optimizer,{k:raw for k in nets},y,t)
        assert all(torch.equal(p,parent['reg12'].state_dict()[k]) for k,p in nets['base'].state_dict().items())
        assert 'gradient_paths' in m.run.__code__.co_names and 'gradient_paths' not in m.run.__code__.co_varnames
        g=m.gradient_paths(nets)
        assert torch.isfinite(g).all() and (g[:7]>0).all() and (g[7]==0)==(t==1),g
        for v in nets.values():
            assert all(torch.equal(p,nets['base'].r.state_dict()[k]) for k,p in v.r.state_dict().items())
            assert torch.equal(v.bias,nets['base'].bias)
        assert not any(v.grad is not None for v in backbone.parameters())
    print('PASS: paired AdamW updates, all eight gradient probes, unchanged reason weights and public encoder')
    nets.eval()
    for batch in (1,3,4):
        x=raw[:batch]
        q=m.predict(nets,x)
        torch.testing.assert_close(q['terms'].sum(-1),q['base_bridge'])
        torch.testing.assert_close(q['unary']+q['base_bridge']+nets['base'].combos[[1,2,4,8]],q['base_energy'][:,[1,2,4,8]])
        for key in ('base','visual'):
            check=copy.deepcopy(nets[key])
            check.signs.zero_()
            direct=q[key+'_energy']-q[key+'_bridge']@check.states.T
            torch.testing.assert_close(check(x)['z'][:,:4],d.marginal(direct,check.states),atol=4.e-6,rtol=0.)
        alt=m.predict(nets,x,float(q['visual_vmean'].double().mean()))
        assert all(torch.equal(v,alt[k]) for k,v in q.items()) and nets['visual'].a.mode=='live'
        assert all(not torch.equal(alt['visual'][:,:4],alt[k]) for k in ('unit','linear','constant'))
        offset=copy.deepcopy(nets['visual'])
        with torch.no_grad():
            offset.a.beta.fill_(200.)
            _,mass,nodes=offset.a(x.flatten(1,2),offset.geo)
            assert not nodes.any() and not mass.any()
            assert torch.equal(offset(x)['z'][:,4:],q['visual'][:,4:])
    print('PASS: zero mass stays zero after LayerNorm; constant, unit, linear cuts, reset and partial batches')


if __name__=='__main__':
    main()

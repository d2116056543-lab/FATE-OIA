"""Real frozen public weights with synthetic RGB. Path checks, not performance evidence."""
import os
import torch
from pathlib import Path
import ci28_bass as b
import ci28_demand as d
import ci28_trunk as trunk
import ci28_exchange as ex
import ci28_fcrd as ref
import ci28_saturation as stable
import ci28_full as full


def main():
    torch.set_num_threads(4)
    torch.manual_seed(b.SEED)
    backbone=trunk.RegSmall(Path(os.environ['DINO_REG_SMALL']))
    a=backbone(torch.randn(1,3,360,640),ref)['reg12']
    raw=torch.cat([a,a.flip(2),-a,-a.flip(1),a.flip(1),a.roll(27,1)])
    raw.requires_grad_(False)
    y=torch.randint(2,(6,25)).float()
    y[0],y[1]=0.,1.
    group=torch.arange(6)
    spec=dict(priors=[.2]*25,counts=[1]*16)
    torch.manual_seed(b.SEED)
    paired,optimizer=trunk.build(d,ex,ref,None,spec,'cpu')
    nets,opt=b.build(d,ex,ref,stable,spec,'cpu')
    mods=(d,ex,ref,full)
    def equal(left,right):
        return all(torch.equal(a,right.state_dict()[k]) for k,a in left.state_dict().items())
    assert equal(nets['old']['field'],paired['reg12'])
    assert all(equal(nets['dynamic'],nets[k]) for k in b.ARMS)
    print({k:sum(p.numel() for p in v.parameters()) for k,v in nets.items()})
    perm=torch.arange(144)[None,None].expand(6,25,-1)
    assert (b.permute(perm,42)!=perm).all()
    for t in (1,2,389,390,391,779,1556):
        lr,diag=b.step(mods,nets,opt,raw,y,group,t)
        rate,_=trunk.step(d,ex,paired,optimizer,{k:raw for k in paired},y,t)
        assert rate==lr and equal(nets['old']['field'],paired['reg12'])
        assert all(torch.isfinite(x).all() for x in diag.values())
        assert all(equal(nets['dynamic'],nets[k])==(t<=389) for k in ('dense','fixed','constant'))
        assert (set(diag)=={'old'})==(t<=389)
    z=b.predict(mods,nets,raw,group,182)
    assert (z['fixed_k']==16).all() and (z['dense_k']==144).all() and (z['donor_group']!=group).all()
    assert all(not torch.equal(z[k],z['dynamic']) for k in ('misplaced','foreign','no_margin'))
    assert all(p.grad is None for p in backbone.parameters())
    clone,other=b.build(d,ex,ref,stable,spec,'cpu')
    clone.load_state_dict(nets.state_dict())
    other.load_state_dict(opt.state_dict())
    saved=b.predict(mods,clone,raw,group,182)
    assert all(torch.equal(v,saved[k]) for k,v in z.items())
    with torch.no_grad():
        for track in (clone['dynamic'].a,clone['dynamic'].r):
            track.threshold.fill_(100.)
    stopped=b.predict(mods,clone,raw,group,182)
    assert not stopped['dynamic_k'].any() and torch.equal(stopped['dynamic'],stopped['global_z'])
    print('PASS: global identity at all sampled steps, timing gates, warmup, task gradients, interventions, reload, all-off')


if __name__=='__main__':
    main()

"""Exact token mapping and reference solver tests, not benchmark evidence."""
import os
from pathlib import Path

import torch
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref
import ci28_reencode as r
import ci28_scout as helper
import ci28_trunk as trunk


def main():
    torch.set_num_threads(4)
    torch.manual_seed(r.SEED)
    seed=r.SEED
    x=torch.randn(3,73,19,dtype=torch.float64)
    y=torch.rand(73,4,dtype=torch.float64)
    ridge=r.Ridge(3,19,'cpu')
    for i in range(0,len(y),13):
        ridge.observe(x[:,i:i+13],y[i:i+13])
    xm,ym,w,reg,err=ridge.solve()
    for k in range(3):
        a=x[k]-x[k].mean(0)
        gram=a.T@a
        exact=torch.linalg.solve(gram+torch.eye(19,dtype=a.dtype)*(.1*gram.trace()/19),a.T@(y-y.mean(0)))
        assert torch.allclose(exact,w[k],atol=1.e-12,rtol=0.)
    assert ridge.n==73 and err.item()<1.e-12 and torch.allclose(xm,x.mean(1)) and torch.allclose(ym,y.mean(0))
    grid=torch.arange(3600).float().reshape(1,3600,1)
    cond,rand,uniform=r.positions(grid[:,:,0],seed)
    assert torch.equal(rand,r.positions(grid[:,:,0],seed)[1]) and not torch.equal(rand,r.positions(grid[:,:,0],seed+1)[1])
    for ids in (cond,rand,uniform):
        assert ids.shape==(1,720) and (ids.diff(dim=1)>0).all() and ids.min()>=0 and ids.max()<3600
        selected=r.gather(grid,ids)
        assert torch.equal(selected[:,:,0],ids.float())
        q=2*(ids//80>=22).int()+(ids%80>=40).int()
        means=torch.stack([selected[q==i].mean() for i in range(4)])
        assert torch.allclose(means,r.pooled(selected,ids)[0],rtol=1.e-5)
    anchor=set(r.grid(6,20,'cpu').tolist())
    assert len(anchor)==120 and anchor<=set(rand[0].tolist())
    assert set(cond[0].tolist())==anchor|set(sorted(set(range(3600))-anchor)[-600:])
    backbone=trunk.RegSmall(Path(os.environ['DINO_REG_SMALL']))
    nets,_=trunk.build(d,ex,ref,None,dict(priors=[.2]*25,counts=[1]*16),'cpu')
    head=nets['reg12'].eval().requires_grad_(False)
    rgb=torch.randn(1,3,360,640)
    raw=backbone(rgb,ref)['reg12']
    f,aux=r.features(backbone,ref,helper,head,rgb,seed)
    assert torch.equal(head(raw)['z'],aux['base']) and f.shape==(8,1,1536)
    assert torch.isfinite(f).all() and not f.requires_grad
    # Independent scalar-coordinate reconstruction of the cell-to-image permutation.
    a=(helper.logits(head.a,raw.flatten(1,2),head.geo)/2.5).transpose(1,2).softmax(-1)[:,:4].mean(1)[0]
    ids=torch.arange(3600)
    i,j=ids//80,ids%80
    order=((i//5)*16+j//5)*25+(i%5)*5+j%5
    assert torch.equal(r.positions(a[order][None],seed)[0],aux['selected'].long())
    assert all(not torch.equal(f[i],f[i+1]) for i in (0,2,4,6))
    assert aux['mass'][0,0]>aux['mass'][0,1]
    print('PASS public backbone, exact field, XY permutation, 120+600 unique positions, 3 replays, independent ridge')


if __name__=='__main__':
    main()

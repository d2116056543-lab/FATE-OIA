"""Local path equivalence, shortcut gradient counterexample and real graph ownership."""
import copy
import torch
import ci28_l7 as m
import ci28_adapt as a
import ci28_full as full
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref
import ci28_saturation as st
import ci28_joint as joint
from test_ci28_joint import Toy


def test():
    torch.manual_seed(m.SEED)
    torch.set_num_threads(2)
    b=4
    y=torch.randint(0,2,(b,25)).float()
    y[0],y[1]=0.,1.
    y[2,:4]=torch.tensor([1,0,1,0])
    y[3,:4]=torch.tensor([0,1,0,1])
    groups=torch.arange(b)
    idx,mask=m.pairing(y,groups)
    assert idx.tolist()==[1,0,3,2] and mask.all()
    assert not m.pairing(y,groups*0)[1].any()
    rotation,allowed=m.pairing(y,groups,True)
    assert rotation.unique().numel()==b and (groups[rotation]!=groups).all() and allowed.any()
    shared=torch.tensor(0.,requires_grad=True)
    x=shared.expand(1,4)
    for mode in m.ARMS[1:]:
        val,_=m.contrast(x,x,y[:1,:4],mask[:1],x,x,mode)
        grad=torch.autograd.grad(val,shared)[0].item()
        assert grad==(.25 if mode=='gemini' else 0.)
    print('PASS: shared bias derivative .25 one-sided, 0 symmetric; source exclusion, zero eligible case')
    backbone=Toy().eval().requires_grad_(False)
    model=a.build(full,d,ex,ref,st,backbone,[.25]*25,[2]*16)
    images=torch.randn(b,3601,16)
    cache=joint.prefix(backbone,images)
    rows=torch.arange(b)
    tile=torch.arange(3600).expand(b,-1)
    coord=tile[0].reshape(45,80).reshape(9,5,16,5).transpose(1,2).reshape(-1)
    assert torch.equal(m.raster(tile[0]),coord)
    with torch.no_grad():
        raw=joint.finish(ref,backbone,model['tail'],cache)
        flat=raw.flatten(1,2)
        head=model['net']['field']
        # Toy blocks do not mix positions. The 3600-token read must exactly reconstruct the original.
        assert torch.equal(m.slice7(backbone,model['tail'],cache,rows,tile),flat)
        z=head.a(flat,head.geo)[0]
        assert torch.equal(m.visual(head,flat,tile),z[:,:4]+z[:,4:]@head.residual.T)
        _,_,i,j,*_=d.plan(ex,model['net'],raw,raw.mean(2),1.,0.)
        ids=m.address(st,ex,model['net']['reader'],raw,i,j,390)
        foreign=m.slice7(backbone,model['tail'],cache,idx,ids)
        assert torch.equal(foreign,flat[idx[:,None],ids])
        assert not torch.equal(ids,m.address(st,ex,model['net']['reader'],raw,i,j,390,True))
    print('PASS: all 3600 grid addresses, exact pure visual readout, aligned same-address donor')
    mods=full,d,ex,ref,st,joint,a
    opt=a.optimizer_for(model)
    ctrl=copy.deepcopy(model)
    old=a.optimizer_for(ctrl)
    a.STEPS=m.STEPS
    for t in (1,390):
        a.step((full,d,ex,ref,joint),ctrl,old,backbone,images,y,groups,t,True)
        m.update(mods,'base',backbone,model,opt,cache,y,groups,t,True)
        assert all(torch.equal(v,ctrl.state_dict()[k]) for k,v in model.state_dict().items())
    print('PASS: both warmup and adapted base update exactly match original training at pilot length')
    for arm in m.ARMS[1:]:
        other=copy.deepcopy(model)
        stats,counts,paths=m.update(mods,arm,backbone,other,a.optimizer_for(other),cache,y,groups,779,True)
        expected=allowed.sum(0) if arm=='balanced' else mask.sum(0)
        assert torch.isfinite(stats).all() and torch.equal(counts[0],expected) and min(paths['relative'])>0
        assert counts[5].sum()==0 if arm in ('gemini','paired') else counts[5].sum()>0
        print('PASS:',arm,'relative gradient',paths['relative'])


if __name__=='__main__':
    test()

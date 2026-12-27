"""Train-side spatial falsification test. No extra encoder, bias or threshold fitting."""
import torch
from torch.nn import functional as F

import ci33_null as base
from ci33_null import old, StreamingFit, apply, combine, donor, PI
from ci29_parent import check

ARMS = ('address', 'owner', 'sham', 'scramble', 'condition', 'other', 'edge', 'edge_sham')
PLAN = dict(primary='condition', secondary='address', kernel=3, seed=381713, width=128,
            rms=base.PLAN['rms'], fit=11646, outer=3124, uses_test=False, feature_cache=False,
            rule='condition: dAct>=.0005, equal TP>=5 and beat other and scramble on both; '
                 'address: dAct>=.0005, equal TP>=5. No promotions for secondary diagnostics.')


def grid(x):
    return x.reshape(*x.shape[:-1],9,16,5,5).transpose(-3,-2).reshape(*x.shape[:-1],45,80)


def cells(x):
    return x.reshape(*x.shape[:-2],9,5,16,5).transpose(-3,-2).reshape(*x.shape[:-2],3600)


def geometry(geo):
    x,y=grid(geo[:,:2].T)
    assert x.shape==y.shape==(45,80)
    dx=((x+1)*39.5-torch.arange(80,device=x.device)).abs().max()
    dy=((y+1)*22-torch.arange(45,device=y.device)[:,None]).abs().max()
    check(max(dx,dy)<1.e-5 and torch.equal(cells(grid(geo.T)),geo.T),'Incorrect spatial order')
    return float(max(dx,dy))


def adjoint(w):
    # Move local differencing to the sparse weights. Rows near edges must use
    # their actual neighbour count, not a zero-padded average of the weights.
    g=grid(w); count=F.avg_pool2d(torch.ones_like(g[:1,:1]),3,1,1)*9
    return w-cells(F.avg_pool2d(g/count,3,1,1)*9)


def basis(head):
    geometry(head['field'].geo)
    gen=torch.Generator().manual_seed(PLAN['seed']);dev=head['detail'].aq.device
    proj=torch.randn(1152,128,generator=gen)/1152**.5
    perm=torch.randperm(3600,generator=gen)
    return proj.to(dev),perm.to(dev),perm.argsort().to(dev)


def measurements(raw,local,aux,qr,groups,step):
    proj,perm,inv=qr;x=raw.flatten(1,2);n=len(x)//2
    aa,ar=aux['aa'],aux['ar'];wp=ar*local['z'][:,4:].sigmoid().unsqueeze(-1)
    def group(arm):
        w=F.one_hot(old.mapping(arm,x.device),4).float().T@wp
        return w/w.sum(-1,keepdim=True).clamp_min(1.e-12)
    own=group('paired');sham=group('wrong')
    weights=adjoint(torch.cat([aa,own,sham,own[:,:,perm]],1))
    wa,wo,ws,bad=weights.chunk(4,1);bad=bad[:,:,inv]
    check(weights.sum(-1).abs().max()<2.e-6,'Not a contrast')
    act,ob,wrong=(torch.cat([wa,wo,ws],1)@x).chunk(3,1)
    small=x@proj;mask=F.layer_norm(aux['c'],(128,)).tanh()
    j,_,ok=donor(mask,groups,step,False)
    other=mask.gather(0,j[...,None].expand_as(mask))
    patch=grid(small.transpose(1,2))
    edge=cells((patch-F.avg_pool2d(patch,3,1,1,count_include_pad=False)).abs()).transpose(1,2)
    factor=wo@small
    out=dict(address=act,owner=ob,sham=wrong,condition=factor*mask,scramble=(bad@small)*mask,
             other=factor*other*ok.repeat(2)[:,None,None],edge=own@edge,edge_sham=sham@edge)
    check(torch.equal(j[n:],j[:n,PI]+n),'Mirror donor mismatch')
    return {k:combine(v).contiguous() for k,v in out.items()},dict(donor=j[:n],valid=ok)

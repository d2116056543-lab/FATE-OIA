"""Executable regression checks for counterfactual supervision. No dataset scores."""
import argparse
import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci33_acr as recipe
from ci33_witness import Witness,OWNER


def dataset(data):
    from ci33_conditional import load
    from ci33_full_verify import digest
    from ci30_audit import sha
    torch.set_num_threads(1)
    ref=json.loads((data/'ci29_ci33acr01'/'manifest.json').read_bytes())
    names=json.loads((data/'ci27_scan01'/'data.json').read_bytes())['names']
    labels={};base=data/'ci28_scores01'
    files=json.loads((base/'COMPLETE.json').read_bytes())['files']
    for name in ('oof0','oof1','oof2','oof3','outer'):
        src=base/(name+'.npz');assert sha(src)==files[name]
        with np.load(src,allow_pickle=False) as z:labels.update(zip(z['names'].tolist(),z['y']))
    prefixes=np.array([Path(n).stem.split('_')[0] for n in names])
    excluded=set(load(data,'cal')[3])|set(load(data,'outer')[3])
    fit=[i for i,g in enumerate(prefixes) if g not in excluded]
    assert len(fit)==11646 and digest(fit)==ref['split'][0]
    assert len(labels)==len(names)==16082 and set(names)==set(labels)
    group=torch.tensor(np.unique(prefixes,return_inverse=True)[1].reshape(-1))
    y=torch.tensor(np.stack([labels[n] for n in names]),dtype=torch.float32)
    valid_count=bad_old=0
    for epoch in (2,3,4):
        order=fit.copy();random.Random(ref['seed']+epoch).shuffle(order)
        for start in range(0,len(order),30):
            ids=order[start:start+30];g=group[ids].repeat(2);n=len(ids)
            t=(epoch-1)*389+start//30+1
            targets=torch.cat((y[ids],y[ids][:,recipe.dual.FLIP]))
            bank,v,e=recipe.donors(targets,g,t);assert v.dtype==e.dtype==torch.bool
            valid_count+=int(v[:n].sum())
            old=v.long()
            for arm,ix in bank.items():
                assert torch.equal(ix[n:],ix[:n,recipe.diag.PI]+n)
                same=g[ix]==g[:,None]
                assert not (same&v).any(),(t,arm)
                if arm!='random':assert not ((e.gather(0,ix)==e)&v).any(),(t,arm)
                conflict=int(same[old].sum());bad_old+=int(conflict>0)
                if t==584:print('584',arm,'valid',int(v.sum()),'true violations',int(same[v].sum()),'old false hits',conflict)
            assert not ((targets[:,:4].gather(0,bank['opposed'])==targets[:,:4])&v&e).any()
    print('PASS 1167 batches, CPU draw, native eligible slots',valid_count,'old guard false alarms',bad_old)


def check():
    torch.manual_seed(631);torch.set_num_threads(2)
    p=SimpleNamespace(mod=SimpleNamespace(addon=addon,exchange=exchange))
    signs=nn.functional.one_hot(torch.tensor(OWNER),4).T.float();signs[:,15:]*=-1
    f=addon.Field(exchange.Field(torch.rand(25)*.7+.1,torch.ones(16)/16,signs))
    template=nn.ModuleDict({'field':f,'detail':Witness()})
    n=10;raw=torch.randn(n*2,144,25,1152);y=torch.zeros(n,25);groups=torch.arange(n).repeat(2)
    y[:4,:4]=1;y[:4,[4,7]]=1;y[2:4,[13,16]]=1;y[4:6,[19,22]]=1
    y=torch.cat((y,y[:,recipe.dual.FLIP]));bank,valid,empty=recipe.donors(y,groups,390)
    assert valid.dtype==empty.dtype==torch.bool
    for k,index in bank.items():
        assert torch.equal(index[n:],index[:n,recipe.diag.PI]+n)
        assert (groups[index][valid]!=groups[:,None].expand_as(valid)[valid]).all()
        if k!='random':assert (empty.gather(0,index)[valid]!=empty[valid]).all()
    sel=empty&valid;assert (y[:,:4].gather(0,bank['opposed'])[sel]!=y[:,:4][sel]).all()
    assert not recipe.donors(y,groups*0,390)[1].any()
    identity=torch.arange(2*n)[:,None].expand(-1,4)
    for k in recipe.ARMS:
        h=copy.deepcopy(template);loss,info,counts=recipe.objective(p,h,raw,y,groups,k,390,True)
        loss.backward();assert torch.isfinite(loss) and all(v.grad is None or torch.isfinite(v.grad).all() for v in h.parameters())
        if k in bank or k=='combined':assert info['blocked'] and counts.shape==(12,4)
        with torch.no_grad():
            s=recipe.diag.extract(p.mod,h,raw,False);out=recipe.diag.read(p.mod,h,s,s['live'])[0]
            eq=s['energy']+recipe.remix(h['detail'],s,identity)@h['field'].states.T
            torch.testing.assert_close(eq,out['energy'],rtol=0,atol=0)
        print(k,float(loss.detach()),tuple(counts.shape))
    print('PASS mirror and prefix matching, donor labels, no legal donors, blocked gradients, exact energy')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path);args=parser.parse_args()
    check()
    if args.data:dataset(args.data)

"""Crossover audit in the original evaluation batches; never store encoder grids."""
import numpy as np
import torch
from ci29_parent import SEED,check
from ci33_trial import encode
import ci33_increment as diag
from ci33_square_trial import intervention,restored


def addresses(rows,n):
    match=np.repeat(np.arange(n)[:,None],4,axis=1);swap=match.copy()
    ids=rows[:,3:];actions=rows[:,0,None]
    match[ids,actions]=ids[:,[2,3,0,1]];swap[ids,actions]=ids[:,[3,2,1,0]]
    for p in (match,swap):
        np.testing.assert_array_equal(np.sort(p,axis=0),np.repeat(np.arange(n)[:,None],4,axis=1))
    return match,swap


def append(bank,arm,s):
    # Conditions and their queries are temporary outputs, not a backbone feature cache.
    bank.setdefault(arm,[]).append(torch.stack([torch.stack(s[k].chunk(2),1) for k in ('c','live')],1))


@torch.no_grad()
def crossover(root,p,nets,rows,bank,reference,smoke=False,split=()):
    from fate_oia.engine.ci26_base import OrderedImages,truth,log
    from fate_oia.engine.train_ci26 import check_batch_names
    from ci33_align import read as split_read
    n=len(p.names);mapping=addresses(rows,n);pos=0;out={k:[] for k in nets}
    target=30 if smoke else n
    bank={k:torch.cat(v) for k,v in bank.items()}
    if smoke:
        mapping=[np.repeat(np.roll(np.arange(target),shift)[:,None],4,axis=1) for shift in (1,2)]
    loader=OrderedImages(p.eval_ds,p.cfg,30,1 if smoke else 3,SEED+1)
    for batch in loader.order(p.outer[:target]):
        size=check_batch_names([batch],p.names,pos);ix=slice(pos,pos+size)
        check(np.array_equal(truth(batch).numpy(),p.y[ix]),'Second pass labels')
        raw=encode(p,batch['image'].cuda(non_blocking=True));ids=[torch.as_tensor(a[ix],device='cuda') for a in mapping]
        def retrieve(memory,index):
            native=memory[:,0][index,torch.arange(4,device='cuda')]
            flip=memory[:,1][index[:,diag.PI],torch.arange(4,device='cuda')]
            return torch.cat((native,flip))
        for arm,h in nets.items():
            s=diag.extract(p.mod,h,raw,False)
            live=(split_read(p.mod,h,s,s['live'],arm) if arm in split else diag.read(p.mod,h,s,s['live']))[0]
            np.testing.assert_array_equal(torch.stack(live['z'].chunk(2),1).cpu().numpy(),reference[arm][ix])
            for i,key in enumerate(('c','live')):
                check(torch.equal(torch.stack(s[key].chunk(2),1),bank[arm][ix,i]),'Condition drift')
            cm,cw=[retrieve(bank[arm][:,0],index) for index in ids]
            qm,qw=[retrieve(bank[arm][:,1],index) for index in ids]
            value=[restored(intervention(h,s,q,c)[0]) for q,c in [(qm,cm),(qm,cw),(qw,cm),(qw,cw)]]
            out[arm].append(torch.stack(value,-1).cpu().numpy())
        pos+=size;del raw
        if not smoke and (pos==size or pos%900==0 or pos==target):log(root,'quartets',n=pos)
    check(pos==target,'Second coverage')
    if smoke:return {}
    return {k+'_values':np.concatenate(v)[rows[:,3:],rows[:,0,None]] for k,v in out.items()}

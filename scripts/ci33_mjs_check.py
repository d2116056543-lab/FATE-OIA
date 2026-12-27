"""Independent, brute-force state and gradient checks on the real fit-only labels."""
import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci28_fcrd as source
import ci33_mjs as method
from ci33_moments import population
from ci33_conditional import load
from ci33_full_verify import digest
from ci30_audit import save,sha


def audit_batches(data):
    base=data/'ci28_scores01';labels={};ix=[]
    for name in ('oof0','oof1','oof2','oof3','outer'):
        with np.load(base/(name+'.npz'),allow_pickle=False) as f:labels.update(zip(f['names'].tolist(),f['y']))
    names=json.loads((data/'ci27_scan01'/'data.json').read_bytes())['names']
    exclude=set(load(data,'cal')[3])|set(load(data,'outer')[3]);fit=[i for i,n in enumerate(names) if Path(n).stem.split('_')[0] not in exclude]
    ref=json.loads((data/'ci29_ci33sd01'/'manifest.json').read_bytes());assert digest(fit)==ref['split'][0]
    for e in (1,2,3,4):
        ids=fit.copy();random.Random(ref['seed']+e).shuffle(ids)
        a=np.array([labels[names[i]] for i in ids]);batches=[a[i:i+30] for i in range(0,len(a),30)]
        ix.append(dict(epoch=e,order=digest(ids),original=sum(not t[:,16].any() for t in batches),
                       with_flip=sum(not t[:,[13,16]].any() for t in batches)))
    return ix


def run(data):
    torch.manual_seed(113);torch.set_num_threads(2);y=population(data,'outer');tables=method.compile_tables(y)
    assert [(r['native'],len(r['states']),len(r['severed'])) for r in tables]==[(100,100,284),(217,290,908)]
    augmented=np.vstack((y,y[:,method.dec.PI]));allrows=method.tensors(tables,'cpu',torch.float64)
    records=[]
    for rec,row in zip(tables,allrows):
        yc=torch.tensor(augmented[:,rec['ids']],dtype=torch.float64);t=yc[:9];x=torch.randn_like(t,requires_grad=True)
        code=(yc.long()*row['powers']).sum(1)
        for name in ('states','severed'):
            states,prior,key,codes=row[name];assert (key[code]>=0).all()
            torch.testing.assert_close(states[key[code]],yc)
            torch.testing.assert_close(prior.softmax(0)@states,row['eta'].sigmoid(),atol=1.e-13,rtol=0.)
        # All 2^14 assignments, including unseen ones: independent closed form vs enumeration.
        full=((torch.arange(1<<x.shape[1])[:,None]&row['powers'])!=0).double()
        wrong=full[None]-t[:,None];diff=(wrong*x[:,None]).sum(2);cost=(wrong.abs()*row['omega']).sum(2)
        nll,lc=method.independent(x,t,row['omega']);truth_nll=diff.logsumexp(1)
        truth_lc=method.smooth((diff+.25*cost).masked_fill(cost==0,-torch.inf).logsumexp(1))
        for a,b in [(nll,truth_nll),(lc,truth_lc)]:
            torch.testing.assert_close(a,b,atol=1.e-11,rtol=0.)
            torch.testing.assert_close(torch.autograd.grad(a.sum(),x,retain_graph=True)[0],torch.autograd.grad(b.sum(),x,retain_graph=True)[0],atol=1.e-11,rtol=0.)
        for mode in ('joint','severed'):
            s,p,*_=row['states' if mode=='joint' else mode];a,b=method.structured(x,t,row,mode)
            posterior=((x-row['eta'])@s.T+p).softmax(1);grad=torch.autograd.grad(a.sum(),x,retain_graph=True)[0]
            torch.testing.assert_close(grad,posterior@s-t,atol=1.e-12,rtol=0.)
            assert torch.autograd.gradcheck(lambda q:sum(method.structured(q,t,row,mode)).sum(),(x,),fast_mode=True)
        a,b=method.structured(x,t,row,'cavity');aa=torch.autograd.grad(a.sum(),x)[0];bb=torch.autograd.grad(b.sum(),x)[0]
        assert not aa[:,:2].any() and not bb[:,2:].any() and aa[:,2:].norm()>0 and bb[:,:2].norm()>0
        records.append(dict(real=len(rec['states']),native=rec['native'],severed=len(rec['severed']),omega=rec['omega']))
    p=SimpleNamespace(mod=SimpleNamespace(addon=addon,exchange=exchange),tables=method.tensors(tables,'cpu'))
    f=addon.Field(exchange.Field(torch.tensor(y.mean(0)).float(),torch.ones(16)/16,source.polarities()))
    net=nn.ModuleDict({'field':f,'detail':method.old.Witness()});xx=torch.randn(8,144,25,1152);g=torch.arange(4).repeat(2)
    target=torch.tensor(np.vstack((y[:4],y[:4,method.dec.PI]))).float()
    for on in (False,True):
        for k in method.ARMS:
            net.zero_grad(set_to_none=True);loss,info,stats=method.objective(p,net,xx,target,g,k,on,k!='original')
            loss.backward();assert torch.isfinite(loss) and all(v.grad is None or torch.isfinite(v.grad).all() for v in net.parameters())
            if k=='original':ref=float(loss)
            else:assert info['base']==ref
            assert not net['field']._forward_hooks and not net['detail']._forward_hooks
    batches=audit_batches(data);sel=y[:,16]
    record=dict(data=len(y),label16=int(sel.sum()),action_not_set=int((sel&~y[:,3]).sum()),
                simultaneous_limit=int((sel&y[:,22:].any(1)).sum()),batches=batches,tables=records,hash=digest(tables),
                source=sha(Path(method.__file__)),checker=sha(Path(__file__)))
    save(data/'ci33_mjs_preflight.json',record)
    print('PASS: all configurations, marginal and gradient identities, fit coverage, hook cleanup',record)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);run(ap.parse_args().data)

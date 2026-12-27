"""Fixed-logit counterfactual of the D0 loss change, not a training result."""
import argparse
from pathlib import Path
import numpy as np
from ci33_ground_verify import load, audit, dec, check, OWNER, read
from ci33_path_audit import side


def pressure(z,u,y,g,d,verify=False):
    diff=z[:,None]-z[None,:]
    eligible=(y[:,None]&~y[None,:])&(g[:,None]!=g[None,:])[...,None]
    w=eligible*np.exp(-np.abs(u[:,None]-u[None,:]))
    cap=3.;loss_arg=.35-diff
    smooth=dec.sigmoid(loss_arg)/(1.+np.logaddexp(0.,loss_arg)/cap)**2
    def norm(v):return v/np.maximum(v.sum((0,1)),1.e-6)
    def reduce(v):return v.sum(0)-v.sum(1)
    # z is the pre-message 75:25 action readout used by Witness.objective.
    shared=(dec.sigmoid(z)-y)/z.size
    shared+=.1*.5/4*reduce(norm(eligible*(1.+(diff<=0))*np.exp(-abs(diff)))*dec.sigmoid(-diff))
    rows=[]
    for wi in (w*np.exp(-2.*d),w):
        force=norm(wi)*smooth
        aux=.25/4*reduce(force)
        gradient=shared+aux
        if verify:
            import torch
            from torch.nn import functional as F
            import ci33_witness as witness
            import ci33_dual as dual
            t=torch.tensor(z,requires_grad=True);target=torch.tensor(y,dtype=t.dtype)
            # Extra labels carry zero gradient to the four checked logits.
            extra=torch.zeros((len(t),21),dtype=t.dtype)
            rank=dual.ranking(torch.cat([t,extra],1),torch.cat([target,extra],1),
                              torch.tensor(np.unique(g,return_inverse=True)[1].reshape(-1)))
            loss=F.binary_cross_entropy_with_logits(t,target)+.1*rank+.25*witness.compare(t,torch.tensor(wi),.35)
            ref=torch.autograd.grad(loss,t)[0].numpy()
            np.testing.assert_allclose(gradient,ref,rtol=1.e-7,atol=1.e-10)
        rows.append((gradient,aux,force))
    return rows


def audit_split(data,part):
    root=data/'ci33_ground01';a=load(data,root,part)
    with np.load(root/(part+'.npz'),allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],a['names']);v=f['views'].astype(float);u=f['field'].astype(float)
    y=a['y'];n=len(y);rng=np.random.default_rng(900173);agg=np.zeros((2,2,4));init=[]
    def restore(x):return .75*x+.25*x.reshape(2,-1,4)[::-1,:,[0,1,3,2]].reshape(-1,4)
    for rep in range(12):
        order=rng.permutation(n);record=np.zeros((n,2,2,4))
        for j in range(0,n,30):
            ix=order[j:j+30];target=np.concatenate((y[ix],y[ix][:,dec.PI]))
            group=np.tile(a['group'][ix],2);raw=np.concatenate([v[ix,k,:4] for k in range(2)])
            early=np.concatenate([u[ix,k,:4] for k in range(2)])
            z=restore(raw);r=target[:,4:].astype(float);d=abs(r[:,None]-r[None,:])@np.eye(4)[OWNER]
            vals=pressure(z,early,target[:,:4],group,d,verify=not j and not rep)
            for k,(grad,aux,f) in enumerate(vals):
                agg[k,0]+=f.sum((0,1));agg[k,1]+=(f*(d>0)).sum((0,1))
                for m,vv in enumerate([grad,aux]):
                    pull=restore(vv);record[ix,k,m]=abs(pull[:len(ix)])+abs(pull[len(ix):, [0,1,3,2]])
        init.append(record)
    values=np.asarray(init);g=values.mean(0);b=a['live']>=dec.logit(a['tau']);truth=side(y[:,4:]);silent=~truth.any(-1)
    fn=~b[:,2:4]&y[:,2:4];fp=b[:,2:4]&~y[:,2:4];sup=truth[:,:,:3].any(-1);rest=truth[:,:,3:].any(-1)
    masks=dict(silent=silent,silent_fn=silent&fn,silent_fp=silent&fp,restriction_fp=rest&~sup&fp,
               support_fn=sup&fn,all=np.ones_like(silent))
    out={}
    for tag,mask in masks.items():
        row=dict(n=int(mask.sum()))
        for j,k in enumerate(['explicit_readout','pair_only']):
            vals=values[:,:,:,j,2:4];sums=(vals*mask[None,:,None,:]).sum((1,3))
            ratio=sums[:,1]/sums[:,0];row[k]=dict(ratio=float(sums[:,1].sum()/sums[:,0].sum()),
                min=float(ratio.min()),max=float(ratio.max()))
        out[tag]=row
    x=g[:,0,0,2:].ravel();w=g[:,1,0,2:].ravel()
    return dict(unequal_gradient_share=(agg[:,1]/agg[:,0]).tolist(),slices=out,
                combined_cosine=float(x@w/(np.linalg.norm(x)*np.linalg.norm(w))),
                relative_shift=float(np.linalg.norm(x-w)/np.linalg.norm(x)))


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--data',type=Path,required=True);data=arg.parse_args().data
    result={m:audit_split(data,m) for m in ('cal','outer')}
    for k,r in result.items():
        print(k,r['unequal_gradient_share'],r['combined_cosine'],r['relative_shift'])
        for tag,row in r['slices'].items():print(tag,row['n'],row['explicit_readout']['ratio'],row['pair_only']['ratio'])
    result.update(legacy=read(data/'ci29_ci33binding01/remote_verified.json')['different_mass_legacy'],
                  code=audit.sha(Path(__file__)),source=audit.sha(data/'ci33_ground01/COMPLETE.json'),seed=900173,shuffles=12,
                  scope='Fixed pilot on pseudo-batches, derivative w.r.t. mixed action logits pulled back to both views. Omits separate field/local task, witness-only and separation gradients; NOT a model update or a prediction of final metrics.')
    audit.save(data/'ci33_ground01/pair_pressure.json',result)

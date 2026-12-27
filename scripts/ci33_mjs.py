"""Training-only action/predicate state supervision. Deployment remains the CI33 head."""
import numpy as np
import torch
from torch.nn import functional as F
import ci33_witness as old
import ci30_predicate as dec
from ci29_parent import check


ARMS=('original','independent','severed','joint','cavity')
GROUPS=((0,1,*range(4,13)),(2,3,*range(13,25)))
PLAN=dict(old.PLAN,first_aux_step=1,local_start=390,aux_weight=.15,prior_eps=.5,
          cost=.25,competitor=.5,cost_cap=4.,primary='joint',alternative='cavity',
          min_action=.7568,min_tp=10,min_reason=.5055,min_reason_tp=0,min_tail=-.0015,
          min_control=5,min_raw_phi=-.0005,min_content=.30,extra_params=0)


def compile_tables(labels):
    y=np.asarray(labels);assert y.ndim==2 and y.shape[1]==25 and y.dtype==bool
    augmented=np.vstack((y,y[:,dec.PI]));tables=[]
    for ids in GROUPS:
        x=augmented[:,ids];s,n=np.unique(x,axis=0,return_counts=True)
        p=(n+.5)/(n.sum()+.5*len(n));mu=p@s;var=mu*(1.-mu)
        assert (var>0).all()
        w=np.clip(np.sqrt(np.median(var)/var),1.,4.)
        # Preserve both within-block distributions exactly. Merely permuting columns
        # can delete true combinations from the support and make their NLL infinite.
        def marginal(cols):
            group,idx=np.unique(s[:,cols],axis=0,return_inverse=True)
            return group,np.bincount(idx.reshape(-1),weights=p)
        act,pa=marginal(slice(None,2));rea,pr=marginal(slice(2,None))
        off=np.c_[np.repeat(act,len(rea),axis=0),np.tile(rea,(len(act),1))]
        q=np.outer(pa,pr).ravel();np.testing.assert_allclose(q@off,mu,rtol=0,atol=2.e-14)
        tables.append(dict(ids=list(ids),native=len(np.unique(y[:,ids],axis=0)),states=s.astype(int).tolist(),
                           counts=n.tolist(),mass=p.tolist(),pi=mu.tolist(),omega=w.tolist(),
                           severed=off.astype(int).tolist(),severed_mass=q.tolist()))
    return tables


def tensors(tables,device,dtype=torch.float32):
    def vec(x):return torch.as_tensor(x,device=device,dtype=dtype)
    result=[]
    for rec in tables:
        index=torch.tensor(rec['ids'],device=device);powers=1<<torch.arange(len(index),device=device)
        row=dict(ids=index,powers=powers,eta=vec(dec.logit(rec['pi'])),omega=vec(rec['omega']))
        for name,mass in [('states','mass'),('severed','severed_mass')]:
            v=vec(rec[name]);code=(v.long()*powers).sum(1);key=code.new_full((2**len(index),),-1)
            key[code]=torch.arange(len(code),device=device)
            row[name]=(v,vec(np.log(rec[mass])),key,code)
        result.append(row)
    return result


def smooth(u):
    # C1 at 0 and 2. The positive tail has decreasing slope, not bounded value.
    return torch.where(u<0,u.clamp_max(0.).exp(),torch.where(u<=2.,1.+u,3.+(u-2.).clamp_min(0.).log1p()))


def independent(x,t,omega):
    nll=F.binary_cross_entropy_with_logits(x,t,reduction='none').sum(1)
    # Partition all wrong configurations by their first mismatched bit.
    a=(1.-2.*t)*x+PLAN['cost']*omega
    right=torch.flip(torch.cumsum(torch.flip(F.softplus(a),[1]),1),[1])
    v=torch.logsumexp(a+F.pad(right[:,1:],(0,1)),1)
    return nll,smooth(v)


def structured(x,t,row,mode):
    sign=row['powers'];target=(t.long()*sign).sum(1)
    states,prior,key,codes=row['severed' if mode=='severed' else 'states']
    pos=key[target]
    # At inference the state table is absent. Only actual fitting rows enter this loss.
    u=x-row['eta']
    if mode=='cavity':
        # Withhold the target block's visual logits. The other block must explain
        # its label under the empirical joint, not via the answer's own score.
        def predict(cols,mask):
            logits=u[:,cols]@states[:,cols].T+prior
            ok=(target[:,None]&mask)==(codes[None]&mask)
            return logits.logsumexp(1)-logits.masked_fill(~ok,-torch.inf).logsumexp(1)
        return predict(slice(2,None),3),predict(slice(None,2),~3)
    logits=u@states.T+prior
    truth=logits.gather(1,pos[:,None])
    nll=logits.logsumexp(1)-truth[:,0]
    w=row['omega'];cost=((1.-2.*t)*w)@states.T+(t*w).sum(1,keepdim=True)
    comp=(logits-truth+PLAN['cost']*cost).scatter(1,pos[:,None],-torch.inf)
    return nll,smooth(comp.logsumexp(1))


def auxiliary(z,y,tables,mode):
    values=[]
    for row in tables:
        x,t=(v.index_select(1,row['ids']) for v in (z,y))
        if mode=='independent':a,b=independent(x,t,row['omega'])
        else:a,b=structured(x,t,row,mode)
        values.append((a+(1. if mode=='cavity' else PLAN['competitor'])*b).mean())
    return PLAN['aux_weight']*sum(values)


def objective(p,h,raw,y,g,k,active,probe):
    if k=='original':return old.objective(p,h,raw,y,g,'paired',active,active and probe)
    # Keep the original expression, operation order and single forward pass unchanged.
    captured=[]
    def observe(_,args,out):captured.append((out[0] if isinstance(out,tuple) else out)['z'])
    hooks=[h[n].register_forward_hook(observe) for n in ('field','detail')]
    try:base,_,counts=old.objective(p,h,raw,y,g,'paired',active,False)
    finally:
        for handle in hooks:handle.remove()
    check(len(captured)==1+int(active),'Missing auxiliary input')
    extra=sum(auxiliary(z,y,p.tables,k) for z in captured)
    info={}
    if probe:
        def grad(loss,w):return torch.autograd.grad(loss,w,retain_graph=True)[0]
        anchor=h['detail'].kv.weight if active else h['field'].bias
        a=grad(base,anchor).flatten();b=grad(extra,anchor).flatten()
        dz=grad(extra,captured[-1]);na=a.norm();nb=b.norm()
        check(torch.isfinite(dz).all() and na>0 and nb>0 and dz[:,:4].norm()>0 and dz[:,4:].norm()>0,'Disconnected loss')
        info=dict(base=float(base.detach()),extra=float(extra.detach()),ratio=float(nb/na),cosine=float(F.cosine_similarity(a,b,0)),
                  action=float(dz[:,:4].norm()),reason=float(dz[:,4:].norm()),tail16=float(dz[:,16].norm()))
    return base+extra,info,counts

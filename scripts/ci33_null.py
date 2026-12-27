"""Measure conditional signal outside a frozen local KV map, without caching image features."""
import torch
from torch.nn import functional as F
from ci29_parent import check
import ci33_witness as old
from ci33_increment import PI, donor

ARMS = ('global', 'selected', 'unread', 'predicate', 'wrong', 'retained', 'full', 'condition', 'mispaired')
PLAN = dict(primary='predicate', rms=.35, width=1152, seed=626543, mode='one Newton step on fixed logits',
            minimum=.0005, donor='same action random other prefix, same paired views',
            no_feature_cache=True, supervised_fit=11646, evaluation=3124, uses_test=False)


def basis(head):
    w=head['detail'].kv.weight.detach().double()
    check(w.shape==(256,1152),'Unexpected local projection')
    q,r=torch.linalg.qr(w.T,mode='reduced')
    check(r.diag().abs().min()>1.e-7 and (w-(w@q)@q.T).abs().max()<1.e-9,'Unstable row basis')
    gen=torch.Generator().manual_seed(PLAN['seed'])
    u=torch.randn(1152,128,generator=gen,dtype=torch.float64).to(q.device)
    u=torch.linalg.qr(u-q@(q.T@u),mode='reduced')[0]
    check((w@u).abs().max()<1.e-9,'Not a null basis')
    return q.float(),u.float()


def combine(t):
    a,b=t.chunk(2)
    return .75*a+.25*b[:,PI]


def measurements(raw, local, aux, qr, groups, step):
    x=raw.flatten(1,2);q,u=qr
    aa,ar=aux['aa'],aux['ar']; unseen=(aa==0).float()
    check(aa.shape[2]==3600 and ((aa>0).sum(-1)==96).all() and ((ar>0).sum(-1)==48).all(),'Wrong budget')
    wp=ar*local['z'][:,4:].sigmoid().unsqueeze(-1)
    def support(arm):
        owner=old.mapping(arm,x.device)
        mass=F.one_hot(owner,4).float().T@wp
        outside=mass*unseen
        frac=outside.sum(-1)/mass.sum(-1).clamp_min(1.e-12)
        # Use the original total mass: a nearly fully covered predicate should
        # not turn a single stray patch into an entire new observation.
        normalized=outside/mass.sum(-1,keepdim=True).clamp_min(1.e-12)
        return normalized,frac
    maps,coverage=support('paired');wrong,_=support('wrong')
    center=x.mean(1,keepdim=True)
    def pooled(mask):
        return mask@x-mask.sum(-1,keepdim=True)*center
    a=pooled(aa);p=pooled(maps);b=pooled(wrong)
    def discarded(z):return z-(z@q)@q.T
    z=discarded(p);n=len(x)//2
    signal=F.layer_norm(aux['c'],(128,)).tanh()
    j,_,ok=donor(signal,groups,step,False)
    # Only the diagnostic control needs another image. A live condition must
    # remain identical for singleton inference and arbitrary batch composition.
    target=signal.gather(0,j[...,None].expand_as(signal))
    factor=p@u
    feat={'global':discarded(center).expand(-1,4,-1),'selected':discarded(a),
          'unread':discarded(pooled(unseen/3504.)), 'predicate':z,'wrong':discarded(b),
          'retained':p@q,'full':p,'condition':factor*signal,
          'mispaired':factor*target*ok.repeat(2)[:,None,None]}
    # Subtracting the global mean makes the uniform unread arm equivalent to
    # the negative unweighted mean on the selected set (up to a scale).
    out={k:combine(v).contiguous() for k,v in feat.items()}
    check(torch.equal(j[n:],j[:n,PI]+n),'Unpaired orientations')
    layers=z.reshape(len(x),4,3,384).square().sum(-1)
    return out,dict(outside=combine(coverage),energy=combine(layers),donor=j[:n],valid=ok)


class StreamingFit:
    """Accumulate centered Newton statistics, then solve one regularized system per action."""
    def __init__(self):
        self.n=0; self.s={}

    def add(self, features, base, y):
        p=base.double().sigmoid().T.contiguous().unsqueeze(-1)
        e=y.double().T.unsqueeze(-1)-p; h=p*(1-p)
        self.n+=len(base)
        for k,t in features.items():
            x=t.transpose(0,1).double();xw=h*x
            stats=[x.sum(1),xw.sum(1),h.sum(1),e.sum(1),x.transpose(1,2)@e,x.transpose(1,2)@xw,
                   x.square().sum((1,2))]
            if k not in self.s:self.s[k]=stats
            else:
                for a,b in zip(self.s[k],stats):a.add_(b)

    def solve(self):
        result={}
        for k,(sx,hx,sh,se,r,g,norm) in self.s.items():
            m=sx/self.n
            b=r.squeeze(-1)-m*se
            h=g-m[:,:,None]*hx[:,None,:]-hx[:,:,None]*m[:,None,:]+sh[:,:,None]*m[:,:,None]*m[:,None,:]
            prior=(norm/self.n-m.square().sum(1))/PLAN['rms']**2
            check(torch.isfinite(h).all() and prior.min()>0,'Degenerate features: '+k)
            h.diagonal(dim1=-2,dim2=-1).add_(prior[:,None])
            h=.5*(h+h.transpose(1,2))
            w=torch.cholesky_solve(b.unsqueeze(-1),torch.linalg.cholesky(h)).squeeze(-1)
            err=(h@w.unsqueeze(-1)).squeeze(-1)-b
            check(torch.isfinite(w).all() and err.norm() < 1.e-8*(1.+b.norm()),'Fit instability: '+k)
            result[k]=(m,w)
        return result


def apply(features,params):
    return {k:((features[k].double()-m)*w).sum(-1) for k,(m,w) in params.items()}

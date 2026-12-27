'''Fit a protected lateral read and a within-role allocation on the same RGB head.'''
import torch
from torch.nn import functional as F
from ci33_increment import norm,extract,read
from ci33_witness import read as attend, action_mix
from ci33_pivot_rgb import decompose
from ci33_daw import balanced_weights,average
from ci30_predicate import PI


ACT = ('plain', 'opposite', 'orbit', 'no_anchor')
EXP = ('local','opposite','orbit','within')
PLAN = dict(fit=11646,outer=3124,cal=1312,seed=334121,epochs=1,batch=30,steps=389,
            primary='orbit',act=list(ACT),exp=list(EXP),train='frozen four-epoch pilot, adapters only',
            mirror=.25,cache=False,test=False,wd=.03,action_lr=.01,reason_lr=.00025,
            static=.15,pair=.2,temperature=1.,clip=.5,read=[48,96],
            gate='Both macros up vs parent, action matched TP >=8/3, reason >=0, outer p<.05. '
                 'Beat plain and wrong-side action, local and wrong-side reason by matched TP. No front bit changes.')
SIDE=(PI[13:]-13).tolist()
OWNER=[0]*3+[1]*3+[0]*3+[1]*3


def paired(t):return t.roll(len(t)//2,0)[:,SIDE]


def mix(t):
    other=paired(t)
    def f(x,y):return torch.logaddexp(F.logsigmoid(x)+x.new_tensor(.75).log(),F.logsigmoid(y)+y.new_tensor(.25).log())
    return f(t,other)-f(-t,-other)


def conserve(base,correction,weight):
    # Normalize in the actual message coordinates, not the Euclidean gradient coordinates.
    m=F.softplus(base)*weight;u=F.softplus(base+correction)*weight
    def mass(x):return x.reshape(-1,4,3).sum(-1,keepdim=True)
    p=(u.reshape(-1,4,3)*(mass(m)/mass(u).clamp_min(1.e-30))).flatten(1)/weight
    return p+torch.log(-torch.expm1(-p))


def conditional(energy,shift,states):
    x=energy.reshape(-1,4,4)
    u=x+(shift@states[:,2:].T).reshape(x.shape)
    return (u-u.logsumexp(1,keepdim=True)+x.logsumexp(1,keepdim=True)).reshape(-1,16)


def cross_rank(z,y,groups,owner):
    # Same reason across distinct prefixes in the same action stratum. Silence is a reporting label.
    pair=(y[:,None]>y[None,:])&(groups[:,None]!=groups[None,:])[:,:,None]&(owner[:,None]==owner[None,:])
    count=pair.sum((0,1));values=(F.softplus(.5-z[:,None]+z[None,:])*pair).sum((0,1))
    return average(values/count.clamp_min(1),count>0),count


def within_rank(z,y):
    t=z.reshape(-1,4,3);v=y.reshape(-1,4,3);pair=v[:,:,:,None]>v[:,:,None,:]
    count=pair.sum((0,2,3));val=(F.softplus(.5-t[:,:,:,None]+t[:,:,None,:])*pair).sum((0,2,3))
    return average(val/count.clamp_min(1),count>0),count


@torch.no_grad()
def context(p,raw,pars):
    import ci33_bpe as patch
    h=p.net;f=h['field'];m=h['detail'];s=extract(p.mod,h,raw,False)
    loc,aux,_,both=read(p.mod,h,s,s['live'])
    v=norm(m.kv(raw.flatten(1,2)).chunk(2,-1)[1]);w,i=s['ar'][:,9:].topk(48,-1)
    x=v[torch.arange(len(v),device=v.device)[:,None,None],i]
    u=patch.patch_stats((x*m.rout[9:,None]).sum(-1),w)
    moments=(.75*u+.25*paired(u))[:,:,[1,2]]
    dx=((moments-pars[0])*pars[1]).sum(2).clamp(-1.5,1.5)
    r=s['r'][:,9:].double();a=mix(r);w=(f.signs*F.softplus(f.factor))[:,9:].double().abs().sum(0)
    target=mix(r+dx);base=conserve(a,target-a,w)
    c=s['c'];zero=m.cond(torch.zeros_like(c));cond=m.cond(c)
    _,diff,_=decompose(m.aq+zero,cond-zero)
    s.update(ref=loc,aux=aux,both=both,change=diff[:,2:],q=m.aq+cond,q0=m.aq+zero,
             dx=dx,weight=w,base=base,mean=v.mean(1,keepdim=True),evidence=a)
    return s


def address(s,param,mode,static=False):
    base=s['q0' if static else 'q'][:,2:]
    direction=s['change']
    if mode=='opposite':direction=direction[:,[1,0]]
    # Identity initialization. Only the query changes, never the scoring condition or K/V.
    d=param[0]
    if not static and mode!='plain':d=d+param[1]*direction.tanh()
    tangent=decompose(base,d)[1]
    return torch.cat((s['live'][:,:2],norm(base+tangent)),1)


def response(m,s,query):
    x,att=attend(query,s['k'],s['v'],96);c=s['c']
    def score(h):
        u=m.path[0](h)+m.path[1](c)+m.path[2](h*m.path[3](c).tanh())
        return (F.gelu(norm(u))*m.aout).sum(-1)
    return (score(x)-score(s['aux']['h']))[:,2:],x[:,2:],att[:,2:]


def deployment(p,s,shift):
    st=p.net['field'].states.double();e=s['ref']['energy'].double()
    change=conditional(e,shift.double(),st)
    def marginal(x):return p.mod.addon.marginal(x,st)[:,2:]
    da=marginal(change)-marginal(e)
    delta=.75*da+.25*da.roll(len(da)//2,0)[:,[1,0]]
    return s['both'][:,2:4].double()+delta,delta


def allocate(s,param,h,mode):
    # A predicate is judged against the visual content read by the corresponding action.
    other=h[:,[1,0]] if mode=='opposite' else h
    x=s['hr'][:,9:]-s['mean']
    if mode!='local':x=x-other.detach()[:,OWNER]
    signal=(x*param).sum(-1).double()
    dx=PLAN['clip']*torch.tanh((.75*signal+.25*paired(signal))/PLAN['clip'])
    return conserve(s['base'],dx,s['weight']),dx


def extra_message(p,s,delta):
    f=p.net['field'];w=(f.signs*F.softplus(f.factor))[:,9:].double()
    a=action_mix(s['ref']['z'][:,:4])[:,2:].double()+delta
    pi=f.prior[2:4].double()
    return (F.logsigmoid(a)-pi.log())@w[2:].relu()+(F.logsigmoid(-a)-torch.log1p(-pi))@(-w[2:]).relu()


def fit_action(p,s,param,mode,y,g):
    m=p.net['detail'];shift,h,att=response(m,s,address(s,param,mode))
    z,delta=deployment(p,s,shift);y=y[:,2:4].double()
    rank,pairs=cross_rank(z,y,g,torch.zeros_like(y))
    loss=F.binary_cross_entropy_with_logits(z,y)+PLAN['pair']*rank
    if mode!='no_anchor':
        stat=response(m,s,address(s,param,mode,True))[0]
        z0=deployment(p,s,stat)[0];w,ok=balanced_weights(y,torch.ones_like(y))
        loss=loss+PLAN['static']*average((w*F.binary_cross_entropy_with_logits(z0,y,reduction='none')).sum(0),ok)
    return loss,h.detach(),delta.detach(),pairs


def fit_reason(p,s,param,mode,y,g,h,delta):
    target=y[:,13:].double();new,_=allocate(s,param,h,mode)
    z=new+extra_message(p,s,delta)
    if mode=='within':rank,pairs=within_rank(z,target)
    else:rank,pairs=cross_rank(z,target,g,y[:,2:4][:,OWNER])
    return F.binary_cross_entropy_with_logits(z,target)+PLAN['pair']*rank,pairs

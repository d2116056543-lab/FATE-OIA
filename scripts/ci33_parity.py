"""One-image conditional pair reads and an explicit second-order action potential."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from ci29_parent import check
import ci33_witness as old
import ci33_increment as diag
from ci33_spatial import grid,geometry

ARMS=('original','sham','joint','guard_sham','guard')
PLAN=dict(old.PLAN,primary='joint',protected='guard',pair_budget=48,dim=64,coupling_cap=2.5,
          pair_init=910229,pair_loss=.15,placebo='calibration-only bounded temperature',
          wrong='reversed rows on right; middle row half-shift; same anchor coordinates',
          min_action=.7568,min_tp=10,min_control_tp=5,min_visual_tp=5,min_unique=.30,
          min_reason=.505,min_reason_tp=-1,min_phi=-.0005,min_rare=-.0015)
MODES=('zero','no_visual','no_condition','static','no_share','no_exception','no_interaction')


def match(raw,geo,wrong):
    x=grid(raw.flatten(1,2).transpose(1,2)).permute(0,2,3,1)
    left=x[:,:,:40];right=x[:,:,40:].flip(2)
    if wrong:
        # A pure vertical reflection leaves the middle row unpaired on a 45x80 grid.
        # Break all 1,800 correspondences while preserving the two half-image multisets.
        r=right.flip(1);right=torch.cat((r[:,:22],r[:,22:23].roll(20,2),r[:,23:]),1)
    g=grid(geo.T).permute(1,2,0);pos=(g[:,:40]+g[:,40:].flip(1))*.5
    return ((left+right)*.5).flatten(1,2),((left-right)*.5).flatten(1,2),pos.flatten(0,1)


class Pair(nn.Module):
    def __init__(self):
        super().__init__();d=PLAN['dim']
        def proj(width,size=d):return nn.Linear(width,size,bias=False)
        self.common=proj(1152,3*d);self.contrast=proj(1152,2*d)
        self.position=proj(6);self.magnitude=proj(d)
        self.anchor=nn.Parameter(torch.randn(2,d))
        self.qs=nn.Sequential(proj(384),nn.GELU(),proj(d))
        self.qe=nn.Sequential(proj(512),nn.GELU(),proj(d))
        self.s=proj(d+384);self.e=proj(2*d+128);self.modulate=proj(128)
        self.j=proj(2*d+256);self.out=nn.Parameter(torch.randn(3,d)*.02)

    def project(self,even,odd,pos):
        ks,vs,ke=self.common(even).chunk(3,-1);m,ve=self.contrast(odd).chunk(2,-1)
        pos=self.position(pos)
        return (diag.norm(ks+pos),diag.norm(vs),diag.norm(ke+self.magnitude(m.abs())+pos),
                ve*torch.rsqrt(ve.square().mean(-1,keepdim=True)+1.e-5))

    def read(self,keys,c,mode='live'):
        ks,vs,ke,ve=keys;c=c.detach()
        if mode=='no_condition':c=torch.zeros_like(c)
        common=.5*(c[:,2]+c[:,3]);diff=c[:,2]-c[:,3];front=c[:,:2].flatten(1)
        u=torch.cat((common,front),1);v=torch.cat((common,diff.abs(),front),1)
        if mode=='static':u=torch.zeros_like(u);v=torch.zeros_like(v)
        qs=diag.norm(self.anchor[0]+self.qs(u));qe=diag.norm(self.anchor[1]+self.qe(v))
        hs,ats=old.read(qs[:,None],ks,vs,48);he,ate=old.read(qe[:,None],ke,ve,48)
        hs,he=hs[:,0],he[:,0]
        if mode=='no_visual':hs,he=hs*0.,he*0.
        s=F.gelu(diag.norm(self.s(torch.cat((hs,common,front),1))))
        e=self.e(torch.cat((he,diff,he*self.modulate(common).tanh()),1)).tanh()
        j=F.gelu(diag.norm(self.j(torch.cat((hs,he.abs(),common,diff.abs()),1))))
        u=(torch.stack((s,e,j),1)*self.out).sum(2)
        value=torch.cat((u[:,:2],PLAN['coupling_cap']*u[:,2:].tanh()),1)
        return value,torch.cat((ats,ate),1)


def build(ref):
    geometry(ref['field'].geo)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(PLAN['pair_init'])
        unit=Pair().to(ref['detail'].aq.device)
    nets=nn.ModuleDict({k:copy.deepcopy(ref) for k in ARMS})
    for k in ARMS[1:]:nets[k]['pair']=copy.deepcopy(unit)
    return nets


def inject(mod,h,base,terms,mode='live'):
    st=h['field'].states;l,r=st[:,2],st[:,3]
    basis=torch.stack((l+r,l-r,2*l*r-l-r))
    if mode=='zero':terms=torch.zeros_like(terms)
    if mode in ('no_share','no_exception','no_interaction'):
        i=('no_share','no_exception','no_interaction').index(mode)
        terms=terms*(torch.arange(3,device=terms.device)!=i)[None]
    energy=base['energy']+terms@basis
    return dict(energy=energy,z=torch.cat((mod.addon.marginal(energy,st),base['z'][:,4:]),1))


def aux_loss(t,y):
    l,r=y[:,2],y[:,3];same=(l==r);one=~same
    def balance(x,target,mask):
        bce=F.binary_cross_entropy_with_logits(x,target.float(),reduction='none')
        groups=torch.stack((mask&target.bool(),mask&~target.bool())).float();n=groups.sum(1)
        return ((groups@bce)/n.clamp_min(1.)).sum()/(n>0).float().sum().clamp_min(1.)
    js=balance(2.*t[:,2],same,torch.ones_like(same));ss=balance(t[:,0],l,same)
    es=(F.binary_cross_entropy_with_logits(t[:,1],l,reduction='none')*one).sum()/one.sum().clamp_min(1)
    return js+ss+es


def diagnostics(h,keys,terms,att,c,extra,local,both,base):
    unit=h['pair'];params=list(unit.parameters());origin=list(h['field'].parameters())+list(h['detail'].parameters())
    def grads(loss,pars):return torch.autograd.grad(loss,pars,allow_unused=True,retain_graph=True)
    check(all(x is None or not x.any() for x in grads(terms.sum()+extra,origin)),'Pair auxiliary escaped')
    check(all(x is None or not x.any() for x in grads(local['z'][:,4:].sum(),params)),'Changed raw predicates')
    norm=[float(x.norm()) for x in grads(local['z'][:,:4].sum()+extra,params)]
    check(all(0<x<math.inf for x in norm) and (att.gt(0).sum(2)==48).all(),'Inactive component or read count')
    with torch.no_grad():
        swapped,_=unit.read((*keys[:3],-keys[3]),c[:,[0,1,3,2]])
        err=float((swapped-terms*terms.new_tensor([1,-1,1])).abs().max())
        difference=(local['energy']-base['energy']).view(-1,4,4)
        j=(difference[:,3]+difference[:,0]-difference[:,1]-difference[:,2])-2.*terms[:,2:3]
        check(err<3.e-6 and j.abs().max()<8.e-6,'Parity or interaction identity')
        u,v=local['z'].chunk(2);f=h['field']
        ref=old.decoder.signed_readout(u.cpu().numpy(),v.cpu().numpy(),(f.signs*F.softplus(f.factor)).cpu().numpy(),f.prior.cpu().numpy())
        diff=float(abs(both[:len(u)].cpu().numpy()-ref).max());check(diff<1.e-5,'Message drift')
    return dict(max_error=diff,blocked=True,minimum_grad=min(norm),swap=err,interaction=float(j.abs().max()),
                avg_abs=terms.detach().abs().mean(0).tolist())


def backward(p,h,raw,y,g,k,probe):
    if k=='original':
        v,r,a=old.objective(p,h,raw,y,g,'paired',True,probe);v.backward();return v.detach(),r,a
    guard=k.startswith('guard');f=h['field'];unit=h['pair']
    if guard:
        # The original head follows its own exact trajectory, not the gradient of the modified output.
        ref,_,_=old.objective(p,h,raw,y,g,'paired',True,False);ref.backward()
    with torch.set_grad_enabled(not guard):
        field,base,aux,_,_=old.predict(p.mod,h,raw,'paired')
    keys=unit.project(*match(raw,f.geo,k.endswith('sham')))
    t,att=unit.read(keys,aux['c']);extra=aux_loss(t,y)
    local=inject(p.mod,h,base,t);both=diag.dual.joint(h,local['z'],None)
    z=torch.cat((old.action_mix(local['z'][:,:4]),both[:,4:]),1)
    loss,counts=diag.local_loss(p.mod,h,field,y,g,(local,aux,z,both))
    total=diag.dual.task(p.mod,field,y,f.prior)+loss+PLAN['pair_loss']*extra
    result=diagnostics(h,keys,t,att,aux['c'],extra,local,both,base) if probe else {}
    if guard:total.backward(inputs=list(unit.parameters()))
    else:total.backward()
    return total.detach(),result,counts.detach()

"""Online, fit-only PCA and Newton residual probes for spatial composition."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch


PARENT = '4b49591e53bc7013830e273217ebc5fe8f175bee4bae1f195f36a6aaa82bcbfa'
CHECKPOINT = '89daeb820e76f5e4f9139507257819aabc804583861e15447186146fc9e3543e'
ARMS = ('add', 'intra', 'equal', 'equal_perm', 'cross', 'cross_perm')
VIEWS = ('backbone', 'task')
RIDGE = (.1, 1., 10., 100.)
DESIGN = dict(views=list(VIEWS), widths=[1152,48], rank=8, zones=[3,4], arms=list(ARMS),
              dims=[96,528,528,528,624,624], ridge=list(RIDGE), fold='source % 5 == 0',
              offset='dense action logits; one quadratic logistic step, fixed intercept and slope',
              paired='linear part unchanged even for permuted products', seed=282113, fit_passes=2,
              diagnostic='calibration only: signed support, natural-bit order joint probabilities, flipped logits')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def module(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def zones(x):
    require(x.ndim==3 and x.shape[1]==144,'Invalid cell layout')
    return x.reshape(len(x),3,3,4,4,-1).mean((2,4)).reshape(len(x),12,-1)


class Moments:
    def __init__(self,dim,device):
        self.count=0
        self.gram=torch.zeros(dim,dim,device=device,dtype=torch.float64)
        self.total=self.gram[0].clone()

    def add(self,x):
        u=x.flatten(0,1).double()
        self.gram.addmm_(u.T,u)
        self.total+=u.sum(0)
        self.count+=len(u)

    def solve(self):
        mean=self.total/self.count
        cov=self.gram/self.count-mean[:,None]*mean[None,:]
        sd=cov.diag().clamp_min(1.e-12).sqrt()
        corr=cov/sd[:,None]/sd[None,:]
        ev,vec=torch.linalg.eigh((.5*(corr+corr.T)).cpu())
        require(ev[-8]>1.e-8 and torch.isfinite(ev).all(),'Degenerate PCA')
        basis=(vec[:,-8:]/ev[-8:].sqrt()).to(sd.device)/sd[:,None]
        err=(basis.T@cov@basis-torch.eye(8,device=sd.device)).abs().max().item()
        require(err<1.e-6,'PCA verification failed')
        return (mean,basis),dict(n=self.count,explained=(ev[-8:].sum()/ev.sum()).item(),error=err)


def address_tables(device):
    a,b=torch.triu_indices(8,8,device=device)
    i,j=torch.triu_indices(12,12,offset=1,device=device)
    keep=((j-i)!=1)&((j-i)!=11)
    require(len(i)==66 and int(keep.sum())==54 and
            (torch.bincount(torch.cat((i[keep],j[keep])),minlength=12)==9).all(),'Unbalanced pairs')
    return a,b,i,j,i[keep],j[keep]


def design(x,basis,table,perm):
    mean,proj=basis
    u=((x.double()-mean)@proj).clamp(-6.,6.)
    v=u.gather(1,perm[:,:,None].expand_as(u))
    a,b,i,j,r,s=table
    first=u.flatten(1)
    def extend(q):
        return torch.cat((first,q.flatten(1)),1)
    return (first,extend(u[:,:,a]*u[:,:,b]),extend(u[:,r]*u[:,s]),extend(v[:,r]*v[:,s]),
            extend(u[:,i]*u[:,j]),extend(v[:,i]*v[:,j]))


class Normal:
    """Keep only aggregate curvature and gradient for train and inner validation."""
    def __init__(self,dim,device):
        self.xx=torch.zeros(2,4,dim,dim,dtype=torch.float64,device=device)
        self.xy=torch.zeros(2,dim,4,dtype=torch.float64,device=device)

    def add(self,x,w,resid):
        # The two masks are disjoint. No calibration rows enter either matrix.
        both=(w[:,:,:,None]*x[None,:,None,:]).transpose(1,2)
        self.xx+=both.transpose(2,3)@x
        self.xy+=x.T@resid

    @staticmethod
    def solve(xx,xy,ratio):
        m=xx.clone()
        diag=m.diagonal(dim1=1,dim2=2)
        diag.add_(ratio*diag.mean(1,keepdim=True).clamp_min(1.e-10))
        # Each ridge-regularized curvature matrix is positive definite.
        chol=torch.linalg.cholesky(.5*(m+m.transpose(1,2)))
        coef=torch.cholesky_solve(xy.T.contiguous().unsqueeze(-1),chol).squeeze(-1)
        err=((m@coef.unsqueeze(-1)).squeeze(-1)-xy.T).abs().max()/xy.abs().max().clamp_min(1.e-9)
        require(err<1.e-7 and torch.isfinite(coef).all(),'Invalid normal equation')
        return coef,err.item()

    def finish(self):
        # Compare the same validation quadratic, excluding the ridge penalty.
        xx,xy=self.xx.cpu(),self.xy.cpu()
        losses=[]
        for r in RIDGE:
            beta,_=self.solve(xx[0],xy[0],r)
            val=(xx[1]@beta.unsqueeze(-1)).squeeze(-1)
            losses.append(((.5*val-xy[1].T)*beta).sum().item())
        choice=RIDGE[int(np.argmin(losses))]
        coef,err=self.solve(xx.sum(0),xy.sum(0),choice)
        return coef.T.to(self.xx.device),dict(ridge=choice,valid=losses,err=err,norm=coef.norm().item())


def masks(z,y,fold):
    p=z.double().sigmoid()
    gate=torch.stack((~fold,fold))[:,:,None]
    return gate*(p*(1.-p)),gate*(y.double()-p)


@torch.no_grad()
def run(root,paths):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,verify_space
    torch.set_num_threads(4)
    parent=Path('../ci28_bass01')
    b=module(paths.pop('bass'),'bass')
    m,e=[b.read(parent/k) for k in ('manifest.json','COMPLETE.json')]
    require(m['identity']==e['identity']==PARENT==object_sha256({k:v for k,v in m.items() if k!='identity'}) and
            m['script']==file_sha256(Path(b.__file__)) and e['steps']==1556 and not e['test'] and not m['test'] and
            file_sha256(parent/'last.pth')==e['checkpoint']==CHECKPOINT and
            m['modules']=={k:file_sha256(v) for k,v in paths.items()} and
            file_sha256(parent/'cal.npz')==e['files']['cal'],'Source mismatch')
    helper=module(paths.pop('scout'),'scout')
    paths.pop('full')
    st=module(paths.pop('saturation'),'stable')
    _,tm,_,_,parts,cfg,opt,ds,backbone,_,groups,fit,cal,_=helper.context(paths)
    d,ex,ref,_=parts
    require(len(fit)==11646 and len(cal)==1312 and not set(groups[fit])&set(groups[cal]),'Split mismatch')
    verify_space(root,opt)
    nets,_=b.build(d,ex,ref,st,b.read(Path('../ci28_exchange01/manifest.json')),'cuda')
    ck=load(parent/'last.pth')
    require(ck['identity']==PARENT and ck['step']==1556 and digest_state(ck['nets'])==e['weights'],'Weights')
    nets.load_state_dict(ck['nets']); nets.eval().requires_grad_(False)
    del ck
    rec=dict(script=file_sha256(Path(__file__)),source=tm['source'],scan=tm['scan'],parent=PARENT,
             weights=e['weights'],checkpoint=CHECKPOINT,backbone=tm['backbone'],split=tm['split'],
             design=DESIGN,fit=len(fit),cal=len(cal),batch=30,test=False,feature_cache=False)
    rec['identity']=object_sha256(rec)
    atomic(root/'manifest.json',rec)
    log(root,'init',identity=rec['identity'])
    loader=OrderedImages(ds,cfg,30,4,b.SEED)
    head=nets['dense']
    table=address_tables('cuda')
    moments={k:Moments(w,'cuda') for k,w in zip(VIEWS,DESIGN['widths'])}
    solvers={k+'_'+arm:Normal(w,'cuda') for k in VIEWS for arm,w in zip(ARMS,DESIGN['dims'])}
    bases,models,rows={},{},{}
    for phase,idx in [('pca',fit),('fit',fit),('cal',cal)]:
        names=[ds.samples[i].file_name for i in idx]
        pos=0
        for batch in loader.order(idx):
            n=check_batch_names([batch],names,pos)
            raw=backbone(batch['image'].cuda(non_blocking=True),ref)['reg12']
            features=dict(backbone=zones(raw.mean(2)),task=zones(head.a.features(raw,head.geo)))
            if phase=='pca':
                for key,u in features.items():
                    moments[key].add(u)
            else:
                x=nets['old']['field'](raw)
                gate,v=head(raw,x['z'],'dense')
                pred=head.predict(d,x,gate,v,'dense')
                dense=pred['z']
                z=dense[:,:4].double()
                gen=torch.Generator(device='cuda').manual_seed(b.SEED+(100000 if phase=='cal' else 0)+pos)
                perm=torch.rand(n,12,device='cuda',generator=gen).argsort(1)
                if phase=='fit':
                    fold=torch.as_tensor(groups[idx[pos:pos+n]]%5==0,device='cuda')
                    w,r=masks(z,truth(batch)[:,:4].cuda(),fold)
                else:
                    field=nets['old']['field']
                    support=d.center(x['z'][:,4:],field.prior[4:].logit())@(
                        field.signs*torch.nn.functional.softplus(field.factor)).T
                    state_id=(field.states.long()*torch.tensor([1,2,4,8],device='cuda')).sum(1)
                    require(torch.equal(state_id.sort().values,torch.arange(16,device='cuda')),'Unexpected states')
                    joint=pred['energy'].double().softmax(1)[:,state_id.argsort()]
                    flipped=backbone(batch['image'].cuda(non_blocking=True).flip(-1),ref)['reg12']
                    xf=field(flipped)
                    gf,vf=head(flipped,xf['z'],'dense')
                    mirror=head.predict(d,xf,gf,vf,'dense')['z'][:,:4]
                    del flipped,xf,gf,vf
                    data=dict(y=truth(batch).bool(),global_z=x['z'],dense=dense,perm=perm.byte(),
                              support=support,joint=joint,mirror=mirror)
                for key,u in features.items():
                    for arm,f in zip(ARMS,design(u,bases[key],table,perm)):
                        name=key+'_'+arm
                        if phase=='fit':
                            solvers[name].add(f,w,r)
                        else:
                            data[name]=z+f@models[name]
                if phase=='cal':
                    for key,tensor in data.items():
                        rows.setdefault(key,[]).append(tensor.cpu().numpy())
            pos+=n
            if pos%900==0 or pos==len(idx):
                log(root,'eval',tag=phase,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del raw,features
        require(pos==len(idx),'Missing frames')
        log(root,'coverage',tag=phase,n=pos,order=object_sha256(list(idx)))
        if phase=='pca':
            for key,a in moments.items():
                bases[key],info=a.solve()
                log(root,'basis',tag=key,**info)
            del moments
        if phase=='fit':
            for key,a in solvers.items():
                models[key],info=a.finish()
                log(root,'solve',tag=key,valid_n=int((groups[fit]%5==0).sum()),**info)
            del solvers
    arr={k:np.concatenate(v) for k,v in rows.items()}
    arr.update(names=np.array(names),idx=np.array(cal),group=groups[cal])
    with np.load(parent/'cal.npz',allow_pickle=False) as old:
        require(all(np.array_equal(arr[k],old[k]) for k in ('names','idx','group','y','global_z','dense')),
                'Dense control mismatch')
    require(all(np.isfinite(v).all() for k,v in arr.items() if k!='names') and
            digest_state(nets.state_dict())==e['weights'] and digest_state(backbone.state_dict())==tm['backbone'],
            'Nonfinite output or weights changed')
    files=dict(cal=atomic_npz(root/'cal.npz',**arr))
    log(root,'paired',tag='cal',n=pos,exact=True)
    atomic(root/'COMPLETE.json',dict(identity=rec['identity'],files=files,n=pos,steps=0,exact=True,test=False,
                                    fit=len(fit),weights=e['weights'],backbone=tm['backbone']))
    log(root,'complete',n=pos,steps=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','addon','trunk','scout','saturation','full','bass'):
        parser.add_argument('--'+k,type=Path,required=True)
    args=vars(parser.parse_args())
    root=args.pop('root')
    root.mkdir(exist_ok=False)
    try:
        run(root,args)
    except Exception as exc:
        from fate_oia.engine.ci26_base import log
        log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
        raise

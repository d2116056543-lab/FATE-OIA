"""Matched native/downsampled local-RGB probes over the fixed ST-DDR open checkpoint."""
import argparse
import copy
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def module(src,name):
    spec=importlib.util.spec_from_file_location(name,src)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Frames(torch.utils.data.Dataset):
    def __init__(self,ds):
        self.ds=ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self,i):
        s=self.ds.samples[i]
        with Image.open(s.image_path) as im:
            im=im.convert('RGB')
            return dict(image=self.ds.transform(im),full=torch.from_numpy(np.array(im)),
                        file_name=s.file_name,action=torch.tensor(s.action),reason=torch.tensor(s.reason))


def spatial(views,device):
    rect=views.boxes(device)
    rect=rect/rect.new_tensor([640,360,640,360])
    coords=(views.grid(torch.arange(12,device=device),23,40).flatten(1,2)+1.)*.5
    x,y=coords.unbind(-1)
    geom=torch.stack((x,y,x*y,x*x,y*y,(x-.5).abs()),-1)
    cell=torch.arange(144,device=device)
    c=torch.stack(((cell%16+.5)/16,(cell//16+.5)/9),1)
    delta=rect.new_tensor([.5/16,.5/9])
    area=(torch.minimum(c+delta,rect[:,None,2:])-torch.maximum(c-delta,rect[:,None,:2])).clamp_min(0).prod(-1)
    support=area*144
    require(torch.allclose(support.sum(1),area.new_full((12,),23.04),rtol=1.e-5),'View geometry')
    return geom,support


class Glimpse(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.query=nn.Parameter(torch.randn(n,48))
        self.mod=nn.Linear(1152,48,bias=False)
        self.key=nn.Linear(1152,48,bias=False)
        self.value=nn.Linear(1152,64,bias=False)
        self.geom=nn.Linear(6,48,bias=False)
        self.empty=nn.Parameter(torch.full((n,),math.log(120.)))
        self.weight=nn.Parameter(torch.randn(n,64)*.025)

    def forward(self,v,anchor,geom,valid):
        # An additive constant key would cancel in a spatial softmax. Modulate each query instead.
        q=self.query[None]*(1.+.75*self.mod(anchor).tanh()[:,None])
        k=self.key(v)+self.geom(geom)
        att=q@k.transpose(1,2)/math.sqrt(48.)
        prob=torch.cat((att,self.empty[None,:,None].expand(len(v),-1,-1)),2).softmax(2)
        t=self.value(v)
        t=t-t[:,:1]
        e=prob[:,:,:-1]@(t-t.mean(1,keepdim=True))
        return (e.tanh()*self.weight).sum(-1)*valid[:,None]


class Twin(nn.Module):
    def __init__(self,signs,prior):
        super().__init__()
        self.register_buffer('signs',signs)
        self.register_buffer('bias',prior[4:].logit())
        self.act=Glimpse(8)
        self.exp=Glimpse(21)
        self.open=nn.Parameter(torch.eye(4)*.25)
        self.factor=nn.Parameter(torch.full((4,21),-1.5))
        self.left=nn.Linear(29,8,bias=False)
        self.right=nn.Linear(29,8,bias=False)
        self.out=nn.Linear(8,4,bias=False)
        nn.init.zeros_(self.out.weight)

    def features(self,v,anchor,geom,valid):
        v=F.layer_norm(v,(1152,))
        anchor=F.layer_norm(anchor,(1152,))
        return torch.cat((self.act(v,anchor,geom,valid),self.exp(v,anchor,geom,valid)),1)

    def forward(self,z,feat,linear=False):
        a,dr=feat[...,:8],feat[...,8:]
        r=z[...,4:]
        phi0=(.5*(r-self.bias)).tanh()
        phi=(.5*(r+dr.detach()-self.bias)).tanh()
        direct=a[...,:4]+a[...,4:]@self.open.T
        first=(phi-phi0)@(self.signs*F.softplus(self.factor)).T
        def mix(vals):
            return self.out(self.left(vals)*self.right(vals))
        # Remove the global-only term so that a blank observation cannot change the prediction.
        x=torch.cat((a.tanh(),phi),-1)
        x0=torch.cat((a*0.,phi0.expand_as(phi)),-1)
        high=0. if linear else mix(x)-mix(x0)
        return z+torch.cat((direct+first+high,dr),-1)


@torch.no_grad()
def encode(dino,views,images,ids):
    b,n=ids.shape
    crop=views.crop(images,ids).flatten(0,1)
    spread=crop.flatten(2).amax(2)-crop.flatten(2).amin(2)
    valid=(spread.amax(1)>1.e-5).float()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=dino.backbone.prepare_tokens(crop)
        out=[]
        for i,block in enumerate(dino.backbone.blocks,1):
            h=block(h)
            if i in (3,7,11):
                out.append(dino.backbone.norm(h)[:,1:])
            if i==11:
                break
    return torch.cat(out,2).float(),valid


def read(model,tokens,valid,context,geom,ids):
    b,n=ids.shape
    idx=torch.arange(b,device=ids.device)[:,None]
    anchor=context[idx,ids].reshape(b*n,-1)
    return model.features(tokens,anchor,geom[ids.flatten()],valid).reshape(b,n,-1)


@torch.no_grad()
def global_state(ref,ex,net,dino,batch,support):
    raw=ref.encode(dino,batch).float()
    means=raw.mean(2)
    g,_,_,_,_,_,_,_,_,_,base=ex.demand.plan(ex,net,raw,means,0.,0.)
    context=(support/support.sum(1,keepdim=True))@means
    masses=g['att'][:,:25]@support.T
    return base['z'],context,masses


def inputs(batch):
    from fate_oia.transforms import IMAGENET_MEAN,IMAGENET_STD
    full=batch['full'].cuda(non_blocking=True).permute(0,3,1,2).float()/255.
    return [(full-IMAGENET_MEAN.cuda())/IMAGENET_STD.cuda(),batch['image'].cuda(non_blocking=True)]


def risk(z,y):
    loss=F.binary_cross_entropy_with_logits(z,y,reduction='none')
    return .5*(loss[...,:4].mean(-1)+loss[...,4:].mean(-1))


def routing(masses,z,first=None):
    need=4*z.sigmoid()*(-z).sigmoid()
    demand=torch.cat((F.normalize(need[:,:4],p=1),F.normalize(need[:,4:],p=1)),1)
    if first is not None:
        used=masses.gather(2,first[:,None,None].expand(-1,25,1))
        masses=masses*(1.-used.clamp(0.,1.))
    scores=(demand[:,:,None]*masses).sum(1)
    if first is not None:
        scores=scores.scatter(1,first[:,None],-torch.inf)
    return scores.argmax(1)


def shortlist(head,z,mass,v):
    b=torch.arange(len(z),device=z.device)
    first=routing(mass,z)
    z1=head(z,v[b,first])
    pre=routing(mass,z,first)
    second=routing(mass,z1,first)
    def pair(other):
        return .5*(v[b,first]+v[b,other])
    return dict(first=first,pre=pre,second=second,open=head(z,pair(pre)),live=head(z,pair(second)),
                linear=head(z,pair(second),linear=True),initial=z1)


def setup(src,exchange,driver,views,trace):
    from fate_oia.engine.ci26_base import digest_state,file_sha256,load,make_base,object_sha256,seed_all
    from fate_oia.engine.ci27_data import data,load_plan,split_indices
    from fate_oia.engine.train_ci26 import source_id,shuffled
    parent=Path('../ci28_demand02')
    m=json.loads((parent/'manifest.json').read_bytes())
    end=json.loads((parent/'COMPLETE.json').read_bytes())
    tm=json.loads((trace/'manifest.json').read_bytes())
    td=json.loads((trace/'COMPLETE.json').read_bytes())
    scan=Path('../ci27_scan01/data.json')
    require(m['source']==tm['source']==source_id() and tm['identity']==td['identity'] and td['pixel']['eligible'] and
            tm['views']==file_sha256(views) and m['identity']==end['identity'] and not end['test'] and not td['test'] and
            m['addon']==file_sha256(driver) and tm['parent']==m['identity'] and
            m['exchange']==file_sha256(exchange) and m['ref']==file_sha256(src) and
            file_sha256(scan)==tm['scan']==m['scan'] and end['checkpoint']==file_sha256(parent/'last.pth'),'Parent')
    ex=module(exchange,'exchange')
    ref=ex.load_source(src)
    stage=module(driver,'demand')
    ex.demand=stage
    grids=module(views,'views')
    cfg,opt,ds,_=data()
    g,split=load_plan(scan,ds)
    group=np.unique(g,return_inverse=True)[1].reshape(-1)
    fit,cal,outer=split_indices(g,split,4)
    fit=sorted(set(fit)-set(cal))
    outer=shuffled(outer,23275)
    require([object_sha256(v) for v in (fit,cal,outer)]==m['split'],'Rows')
    seed=283009
    # Sample entire source groups. No calibration or outside source enters fitting.
    keys=shuffled(sorted(set(g[i] for i in fit)),seed)
    train_keys=set(keys[:len(keys)//3])
    train=[i for i in fit if g[i] in train_keys]
    seed_all(seed)
    dino=make_base(cfg,opt).foundation.dino.eval().requires_grad_(False)
    ck=load(parent/'last.pth')
    model=stage.build(ex,exchange,torch.full((25,),.5),torch.ones(16)/16,ref.polarities()).cuda().eval().requires_grad_(False)
    model.load_state_dict(ck['model'])
    require(ck['step']==1556 and ck['identity']==m['identity'] and digest_state(model.state_dict())==end['weights'] and
            digest_state(dino.state_dict())==end['backbone'],'Frozen state')
    net=model['open']
    seed_all(seed)
    head=Twin(ref.polarities(),net['field'].prior.cpu())
    arms=nn.ModuleList([head,copy.deepcopy(head)]).cuda()
    info=dict(script=file_sha256(Path(__file__)),source=m['source'],scan=m['scan'],test=False,feature_cache=False,
        parent=m['identity'],checkpoint=end['checkpoint'],views=tm['views'],trace=td['identity'],base='open',
        original_files=end['files'],split=m['split'],seed=seed,fit=len(train),sample=object_sha256(train),
        cal=len(cal),held=len(outer),batch=30,epochs=2,lr=.00075,wd=.03,train_crops=2,views_total=12,
        primary='Native - DownUp at the same preselected fields; open frozen; paired controls',
        policy='Fixed final step. Calibration-only fixed pair minimizes average risk of the twins. No test.')
    return cfg,opt,ds,group,train,cal,outer,info,dino,net,arms,ref,ex,grids


def fit_heads(root,batches,train,m,dino,net,arms,ref,ex,grids,geo,support):
    from fate_oia.engine.ci26_base import truth,log,object_sha256,atomic,digest_state
    from fate_oia.engine.train_ci26 import shuffled,check_batch_names
    optimizer=torch.optim.AdamW(arms.parameters(),lr=m['lr'],weight_decay=m['wd'])
    steps=math.ceil(len(train)/m['batch'])*m['epochs']
    t=0
    for epoch in range(1,m['epochs']+1):
        order=shuffled(train,m['seed']+epoch)
        names=[batches.dataset.ds.samples[i].file_name for i in order]
        batches.sampler[:]=order
        pos=0
        for batch in batches:
            t+=1
            n=check_batch_names([batch],names,pos)
            y=truth(batch).cuda()
            z,context,_=global_state(ref,ex,net,dino,batch,support)
            images=inputs(batch)
            gen=torch.Generator(device='cuda').manual_seed(m['seed']+1000+t)
            ids=torch.rand(n,12,generator=gen,device='cuda').topk(2,1).indices
            optimizer.param_groups[0]['lr']=m['lr']*min(1.,t/20.)*(.55+.45*math.cos(math.pi*t/steps))
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            norms=[]
            for head,image in zip(arms,images):
                tokens,valid=encode(dino,grids,image,ids)
                fv=read(head,tokens,valid,context,geo,ids)
                pred=head(z,fv.mean(1))
                singles=head(z[:,None],fv)
                loss=risk(pred,y).mean()+.5*risk(singles,y[:,None].expand_as(singles)).mean()+.01*(pred-z).square().mean()
                if t==1:
                    empty=head(z,fv[:,0]*0.)
                    require(torch.equal(empty,z),'Zero observation shortcut')
                    ra=torch.autograd.grad(pred[:,:4].sum(),head.exp.weight,retain_graph=True,allow_unused=True)[0]
                    require(ra is None or not ra.count_nonzero(),'Action to reason gradient')
                    with torch.no_grad():
                        u,flag=encode(dino,grids,image[:2].mean((2,3),keepdim=True).expand_as(image[:2]),ids[:2])
                        blank=read(head,u,flag,context[:2],geo,ids[:2]).mean(1)
                        require(torch.equal(head(z[:2],blank),z[:2]),'Flat RGB changed logits')
                loss.backward()
                norms.append([float(torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True))
                              for part in [head.act,head.exp]])
                torch.nn.utils.clip_grad_norm_([p for k,p in head.named_parameters() if not k.startswith(('act.','exp.'))],1.,error_if_nonfinite=True)
                losses.append(float(loss.detach()))
            require(min(min(v) for v in norms)>0,'Disconnected twin')
            optimizer.step()
            pos+=n
            if t==1 or t%60==0 or pos==len(train):
                log(root,'update',n=pos,epoch=epoch,step=t,loss=losses,norms=norms,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        require(pos==len(train),'Coverage')
        weights=[digest_state(a.state_dict()) for a in arms]
        require(weights[0]!=weights[1],'Twins not different')
        log(root,'coverage',n=pos,epoch=epoch,step=t,order=object_sha256(order),weights=weights)
        atomic(root/'last.pth',dict(identity=m['identity'],model=arms.state_dict(),step=t))
    require(t==steps,'Step count')
    return t


@torch.no_grad()
def scan_twins(root,tag,batches,indices,group,m,dino,net,arms,ref,ex,grids,geo,support,fixed):
    from fate_oia.engine.ci26_base import file_sha256,truth,log
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names
    old_file=Path('../ci28_demand02')/(tag+'.npz')
    require(file_sha256(old_file)==m['original_files'][tag],'Original archive')
    with np.load(old_file,allow_pickle=False) as f:
        old={k:f[k] for k in ('idx','y','names','open','group')}
    require(old['idx'].tolist()==indices and np.array_equal(old['group'],group[indices]),'Archive grouping')
    pairs=torch.tensor(list(itertools.combinations(range(12),2)),device='cuda')
    batches.sampler[:]=indices
    rows,pos={},0
    for b in batches:
        n=check_batch_names([b],old['names'].tolist(),pos)
        ix=slice(pos,pos+n)
        z,ctx,mass=global_state(ref,ex,net,dino,b,support)
        y=truth(b).cuda()
        require(np.array_equal(z.cpu().numpy(),old['open'][ix]) and np.array_equal(y.cpu().numpy(),old['y'][ix]),'Reference drift')
        g=torch.as_tensor(group[indices[ix]],device='cuda')
        donor=ref.nearest(z.sigmoid(),g)
        idx=torch.arange(n,device='cuda')
        out={'base':z,'donor_group':g[donor]}
        for arm,(k,image) in enumerate(zip(('native','zoom'),inputs(b))):
            head=arms[arm]
            feats,other,foreign=[],[],[]
            for offset in range(0,12,3):
                ids=torch.arange(offset,offset+3,device='cuda')[None].expand(n,-1)
                tok,valid=encode(dino,grids,image,ids)
                feats.append(read(head,tok,valid,ctx,geo,ids))
                other.append(read(arms[1-arm],tok,valid,ctx,geo,ids))
                donor_idx=(donor[:,None]*3+torch.arange(3,device='cuda')).flatten()
                foreign.append(read(head,tok[donor_idx],valid[donor_idx],ctx,geo,ids))
            v,alt,fake=[torch.cat(a,1) for a in (feats,other,foreign)]
            plans=shortlist(head,z,mass,v)
            first=plans['first']
            second=plans['second']
            chosen=torch.stack((first,plans['pre']),1)
            # Freeze true global anchor and chosen addresses. Never use labels for these controls.
            def two(f,ids=chosen,h=head):
                return h(z,f[idx[:,None],ids].mean(1))
            wrong=routing(mass,head(z,fake[idx,first]),first)
            reversed_scores=mass.mean(1).scatter(1,chosen,torch.inf)
            outside=reversed_scores.topk(2,1,largest=False).indices
            for name,val in plans.items():
                out[k+'_'+name]=val
            out[k+'_donor']=two(fake)
            out[k+'_outside']=two(v,outside)
            out[k+'_other_head']=two(alt,h=arms[1-arm])
            out[k+'_wrong']=two(v,torch.stack((first,wrong),1))
            out[k+'_wrong_ids']=wrong
            out[k+'_outside_ids']=outside
            if fixed is not None:
                out[k+'_static']=two(v,pairs[fixed][None].expand(n,-1))
            # Exhaustive scoring is diagnostic, not a deployed two-crop inference pass.
            candidate=head(z[:,None],v[:,pairs].mean(2))
            label_risk=risk(candidate,y[:,None].expand_as(candidate))
            out[k+'_pair_loss']=label_risk
            out[k+'_oracle']=candidate[idx,label_risk.argmin(1)]
            for shift in (0,1,2):
                address=(torch.as_tensor(indices[ix],device='cuda')*37+17*shift)%66
                out[k+'_random'+str(shift)]=candidate[idx,address]
        require(torch.equal(out['native_pre'],out['zoom_pre']) and torch.equal(out['native_first'],out['zoom_first']),
                'Unmatched view selection')
        for key,val in out.items():
            arr=val.cpu().numpy()
            require(np.isfinite(arr).all(),'Nonfinite '+key)
            rows.setdefault(key,[]).append(arr)
        pos+=n
        if pos%450==0 or pos==len(indices):
            log(root,'eval',tag=tag,n=pos,exact=True,peak_mib=torch.cuda.max_memory_reserved()//2**20)
    require(pos==len(indices),'Short evaluation')
    vals={key:np.concatenate(lst) for key,lst in rows.items()}
    if fixed is None:
        require(tag=='cal','Cannot select on outer')
        fixed=int((vals['native_pair_loss'].astype(float)+vals['zoom_pair_loss'].astype(float)).mean(0).argmin())
    digest=atomic_npz(root/(tag+'.npz'),idx=np.array(indices),group=old['group'],y=old['y'],names=old['names'],**vals)
    return digest,fixed


def run(root,source,exchange,driver,views,trace,resume):
    from fate_oia.engine.ci26_base import digest_state,file_sha256,load,log,object_sha256,atomic
    from fate_oia.engine.train_ci26 import verify_space
    cfg,opt,ds,group,train,cal,outer,info,dino,net,arms,ref,ex,grids=setup(source,exchange,driver,views,trace)
    start=[digest_state(a.state_dict()) for a in arms]
    info.update(init=start,trunk=digest_state(dino.state_dict()),frozen=digest_state(net.state_dict()))
    require(start[0]==start[1],'Different initialization')
    m=dict(identity=object_sha256(info),**info)
    root.mkdir(exist_ok=resume)
    verify_space(root,opt)
    if not resume:
        atomic(root/'manifest.json',m)
        log(root,'init',identity=m['identity'],n=len(train),init=start,seed=m['seed'])
    else:
        require(json.loads((root/'manifest.json').read_bytes())==m and not (root/'COMPLETE.json').exists(),'Resume mismatch')
    geo,support=spatial(grids,'cuda')
    loader=torch.utils.data.DataLoader(Frames(ds),batch_size=m['batch'],sampler=[],num_workers=4,pin_memory=True,
        persistent_workers=True,prefetch_factor=2,generator=torch.Generator().manual_seed(m['seed']))
    if not resume:
        fit_heads(root,loader,train,m,dino,net,arms,ref,ex,grids,geo,support)
    ck=load(root/'last.pth')
    require(ck['identity']==m['identity'] and ck['step']==math.ceil(len(train)/m['batch'])*m['epochs'],'Incomplete fit')
    arms.load_state_dict(ck['model'])
    arms.eval()
    final=digest_state(arms.state_dict())
    files={}
    fixed=None
    for tag,ids in [('cal',cal),('outer',outer)]:
        files[tag],fixed=scan_twins(root,tag,loader,ids,group,m,dino,net,arms,ref,ex,grids,geo,support,fixed)
        log(root,'archive',tag=tag,fixed=fixed,sha=files[tag])
    require(digest_state(dino.state_dict())==m['trunk'] and digest_state(net.state_dict())==m['frozen'] and
            digest_state(arms.state_dict())==final,'Parameter drift')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],steps=ck['step'],files=files,test=False,
        checkpoint=file_sha256(root/'last.pth'),weights=final,fixed=fixed))
    log(root,'complete',n=len(outer),steps=ck['step'],weights=final)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('root','source','exchange','driver','views','trace'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    run(**vars(parser.parse_args()))

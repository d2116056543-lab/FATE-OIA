"""Layer-8 concentration: same-address, same-budget upper-block replay probes."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch


SEED = 282113
KEYS = ('lower', 'full', 'select', 'refocus', 'random', 'random_re', 'uniform', 'uniform_re')
DESIGN = dict(keys=list(KEYS), seed=SEED, cells=[45,80], anchors=[6,20], uniform=[18,40],
              selected=600, patch_budget=720, registers=4, cls=False, blocks=[9,10,11,12],
              regions=[2,2], feature_dim=1536, ridge=.1, scoring='mean of first four frozen action maps',
              scope='Training-only ridge sufficient statistics. No task or backbone update. No image feature files.')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def grid(rows, cols, device):
    i = ((2*torch.arange(rows,device=device)+1)*45)//(2*rows)
    j = ((2*torch.arange(cols,device=device)+1)*80)//(2*cols)
    return (80*i[:,None]+j).flatten()


def positions(score, seed):
    b = len(score)
    anchor = grid(6,20,score.device).expand(b,-1)
    g = torch.Generator(device=score.device).manual_seed(seed)
    noise = torch.rand(score.shape,device=score.device,generator=g)
    def fill(r):
        tail = r.scatter(1,anchor,-torch.inf).topk(600,1).indices
        return torch.cat((anchor,tail),1).sort(1).values
    return fill(score),fill(noise),grid(18,40,score.device).expand(b,-1)


def gather(x, indices):
    return x.gather(1,indices[:,:,None].expand(-1,-1,x.size(-1)))


def pooled(x, index):
    quadrant = ((index//80)>=22).long()*2 + ((index%80)>=40).long()
    mask = (quadrant[:,None,:]==torch.arange(4,device=x.device)[None,:,None]).float()
    counts = mask.sum(2,keepdim=True)
    return ((mask/counts.clamp_min(1))@x.float()).flatten(1)


@torch.no_grad()
def features(backbone, ref, helper, head, images, seed):
    require(not backbone.training and not head.training, 'Training mode in frozen probe')
    layers={}
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=images.is_cuda):
        x=backbone.prepare(images)
        for i,block in enumerate(backbone.blocks,1):
            x=block(x)
            if i==8:
                source=x
            if i in (3,7,8,12):
                layers[i]=backbone.norm(x)[:,5:]
    raw=ref.reducer(torch.stack([layers[i] for i in (3,7,12)],1)).float()
    base=head(raw)
    weights=(helper.logits(head.a,raw.flatten(1,2),head.geo)/2.5).transpose(1,2).softmax(-1)
    # Head token order is cell-major, while the backbone uses raster order.
    a=weights[:,:4].mean(1).reshape(-1,9,16,5,5).transpose(2,3).reshape(-1,3600)
    require(torch.equal(weights.reshape(len(images),8,144,25).sum(-1)[:,:4],base['att'][:,:4]),
            'Action map reconstruction mismatch')
    ids=positions(a,seed)
    full=torch.arange(3600,device=x.device).expand(len(x),-1)
    probes=[pooled(layers[k],full) for k in (8,12)]
    del raw,weights
    for j in ids:
        probes.append(pooled(gather(layers[12],j),j))
        # Reuse the actual residual stream, not the normalized probe features.
        y=torch.cat((source[:,1:5],gather(source[:,5:],j)),1)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=images.is_cuda):
            for block in backbone.blocks[8:]:
                y=block(y)
            upper=backbone.norm(y)[:,4:]
        probes.append(pooled(upper,j))
    aux=dict(base=base['z'],selected=ids[0].short(),matched_random=ids[1].short(),
             mass=torch.stack([a.gather(1,j).sum(1) for j in ids],1))
    return torch.stack(probes),aux


class Ridge:
    def __init__(self, arms, dim, device):
        self.n=0
        self.xx=torch.zeros(arms,dim,dim,device=device,dtype=torch.float64)
        self.sx=self.xx[:,:,0].clone()
        self.xy=self.xx[:,:,:4].clone()
        self.sy=torch.zeros(4,device=device,dtype=torch.float64)

    def observe(self,f,y):
        x=f.double()
        t=y[:,:4].to(device=x.device,dtype=x.dtype)
        self.n+=len(t)
        self.sx+=x.sum(1)
        self.sy+=t.sum(0)
        self.xx.baddbmm_(x.transpose(1,2),x)
        self.xy+=x.transpose(1,2)@t

    def solve(self):
        xm,ym=self.sx/self.n,self.sy/self.n
        gram=self.xx-self.sx.unsqueeze(2)*xm.unsqueeze(1)
        ridge=DESIGN['ridge']*gram.diagonal(dim1=1,dim2=2).mean(1)
        require((ridge>0).all().item(),'Zero covariance')
        gram.diagonal(dim1=1,dim2=2).add_(ridge[:,None])
        target=self.xy-self.sx[:,:,None]*ym
        w=torch.linalg.solve(gram,target)
        err=(gram@w-target).abs().amax()/target.abs().amax().clamp_min(1.e-10)
        require(err.item()<1.e-7 and torch.isfinite(w).all().item(),'Ridge solve failed')
        return xm,ym,w,ridge,err


@torch.no_grad()
def run(root,paths,scout):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,load,log,object_sha256,truth
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.train_ci26 import check_batch_names,shuffled,verify_space
    spec=importlib.util.spec_from_file_location('scout',scout)
    helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    parent,tm,te,deps,mods,cfg,opt,ds,backbone,nets,groups,fit,cal,outer=helper.context(paths)
    deps.update(scout=file_sha256(scout))
    verify_space(root,opt)
    require(deps['scout']==helper.read(Path('../ci28_scout01/manifest.json'))['script'] and
            file_sha256(parent/'last.pth')==helper.CHECKPOINT,'Frozen sources have changed')
    ck=load(parent/'last.pth')
    require(ck['identity']==helper.PILOT and ck['step']==1556 and digest_state(ck['nets'])==te['weights'],'Head changed')
    nets.load_state_dict(ck['nets'])
    nets.eval().requires_grad_(False)
    del ck
    m=dict(script=file_sha256(Path(__file__)),parent=tm['identity'],checkpoint=helper.CHECKPOINT,modules=deps,
           scan=tm['scan'],source=tm['source'],split=tm['split'],backbone=tm['backbone'],feature_cache=False,
           weight_sha=tm['weight_sha'],batch=30,fit=11646,cal=1312,outer=3124,design=DESIGN,test=False)
    m['identity']=object_sha256(m)
    atomic(root/'manifest.json',m)
    log(root,'init',identity=m['identity'])
    loader=OrderedImages(ds,cfg,30,4,SEED)
    ridge=Ridge(len(KEYS),1536,'cuda')
    seen=shuffled(fit,SEED+101)[:len(cal)]
    files={}
    for phase,(tag,idx) in enumerate((('fit',fit),('cal',cal),('seen',seen),('outer',outer))):
        names=[ds.samples[j].file_name for j in idx]
        pos,rows=0,{}
        for batch in loader.order(idx):
            n=check_batch_names([batch],names,pos)
            f,aux=features(backbone,mods[2],helper,nets['reg12'],batch['image'].cuda(non_blocking=True),
                           SEED+phase*20000+pos)
            y=truth(batch).bool()
            if tag=='fit':
                ridge.observe(f,y)
            else:
                pred=(f.double()-xm[:,None])@w+ym
                aux.update(dict(zip(KEYS,pred.unbind())))
                aux['y']=y
                for k,v in aux.items():
                    rows.setdefault(k,[]).append(v.cpu().numpy())
            pos+=n
            if pos%900==0 or pos==len(idx):
                log(root,'eval' if phase else 'fit',tag=tag,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
            del f,aux
        require(pos==len(idx),'Coverage incomplete')
        if tag=='fit':
            require(ridge.n==11646,'Wrong training size')
            xm,ym,w,reg,err=ridge.solve()
            log(root,'solve',n=pos,ridge=reg.tolist(),error=err.item(),order=object_sha256(idx),prevalence=ym.tolist())
            del ridge
            continue
        arr={k:np.concatenate(v) for k,v in rows.items()}
        arr.update(idx=np.array(idx),group=groups[idx],names=np.array(names))
        with np.load(parent/(tag+'.npz'),allow_pickle=False) as prev:
            require(all(np.array_equal(arr[k],prev[k]) for k in ('names','idx','group','y')) and
                    np.array_equal(arr['base'],prev['reg12']),'Paired prediction mismatch: '+tag)
        require(all(np.isfinite(v).all() for k,v in arr.items() if k!='names'),'Invalid probe result')
        files[tag]=atomic_npz(root/(tag+'.npz'),**arr)
        log(root,'paired',tag=tag,n=pos,exact=True)
    require(digest_state(nets.state_dict())==te['weights'] and digest_state(backbone.state_dict())==tm['backbone'],
            'Frozen weights changed')
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],files=files,n=len(outer),steps=0,fit=len(fit),exact=True,
                                     test=False,backbone=tm['backbone'],weights=te['weights']))
    log(root,'complete',n=len(outer),steps=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('root','scout','source','exchange','addon','trunk'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=vars(parser.parse_args())
    root,scout=args.pop('root'),args.pop('scout')
    root.mkdir(exist_ok=False)
    try:
        run(root,args,scout)
    except Exception as exc:
        from fate_oia.engine.ci26_base import log
        log(root,'failed',error=type(exc).__name__,message=str(exc)[:550])
        raise

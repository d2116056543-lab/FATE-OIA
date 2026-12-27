"""Image-only layer-7 readout. No strong task checkpoint and no development split."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ci28_trunk as trunk
from ci33_local_rgb import dataset
from ci33_tail_trial import batches
from ci33_full_verify import audit, check, read, dec
from fate_oia.engine.ci26_base import atomic, object_sha256, log, digest_state
from fate_oia.engine.ci27_data import load_plan, split_indices
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import shuffled


ARMS=('top','conditional_sham','permuted','global','contrast')
HALF_MODES=('top','global','contrast')
PLAN=dict(layer=7,topk=48,hidden=384,seed=330721,lr=.003,wd=.01,epochs=1,batch=30,
          mirror=.25,arms=list(ARMS),primary='top',secondary='contrast',test_used=False,
          backbone_cache=False,fit_n=11646,cal_n=1312,outer_n=3124,task_checkpoint=False,
          half_modes=list(HALF_MODES),half_seed=90617,activation_stats='calibration set only')


def prepare(data):
    ref=read(data/'ci33_local_rgb.json'); scan=data/'ci27_scan01/data.json'
    check(ref['matched']==20654 and ref['scan']==audit.sha(scan),'Original RGB archive')
    ds=dataset(ref['images'],'train'); groups,folds=load_plan(scan,ds)
    fit,cal,outer=split_indices(groups,folds,4); fit=sorted(set(fit)-set(cal));outer=shuffled(outer,23275)
    check([object_sha256(a) for a in (fit,cal,outer)]==ref['split'],'Wrong split')
    check([len(a) for a in (fit,cal,outer)]==[11646,1312,3124],'Membership')
    y=np.array([s.action+s.reason for s in ds.samples],dtype=np.int64)
    return ds,fit,cal,outer,y,np.asarray(groups)


def donors(y,groups,ids,same_action):
    # Preserve entire reason vectors. Rotate inside action strata, never draw from held-out data.
    dest=np.array(ids); result=np.arange(len(y)); codes=y[:,:4]@(1<<np.arange(4))
    strata=codes[dest] if same_action else np.zeros(len(dest),int)
    rng=np.random.RandomState(325132); left=[]
    for code in np.unique(strata):
        ix=dest[strata==code]; keys=groups[ix]; bound=np.unique(keys,return_counts=True)[1].max()
        if bound*2>len(ix):left.extend(ix.tolist());continue
        unique,idx=np.unique(keys,return_inverse=True)
        ix=ix[np.argsort(rng.permutation(len(unique))[idx.reshape(-1)],kind='stable')]
        result[ix]=np.roll(ix,rng.randint(bound,len(ix)-bound+1))
        check(not np.any(groups[ix]==groups[result[ix]]),'Within-source donor')
    check(sorted(result[dest])==sorted(ids),'Missing or repeated donors')
    if same_action:np.testing.assert_array_equal(y[dest,:4],y[result[dest],:4])
    np.testing.assert_array_equal(y[dest,4:].sum(0),y[result[dest],4:].sum(0))
    return result,dict(unchanged=len(left),assignment=object_sha256(result[dest].tolist()),
                       rows_different=int(np.any(y[dest,4:]!=y[result[dest],4:],axis=1).sum()))


@torch.no_grad()
def features(b,im):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=im.is_cuda):
        h=b.prepare(im)
        for block in b.blocks[:7]:h=block(h)
        return b.norm(h)[:,5:].float()


def pool(maps,bias):
    # All heads are independent; none of these scores are ensembled.
    avg=maps.mean(-1); peak=maps.topk(48,dim=-1,sorted=False).values.mean(-1)
    return torch.stack((peak[0],peak[1],peak[2],avg[3],peak[4]-avg[4]+bias[-21:]))


class Probe(nn.Module):
    def __init__(self,prior):
        super().__init__(); self.linear=nn.Linear(384,len(ARMS)*21)
        with torch.no_grad():
            init=torch.randn(21,384)*.002
            self.linear.weight.copy_(init.repeat(len(ARMS),1))
            self.linear.bias.copy_(prior.logit().repeat(len(ARMS)))

    def forward(self,x):
        return self.linear(x).unflatten(-1,(len(ARMS),21)).permute(2,0,3,1).contiguous()


def half_membership(groups,fit):
    keys,index=np.unique(groups[fit],return_inverse=True);part=np.full(len(groups),-1,np.int64)
    part[fit]=np.random.RandomState(PLAN['half_seed']).permutation(len(keys))[index.reshape(-1)]%2
    check(not set(groups[part==0])&set(groups[part==1]),'Overlapping half groups')
    return part


class HalfProbe(nn.Module):
    def __init__(self,y,part):
        super().__init__();self.linear=nn.Linear(384,6*21)
        rate=np.stack([(y[part==i,4:].sum(0)+1)/((part==i).sum()+2) for i in (0,1)])
        prior=torch.tensor((rate+rate[:,dec.SIDE])*.5,dtype=torch.float32)
        self.register_buffer('balance',((1-prior)/prior).sqrt().clamp(1.,8.))
        with torch.no_grad():
            w=self.linear.weight.view(2,3,21,384);w.copy_((torch.randn(2,1,21,384)*.002).expand_as(w))
            self.linear.bias.view(2,3,21).copy_(prior.logit()[:,None,:])

    def forward(self,x):
        m=self.linear(x).unflatten(-1,(2,3,21)).permute(2,3,0,4,1).contiguous()
        avg=m.mean(-1);peak=m.topk(48,-1,sorted=False).values.mean(-1)
        bias=self.linear.bias.reshape(2,3,21)[:,2,None,:]
        return torch.stack((peak[:,0],avg[:,1],peak[:,2]-avg[:,2]+bias),1)


def target(y,ids,cross,perm,device):
    a=np.asarray(ids);v=y[np.stack((a,cross[a],perm[a],a,a)),4:]
    return torch.as_tensor(np.concatenate((v,v[:,:,dec.SIDE]),1),dtype=torch.float32,device=device)


def update(head,b,opt,im,y,balance,micro,half,part):
    opt.zero_grad(set_to_none=True);total=im.new_zeros(len(ARMS));n=len(im)
    belong=torch.stack([part==i for i in (0,1)]).float()
    denom=belong.sum(1).clamp_min(1.)*2
    for start in range(0,n,micro):
        part=im[start:start+micro];j=len(part);x=features(b,torch.cat((part,part.flip(-1))))
        z=pool(head(x),head.linear.bias);t=torch.cat((y[:,start:start+j],y[:,n+start:n+start+j]),1)
        loss=F.binary_cross_entropy_with_logits(z,t,reduction='none',pos_weight=balance).mean((1,2))*(j/n)
        loss.sum().backward(); total+=loss.detach();del z,loss
        hp=half(x);valid=belong[:,start:start+j].repeat(1,2)/denom[:,None]
        bins=F.binary_cross_entropy_with_logits(hp,t[0].expand_as(hp),reduction='none',pos_weight=half.balance[:,None,None,:])
        (bins.mean(-1)*valid[:,None,:]).sum().backward();del hp,bins,x
    for net,size in [(head,len(ARMS)),(half,6)]:
        for v in net.parameters():
            grad=v.grad.reshape(size,-1);length=grad.norm(dim=1,keepdim=True)
            check(torch.isfinite(length).all() and (net is half or (length>0).all()),'Missing head gradient')
            grad.div_(length.clamp_min(1.))
    opt.step();return total


@torch.no_grad()
def evaluate(head,half,b,ds,ids,device,micro,root,tag,ident):
    rows=[];overlap=[];halves=[];ran=0;moments=torch.zeros(2,5,21,dtype=torch.float64,device=device)
    for batch,ix in batches(ds,ids,micro,0):
        im=batch['image'].to(device);x=features(b,torch.cat((im,im.flip(-1))))
        maps=head(x);out,mirror=pool(maps,head.linear.bias).chunk(2,dim=1)
        rows.append(torch.stack((out,mirror),2).permute(1,0,2,3).cpu().numpy())
        if tag=='cal':
            ho,hf=half(x).chunk(2,dim=2)
            halves.append(torch.stack((ho,hf),3).permute(2,0,1,3,4).cpu().numpy())
            moments[0]+=maps.sum((1,3)).double();moments[1]+=maps.square().sum((1,3)).double()
        loc=maps.topk(48,-1,sorted=False).indices
        mask=torch.zeros_like(maps,dtype=torch.bool).scatter_(-1,loc,True)
        a,r=mask.chunk(2,dim=1);r=r[:,:,dec.SIDE].unflatten(-1,(45,80)).flip(-1).flatten(-2)
        overlap.append((a&r).sum(-1).transpose(0,1).cpu().numpy().astype('uint8'))
        ran+=len(ix);del x,maps,mask,a,r
        if ran==len(ids) or ran%(60*micro)==0:log(root,tag,n=ran)
    check(ran==len(ids),'Partial probe')
    extra={}
    if tag=='cal':
        mean,second=moments.cpu().numpy()/(2*ran*3600)
        extra=dict(halves=np.concatenate(halves),mean=mean,std=np.sqrt(np.maximum(0,second-mean**2)))
    return atomic_npz(root/(tag+'.npz'),identity=np.asarray(ident),names=np.array([ds.samples[i].file_name for i in ids]),
                      logits=np.concatenate(rows),overlap=np.concatenate(overlap),**extra)


def run(data,root,device,micro,resume,smoke):
    torch.manual_seed(PLAN['seed']);torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    ds,fit,cal,outer,y,groups=prepare(data);order=shuffled(fit,PLAN['seed'])
    cross,ci=donors(y,groups,fit,True);perm,pi=donors(y,groups,fit,False)
    p=(y[fit,4:].sum(0)+1)/(len(fit)+2);prior=torch.tensor((p+p[dec.SIDE])*.5,dtype=torch.float32)
    balance=((1-prior)/prior).sqrt().clamp(1.,8.).to(device)
    head=Probe(prior).to(device);part=half_membership(groups,fit);half=HalfProbe(y,part).to(device)
    b=trunk.RegSmall(data/'dinov2_vits14_reg4_pretrain.pth').to(device)
    opt=torch.optim.AdamW([*head.parameters(),*half.parameters()],lr=PLAN['lr'],weight_decay=PLAN['wd'])
    meta=dict(plan=PLAN,code=audit.sha(Path(__file__)),archive=audit.sha(data/'ci33_local_rgb.json'),
              public=trunk.SHA,init=digest_state(head.state_dict()),fit_order=object_sha256(order),
              permuted=pi,conditional_sham=ci,prior=prior.tolist(),positive_weight=balance.tolist(),micro=micro,
              halves=[object_sha256(np.flatnonzero(part==i).tolist()) for i in (0,1)],half_init=digest_state(half.state_dict()),
              half_sizes=[int((part==i).sum()) for i in (0,1)],
              torch=str(torch.__version__),device=torch.cuda.get_device_name() if device=='cuda' else 'cpu')
    ident=meta['identity']=object_sha256(meta);path=root/'fit.pth';start=0
    if not smoke:
        if resume:
            check(read(root/'manifest.json')==meta,'Resume mismatch')
            if path.exists():
                old=torch.load(path,weights_only=True,map_location='cpu');start=old['n']
                check(old['identity']==ident and 0<start<=len(order),'Wrong journal')
                head.load_state_dict(old['head']);half.load_state_dict(old['half']);opt.load_state_dict(old['opt'])
        else:atomic(root/'manifest.json',meta)
        log(root,'init',identity=ident,resumed=start)
    for step,(batch,ix) in enumerate(batches(ds,order[start:],30,0),start//30+1):
        im=batch['image'].to(device);t=target(y,ix,cross,perm,device)
        opt.param_groups[0]['lr']=PLAN['lr']*min(1.,step/12)*(.55+.45*math.cos(math.pi*max(0,step-12)/377))
        losses=update(head,b,opt,im,t,balance,micro,half,torch.as_tensor(part[ix],device=device));start+=len(ix)
        if smoke:
            print('MID_SMOKE',losses.tolist(),ci,pi,torch.cuda.max_memory_reserved()//2**20,flush=True);return
        if step==1 or step%20==0 or start==len(order):
            log(root,'fit',step=step,n=start,loss=losses.tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
            atomic(path,dict(identity=ident,n=start,head=head.state_dict(),half=half.state_dict(),opt=opt.state_dict()))
    check(start==11646 and not any(v.grad is not None for v in b.parameters()),'Coverage or backbone update')
    head.eval();half.eval();h=digest_state(head.state_dict());files={'fit.pth':audit.sha(path)}
    for name,ids in [('cal',cal),('outer',outer)]:
        files[name+'.npz']=evaluate(head,half,b,ds,ids,device,micro,root,name,ident)
    check(digest_state(head.state_dict())==h,'State changed on inference')
    atomic(root/'COMPLETE.json',dict(identity=ident,n=start,files=files,trained=h));log(root,'complete',identity=ident)


if __name__=='__main__':
    import msvcrt
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--device',default='cuda');ap.add_argument('--micro',type=int,default=10)
    ap.add_argument('--resume',action='store_true');ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    if a.smoke:run(**vars(a));raise SystemExit
    a.root.mkdir(exist_ok=a.resume);check(not (a.root/'COMPLETE.json').exists(),'Already completed')
    with (a.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(a))
        except Exception as exc:log(a.root,'failed',message=str(exc)[:420]);raise
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

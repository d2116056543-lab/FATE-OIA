"""One-shot fit-only update of the last FFN on the existing CI33 model. Not fresh training."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
from ci33_local_rgb import dataset
from ci33_image import load_model
from ci33_full_verify import RUN, ID, count, axis, dec
from ci29_parent import check, read, sha
import ci33_tail as model
import ci33_tail_axes as axes
from fate_oia.engine.ci26_base import atomic, log, digest_state, object_sha256, truth
from fate_oia.engine.ci27_data import load_plan, split_indices
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import shuffled, check_batch_names
from fate_oia.engine.train_aie_oia import collate


def setup(data, device):
    report=read(data/'ci33_local_rgb.json');scan=data/'ci27_scan01/data.json'
    parent=data/RUN;m=read(parent/'manifest.json');e=read(parent/'COMPLETE.json')
    check(report['scan']==sha(scan)==m['scan'] and report['matched']==20654 and report['labels'],'Wrong dataset')
    check(m['identity']==ID==e['identity']==object_sha256({k:v for k,v in m.items() if k!='identity'}),'Wrong parent')
    for k,v in m['scripts'].items():check(sha(Path(__file__).parent/k)==v,'Parent source '+k)
    ck=parent/'epoch_12.pth';check(sha(ck)==e['best']['checkpoint'] and e['best']['epoch']==12,'Wrong head')
    p=load_model(ck,data/'dinov2_vits14_reg4_pretrain.pth',device)
    check(p.digest==e['best']['weights'] and p.spec['tau']==m['tau'] and p.spec['mirror']==.25,'Deployment mismatch')
    check(digest_state(p.backbone.state_dict())==m['public'] and not p.net.training,'Trunk mismatch')
    p.ds=dataset(report['images'],'train');p.groups,folds=load_plan(scan,p.ds)
    fit,p.cal,outer=split_indices(p.groups,folds,4);fit=sorted(set(fit)-set(p.cal))
    check([object_sha256(v) for v in (fit,p.cal,shuffled(outer,23275))]==report['split'],'Split')
    p.fit=shuffled(fit,901842)[:1920];p.gid=np.unique(p.groups,return_inverse=True)[1].reshape(-1)
    check(not set(p.gid[p.fit])&set(p.gid[p.cal]),'Subset overlap')
    p.weight=p.backbone.blocks[-1].mlp.fc2.weight;p.device=device
    return p


def batches(ds,ids,bs,workers):
    ld=torch.utils.data.DataLoader(ds,batch_size=bs,sampler=ids,num_workers=workers,collate_fn=collate,
        pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(6911))
    names=[ds.samples[i].file_name for i in ids];pos=0
    for b in ld:
        n=check_batch_names([b],names,pos);yield b,ids[pos:pos+n];pos+=n
    check(pos==len(ids),'Partial RGB pass')


def contexts(p,b,micro,verify=False):
    rows=[];outputs=[]
    for img in b['image'].split(micro):
        img=img.to(p.device,non_blocking=True);xx=torch.cat((img,img.flip(-1)))
        ctx=model.prefix(p,xx);rows.append(ctx)
        with torch.no_grad():
            raw=model.tail(p,ctx)
            if verify:
                direct=p.mod.driver.encode(p.backbone,xx,p.mod.source)
                check(torch.equal(raw,direct),'Last FFN replay differs from original')
            outputs.append(model.compact(p,raw))
    return rows,outputs


def gradients(p,b,ids,micro,verify):
    rows,outputs=contexts(p,b,micro,verify);y=truth(b).to(p.device)
    y=torch.cat((y,y[:,model.psf.dual.FLIP]));g=torch.as_tensor(p.gid[ids],device=p.device).repeat(2)
    return model.backward(p,rows,outputs,y,g,axes.objective,verify)


def sketch(p,root,ident,micro,workers):
    path=root/'sketch.pth';a=torch.zeros(2,8,*p.weight.shape,device=p.device);start=0
    if path.exists():
        ck=torch.load(path,weights_only=True,map_location='cpu');start=ck['step']
        check(ck['identity']==ident and 0<start<=64 and start%8==0,'Wrong gradient journal')
        a.copy_(ck['sum']);del ck
    for i,(b,ids) in enumerate(batches(p.ds,p.fit[30*start:],30,workers),start+1):
        g,t=gradients(p,b,ids,micro,i==start+1);a[(i-1)%2].add_(g);del g
        if i%8==0 or i==start+1:
            log(root,'sketch',batch=i,n=i*30,loss=t.tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
        if i%8==0:atomic(path,dict(identity=ident,step=i,sum=a.cpu()))
    edits,info=axes.build(a.sum(0)/64)
    halves=[axes.build(part/32)[0] for part in a]
    info.update(half_cosine={k:float(torch.nn.functional.cosine_similarity(halves[0][k].flatten(),halves[1][k].flatten(),dim=0)) for k in edits},
                fit_n=len(p.fit),fit_order=object_sha256(p.fit),sketch=sha(path))
    atomic(root/'directions.json',info);log(root,'directions',cosine=info['half_cosine'],lateral_cosine=info['role_cosine'])
    return edits


@torch.no_grad()
def infer(p,im,deltas,verify=False):
    xx=torch.cat((im,im.flip(-1)));ctx=model.prefix(p,xx);out={}
    if verify:check(torch.equal(model.tail(p,ctx),p.mod.driver.encode(p.backbone,xx,p.mod.source)),'Original mismatch')
    for k,d in deltas.items():
        raw=model.tail(p,ctx,d);z=model.compact(p,raw)[2];out[k]=torch.stack(z.chunk(2),1).cpu().numpy()
        del raw,z
    return out


def collect(p,ds,ids,micro,workers,deltas,root,tag,ident):
    path=root/(tag+'_partial.npz');parts={k:[] for k in deltas};start=0
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            check(str(f['identity'])==ident and set(f.files)==set(parts)|{'identity','names'},'Stale partial')
            start=len(f['names']);np.testing.assert_array_equal(f['names'],[ds.samples[i].file_name for i in ids[:start]])
            for k in parts:
                data=f[k];check(data.shape==(start,2,25) and np.isfinite(data).all(),'Partial shape');parts[k].append(data)
    pos=start
    for i,(b,index) in enumerate(batches(ds,ids[start:],micro,workers),1):
        out=infer(p,b['image'].to(p.device,non_blocking=True),deltas,i==1)
        for k,x in out.items():parts[k].append(x)
        pos+=len(index)
        if i==1 or i%60==0 or pos==len(ids):
            log(root,tag,n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        if i%60==0 or pos==len(ids):
            atomic_npz(path,identity=np.asarray(ident),names=np.asarray([ds.samples[j].file_name for j in ids[:pos]]),
                       **{k:np.concatenate(v) for k,v in parts.items()})
    check(pos==len(ids),'Incomplete collection')
    return {k:np.concatenate(v) for k,v in parts.items()}


def decode(p,view):
    check(np.isfinite(view).all(),'Nonfinite predictions')
    return axis.read(view[:,0],view[:,1],p.spec)


def choose(p,edits,root,micro,workers,ident):
    # Size is selected only on training prefixes not used to estimate the update.
    # The original CI33 weights did see these images: this is not independent validation.
    scales=[float(p.weight.norm())*r for r in axes.GRID]
    cand={'original':None,**{'level%d'%i:edits['role']*a for i,a in enumerate(scales)}}
    views=collect(p,p.ds,p.cal,micro,workers,cand,root,'select',ident)
    y=np.array([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.cal])
    def risk(z):
        bce=np.logaddexp(0.,(1.-2.*y)*z);return [float(bce[:,:4].mean()),float(bce[:,4:].mean())]
    table={k:risk(decode(p,v)) for k,v in views.items()}
    base=np.asarray(table['original']);values=[float(np.mean(np.asarray(table['level%d'%j])/base)) for j in range(len(scales))]
    j=int(np.argmin(values));s=scales[j]
    note=dict(absolute=s,relative=axes.GRID[j],risk=table,relative_to_base=values,n=len(y),cal=object_sha256(p.cal),
              nonzero_probe_only=bool(min(values)>=1.),selection='minimum mean normalized training-side BCE among three nonzero norms')
    atomic(root/'train_choice.json',note);log(root,'locked',**note)
    return {k:v*s for k,v in edits.items()}


def execute(data,root,device,micro,workers,smoke,resume):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    check(micro>0 and 30%micro==0,'Microbatch must divide 30')
    if device=='cuda':check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 not available')
    print('LOADING',device,torch.__version__,flush=True);p=setup(data,device)
    source=Path(__file__).parent
    meta=dict(parent=ID,weights=p.digest,update='last FFN rank 6; 2 shared + 4 lateral',primary='role',
        controls=['sham','generic','random','shared'],init='trained CI33 epoch 12',fresh=False,
        device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',torch=str(torch.__version__),
        feature_cache=False,models=1,independent_test=False,base_train=16082,gradient_rows=len(p.fit),
        gradient_order=object_sha256(p.fit),size_order=object_sha256(p.cal),grid=list(axes.GRID),
        calibration_rows=len(p.cal),development=4572,tau=p.spec['tau'],mirror=p.spec['mirror'],batch=30,micro=micro,
        code={fn:sha(source/fn) for fn in ['ci33_tail.py','ci33_tail_axes.py','ci33_tail_trial.py','ci33_psf.py',
             'ci33_image.py','ci33_local_rgb.py','ci33_query_probe.py']})
    ident=meta['identity']=object_sha256(meta)
    if smoke:
        ids=p.fit[:30];b=collate([p.ds[i] for i in ids]);g,t=gradients(p,b,ids,micro,True)
        check(g.shape==(8,384,1536) and torch.isfinite(t).all(),'GPU VJP smoke')
        print('TAIL_SMOKE_OK',ident,g.flatten(1).norm(dim=1).tolist(),torch.cuda.max_memory_reserved()//2**20,flush=True)
        return
    if resume:
        check(read(root/'manifest.json')==meta,'Configuration mismatch')
    else:atomic(root/'manifest.json',meta)
    log(root,'init',identity=ident,device=meta['device'],micro=micro)
    edits=sketch(p,root,ident,micro,workers);deltas=choose(p,edits,root,micro,workers,ident)
    lock=object_sha256([ident,digest_state(deltas),sha(root/'train_choice.json')])
    # Place only the primary update into the deployable head file. Never combine predictions.
    artifact=root/'role.pth';atomic(artifact,dict(identity=ident,lock=lock,parent=ID,weights=p.digest,
        model=p.net.state_dict(),spec=p.spec,delta=deltas['role'].cpu(),layer='blocks.11.mlp.fc2.weight'))
    check(torch.equal(torch.load(artifact,weights_only=True,map_location='cpu')['delta'],deltas['role'].cpu()),'Export drift')
    ds=dataset(read(data/'ci33_local_rgb.json')['images'],'test');names=[s.file_name for s in ds.samples]
    check(len(ds)==4572 and object_sha256(names)==read(data/RUN/'manifest.json')['test_names'],'Test membership')
    views=collect(p,ds,list(range(len(ds))),micro,workers,{'original':None,**deltas},root,'eval',lock)
    y=np.array([s.action+s.reason for s in ds.samples],bool);tau=np.asarray(p.spec['tau']);cut=dec.logit(tau)
    results={k:count(y,decode(p,v)>=cut) for k,v in views.items()}
    check(digest_state(p.net.state_dict())==p.digest and digest_state(p.backbone.state_dict())==read(data/RUN/'manifest.json')['public'],'State drift')
    h=atomic_npz(root/'pred.npz',names=np.asarray(names),y=y,tau=tau,**views)
    files={fn:sha(root/fn) for fn in ('directions.json','sketch.pth','role.pth','train_choice.json','pred.npz','select_partial.npz','eval_partial.npz')}
    atomic(root/'COMPLETE.json',dict(identity=ident,lock=lock,scores=results,files=files,n=len(y),independent_test=False))
    log(root,'complete',scores=results,sha=h)


if __name__=='__main__':
    import msvcrt
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--device',choices=('cuda','cpu'),default='cuda');ap.add_argument('--micro',type=int,default=5)
    ap.add_argument('--workers',type=int,default=0);ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    if a.smoke:execute(**vars(a));sys.exit(0)
    a.root.mkdir(exist_ok=a.resume);check(not (a.root/'COMPLETE.json').exists(),'Experiment already finished')
    with (a.root/'lock').open('a+b') as fd:
        fd.seek(0);msvcrt.locking(fd.fileno(),msvcrt.LK_NBLCK,1)
        try:execute(**vars(a))
        except Exception as e:log(a.root,'failed',message=str(e)[:420]);raise
        finally:fd.seek(0);msvcrt.locking(fd.fileno(),msvcrt.LK_UNLCK,1)

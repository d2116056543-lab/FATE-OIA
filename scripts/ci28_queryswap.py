"""Frozen RGB deployment and matched reason-query exchange. No parameter or cutoff updates."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np


PARENT='84c45f801e8ccf22033fcafb62a9da52d16b3d08a9adfdfd2ec94c56a2b858d3'
CK='d4b146d47a90cc3c2931facacbda852e295bde06363dc83acf4bcda729ff52b6'
PRED='9ff02d30e83ef8b7bab62f73591879c419fe0e9a7e36a4fa9a34d1495749e0ca'
ARMS=('z','near','random','action_only')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def pairs(names,native,mirror,pos):
    g=np.array([Path(n).stem.split('_')[0] for n in names])
    n=len(g); require(n in (30,12),'Unexpected batch')
    scores=1./(1.+np.exp(-np.c_[native[:,:4],mirror].astype(float).clip(-80,80)))
    dist=((scores[:,None]-scores[None])**2).mean(2)
    i,j=np.triu_indices(n,1)
    def assign(cost):
        ids=np.full(n,-1)
        for e in np.argsort(cost[i,j],kind='stable'):
            a,b=i[e],j[e]
            if g[a]==g[b] or ids[a]!=-1 or ids[b]!=-1:
                continue
            left=np.where(ids==-1)[0]; left=left[(left!=a)&(left!=b)]
            if len(left) and np.unique(g[left],return_counts=True)[1].max()*2>len(left):
                continue
            ids[a],ids[b]=b,a
        require((ids>=0).all() and (ids[ids]==np.arange(n)).all() and (g[ids]!=g).all(),'Donor assignment')
        return ids
    return assign(dist),assign(np.random.default_rng(282113+pos).random((n,n)))


def load_module(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(paths,checkpoint,encoder,device):
    import torch
    require(hashlib.sha256(checkpoint.read_bytes()).hexdigest()==CK,'Not the selected task head')
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    require(ck['identity']==PARENT and ck['epoch']==12 and ck['predictions']==PRED,'Wrong epoch')
    mods={k:load_module(p) for k,p in paths.items()}
    state=ck['model']
    base=mods['exchange'].Field(state['field.prior'],torch.ones(16)/16.,state['field.signs'])
    field=mods['addon'].Field(base)
    model=mods['reader'].build(field,mods['bass'])
    model.load_state_dict(state,strict=True)
    backbone=mods['trunk'].RegSmall(encoder).to(device).eval().requires_grad_(False)
    return mods,model.to(device).eval().requires_grad_(False),backbone,ck


def view(mods,model,backbone,rgb,donors=None):
    import torch
    sr=mods['reader']; h=model['local']
    raw=mods['driver'].encode(backbone,rgb,mods['source'])
    x=model['field'](raw); z=x['z']
    gate,value=sr.propose(h,raw,z)
    def read(g):
        return sr.update(mods['addon'],h,x,g,value)['z']
    result={'z':read(gate),'global_z':z}
    if donors is None:
        return result
    near,random=[torch.as_tensor(q,device=z.device) for q in donors]
    for label,act,rea in [('near',z,z[near]),('random',z,z[random]),('action_only',z[near],z)]:
        alt=torch.cat((act[:,:4],rea[:,4:]),1)
        swapped,v=sr.propose(h,raw,alt)
        require(torch.equal(v,value) and ((swapped[:,4:]>0).sum(2)==16).all() and
                torch.allclose(swapped[:,:4].sum(2),gate[:,:4].sum(2),rtol=0.,atol=1.e-5),'Value or budget drift')
        result[label]=read(swapped)
    return result


def infer(mods,model,backbone,ck,rgb):
    """Input: as in train_aie_oia.make_dataset, normalized 360x640 RGB. No data-set context."""
    import torch
    with torch.no_grad():
        z=view(mods,model,backbone,rgb)['z'].cpu().numpy()
        f=view(mods,model,backbone,rgb.flip(-1))['z'][:,:4].cpu().numpy()
        p=mods['full'].probabilities(z,f)
        return p,p>=np.array(ck['tau'])


def run(root,paths):
    import torch
    from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,file_sha256,log,object_sha256
    from fate_oia.engine.ci27_replay import atomic_npz
    from fate_oia.engine.ci27_data import data
    from fate_oia.engine.train_ci26 import check_batch_names,source_id,verify_space
    folder=Path('../ci28_splitread01')
    m,e=[json.loads((folder/k).read_bytes()) for k in ('manifest.json','COMPLETE.json')]
    hashes={k:file_sha256(path) for k,path in paths.items()}
    require(m['identity']==e['identity']==PARENT==object_sha256({k:v for k,v in m.items() if k!='identity'}) and
            m['source']==source_id() and hashes==dict(m['modules'],reader=m['script']) and e['exact'] and
            e['status']['best']['epoch']==12 and e['files']['reg_12']==PRED==file_sha256(folder/'reg_12.npz') and
            e['checkpoints']['reg_12']==CK,'Unverified parent')
    cfg,opt,_,test=data(); verify_space(root,opt)
    mods,model,backbone,ck=build(paths,folder/'reg_12.pth',Path('../dinov2_vits14_reg4_pretrain.pth'),'cuda')
    require(ck['weights']==digest_state(model.state_dict()) and m['public']==digest_state(backbone.state_dict()),'Weights changed')
    names=[s.file_name for s in test.samples]
    require(len(set(names))==len(names)==4572,'Coverage')
    rec=dict(parent=PARENT,script=file_sha256(Path(__file__)),modules=hashes,checkpoint=CK,reference=PRED,
             arms=list(ARMS),test=True,independent_test=False,feature_cache=False,batch=30,seed=282113)
    rec['identity']=object_sha256(rec); atomic(root/'manifest.json',rec); log(root,'init',identity=rec['identity'])
    with np.load(folder/'reg_12.npz',allow_pickle=False) as f:
        ref={k:f[k] for k in ('names','z','flip_z','global_z','flip_global_z','p','tau')}
    require(names==ref['names'].tolist() and np.array_equal(ref['tau'],ck['tau']),'Changed images or cutoffs')
    loader=OrderedImages(test,cfg,30,3,282114)
    rows={}; pos=0
    with torch.no_grad():
        for batch in loader.order(list(range(4572))):
            n=check_batch_names([batch],names,pos); sl=slice(pos,pos+n)
            # Only the negative controls use the other images' predicted conditions.
            donor=pairs(names[sl],ref['global_z'][sl],ref['flip_global_z'][sl],pos)
            rgb=batch['image'].cuda(non_blocking=True)
            for key,images in [('',rgb),('flip_',rgb.flip(-1))]:
                out=view(mods,model,backbone,images,donor)
                for k,t in out.items():
                    value=(t[:,:4] if key else t).cpu().numpy()
                    if key+k in ref:
                        require(np.array_equal(value,ref[key+k][sl]),'Clean logit drift')
                    rows.setdefault(key+k,[]).append(value)
            rows.setdefault('donor',[]).append(np.stack(donor,1)+pos)
            pos+=n
            if pos%900==0 or pos==4572:
                log(root,'eval',n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
    x={k:np.concatenate(a) for k,a in rows.items()}
    require(pos==4572 and np.array_equal(mods['full'].probabilities(x['z'],x['flip_z']),ref['p']) and
            all(np.isfinite(t).all() for t in x.values()) and ck['weights']==digest_state(model.state_dict()) and
            m['public']==digest_state(backbone.state_dict()),'Final replay failed')
    files=dict(swap=atomic_npz(root/'swap.npz',names=np.array(names),**x))
    atomic(root/'COMPLETE.json',dict(identity=rec['identity'],test=True,independent_test=False,n=pos,steps=0,
                                    files=files,weights=ck['weights'],exact=True))
    log(root,'complete',n=pos,steps=0,exact=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('root','source','exchange','addon','trunk','saturation','full','driver','bass','reader'):
        ap.add_argument('--'+name,type=Path,required=True)
    args=vars(ap.parse_args()); root=args.pop('root'); root.mkdir(exist_ok=False)
    try:
        run(root,args)
    except Exception as exc:
        from fate_oia.engine.ci26_base import log
        log(root,'failed',error=type(exc).__name__,message=str(exc)[:550]); raise

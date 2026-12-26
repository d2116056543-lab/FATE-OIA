"""Replay the exact frozen parent from RGB, without loading cached features."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

SEED = 282113
TASK = '84c45f801e8ccf22033fcafb62a9da52d16b3d08a9adfdfd2ec94c56a2b858d3'
PILOT = '4b49591e53bc7013830e273217ebc5fe8f175bee4bae1f195f36a6aaa82bcbfa'
HEAD = 'd4b146d47a90cc3c2931facacbda852e295bde06363dc83acf4bcda729ff52b6'
PILOT_HEAD = '89daeb820e76f5e4f9139507257819aabc804583861e15447186146fc9e3543e'
REF = '9ff02d30e83ef8b7bab62f73591879c419fe0e9a7e36a4fa9a34d1495749e0ca'
PILOT_REF = '639dbb2c7efa51a298d880c381f73433f8b3c590a16d83d1a31a60cbe9253160'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def modules(base, local=False):
    mods = {}
    mapping = dict(source='fcrd', exchange='exchange', addon='demand', reader='splitread',
                   trunk='trunk', driver='regfull', bass='bass', full='full')
    for key, name in mapping.items():
        h = base['script'] if key=='reader' else base['modules'][key]
        p = Path(__file__).parent/('ci28_'+name+'.py') if local else Path('..')/('ci28_'+name+'_'+h[:12]+'.py')
        check(sha(p)==h, 'Parent code changed: '+str(p))
        spec=importlib.util.spec_from_file_location('ci29_'+key,p)
        obj=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        mods[key]=obj
    return SimpleNamespace(**mods)


def head(mod, path, pilot):
    check(sha(path)==(PILOT_HEAD if pilot else HEAD), 'Incorrect parent weights')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    check(ck['identity']==(PILOT if pilot else TASK), 'Parent identity')
    if pilot:
        check(ck['step']==1556,'Pilot step')
        state={}
        for old,new in [('old.field.','field.'),('dense.a.','local.a.'),('fixed.r.','local.r.')]:
            state.update({new+k[len(old):]:v for k,v in ck['nets'].items() if k.startswith(old)})
        state.update({'local.'+k:ck['nets']['fixed.'+k] for k in ('prior','geo','states')})
    else:
        check(ck['epoch']==12 and ck['predictions']==REF, 'Wrong epoch')
        state=ck['model']
    base=mod.exchange.Field(state['field.prior'],torch.ones(16)/16.,state['field.signs'])
    net=mod.reader.build(mod.addon.Field(base),mod.bass)
    net.load_state_dict(state,strict=True)
    return net.requires_grad_(False).eval()


def prepare(mode):
    from fate_oia.engine.ci26_base import digest_state, object_sha256, seed_all
    from fate_oia.engine.ci27_data import data, load_plan, split_indices
    from fate_oia.engine.train_ci26 import source_id, shuffled
    pilot=mode=='pilot'
    check(mode in ('pilot','full'),'Unrecognized protocol')
    base=read(Path('../ci28_splitread01/manifest.json'))
    check(base['identity']==TASK==object_sha256({k:v for k,v in base.items() if k!='identity'})
          and source_id()==base['source'], 'Parent source identity')
    mod=modules(base)
    cfg,opt,ds,test=data()
    scan=Path('../ci27_scan01/data.json')
    check(sha(scan)==base['scan'], 'Split changed')
    groups,folds=load_plan(scan,ds)
    fit,cal,outer=split_indices(groups,folds,4)
    fit=sorted(set(fit)-set(cal)); outer=shuffled(outer,23275)
    pm=read(Path('../ci28_bass01/manifest.json'))
    check(pm['identity']==PILOT==object_sha256({k:v for k,v in pm.items() if k!='identity'}) and
          [len(x) for x in (fit,cal,outer)]==[11646,1312,3124] and
          [object_sha256(x) for x in (fit,cal,outer)]==pm['split'],'Split mismatch')
    if not pilot:
        fit=list(range(len(ds))); cal=[]; outer=list(range(len(test)))
    eval_ds=ds if pilot else test
    names=[eval_ds.samples[i].file_name for i in outer]
    check(not set(names).intersection(ds.samples[i].file_name for i in fit),'Fit overlap')
    ref=Path('../ci28_bass01/outer.npz' if pilot else '../ci28_splitread01/reg_12.npz')
    check(sha(ref)==(PILOT_REF if pilot else REF),'Reference archive changed')
    with np.load(ref,allow_pickle=False) as f:
        check(f['names'].tolist()==names, 'Reference membership')
        native=np.c_[f['dense'][:,:4],f['fixed'][:,4:]] if pilot else f['z']
        mirror=None if pilot else f['flip_z']
        y=f['y']
        if not pilot:
            check(np.array_equal(f['tau'],base['tau']) and
                  np.array_equal(f['p'],mod.full.probabilities(native,mirror)), 'Postprocessing drift')
    tau=np.asarray(base['tau'])
    check(np.array_equal(tau,mod.full.threshold(Path('../ci28_demand02/cal.npz'))),'Cutoffs changed')
    cfg['data']['prefetch_factor']=2
    backbone=mod.trunk.RegSmall(Path('../dinov2_vits14_reg4_pretrain.pth')).cuda().eval()
    check(digest_state(backbone.state_dict())==base['public'] and not any(p.requires_grad for p in backbone.parameters()),
          'Unexpected backbone')
    path=Path('../ci28_bass01/last.pth' if pilot else '../ci28_splitread01/reg_12.pth')
    net=head(mod,path,pilot).cuda()
    seed_all(SEED)
    return SimpleNamespace(mod=mod,net=net,backbone=backbone,cfg=cfg,opt=opt,ds=ds,eval_ds=eval_ds,
                           fit=fit,cal=cal,outer=outer,mode=mode,tau=tau,names=names,y=y,native=native,mirror=mirror,
                           ck=sha(path),ref=sha(ref),source=base['source'],public=base['public'],groups=groups)


@torch.no_grad()
def encode(p, rgb):
    raw=p.mod.driver.encode(p.backbone,rgb,p.mod.source)
    x=p.net['field'](raw)
    h=p.net['local']
    g,v=p.mod.reader.propose(h,raw,x['z'])
    z=p.mod.reader.update(p.mod.addon,h,x,g,v)['z']
    return raw,x,z


def preflight(root, mode):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,truth
    from fate_oia.engine.train_ci26 import check_batch_names,verify_space
    p=prepare(mode)
    log(root,'loaded',mode=mode,fit=len(p.fit),eval=len(p.outer),free_mib=verify_space(root,p.opt),parent=p.ck)
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1)
    n=0
    for batch in loader.order(p.outer):
        size=check_batch_names([batch],p.names,n)
        sl=slice(n,n+size)
        rgb=batch['image'].cuda(non_blocking=True)
        check(np.array_equal(truth(batch).numpy(),p.y[sl]), 'Label order')
        z=encode(p,rgb)[2].cpu().numpy()
        check(np.array_equal(z,p.native[sl]), 'RGB native mismatch')
        if p.mirror is not None:
            f=encode(p,rgb.flip(-1))[2][:,:4].cpu().numpy()
            check(np.array_equal(f,p.mirror[sl]), 'RGB mirror mismatch')
        n+=size
        if n%900==0 or n==len(p.outer):
            log(root,'verified',n=n,mirror=p.mirror is not None,peak_mib=torch.cuda.max_memory_reserved()//2**20)
    check(n==len(p.outer),'Coverage')
    atomic(root/'COMPLETE.json',dict(mode=mode,n=n,mirror=p.mirror is not None,exact=True,ck=p.ck,ref=p.ref,
                                    tau=p.tau.tolist(),script=sha(Path(__file__)),feature_cache=False))
    log(root,'complete',n=n,exact=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--mode',required=True,choices=('pilot','full'))
    a=parser.parse_args()
    a.root.mkdir(exist_ok=False)
    preflight(a.root,a.mode)

"""Single-image, two-checkpoint inference. No evaluation targets enter either network or decoder."""
import argparse
import importlib
from pathlib import Path
import sys
import types
from unittest.mock import patch

import numpy as np
import torch
import ci29_parent as parent
from ci29_parent import sha,check
from ci29_margin import combine


OLD=Path('F:/FATE_Drive_runs/vetra_replay_from_scratch_v2_full_20260819_retry1')
REPO=Path('E:/sbw/FATE_Drive/fate_oia_vetra_from_scratch_staged_v1_worktree')
WEIGHT='720cae7af5836921f16599be5d980cf5576772b29ad475b06373b11733122415'
DECODER='11bf799c83750612cea1b089b548371a5c5af673af474b8a73124e80dac9d821'


def verify_legacy(model, expected):
    from fate_oia.engine.ci26_base import digest_state
    from fate_oia.engine.train_aie_oia import canonical_model_state_dict
    # Legacy Attention.save_proj registers its own projection again on the first forward.
    state=model.state_dict()
    aliases={k for k in state if '.attn.vproj.' in k}
    required={f'foundation.dino.backbone.blocks.{j}.attn.vproj.{field}'
              for j in range(12) for field in ('weight','bias')}
    check(aliases==required,'Unexpected projection aliases')
    for k in aliases:
        source=state[k.replace('.attn.vproj.','.attn.proj.')]
        check(state[k].data_ptr()==source.data_ptr() and state[k].dtype==source.dtype,'Not a shared projection: '+k)
    clean=canonical_model_state_dict(state)
    check(digest_state(clean)==expected,'Legacy tensor changed')
    return dict(aliases=len(aliases),canonical=expected,raw=digest_state(state))


def restore(old,repo):
    from fate_oia.engine import train_aie_oia as build
    path=old/'checkpoint_stage_b_continued.pth'
    aux=old/'stage_c/deploy_final_train_only/vetra_from_scratch_deploy.pth'
    check(sha(path)==WEIGHT and sha(aux)==DECODER,'Unknown model or decoder')
    state=torch.load(path,map_location='cpu',weights_only=False)
    dep=torch.load(aux,map_location='cpu',weights_only=True)
    check(dep['source_checkpoint_sha256']==WEIGHT,'Wrong legacy calibration')
    cfg=build.load_config(old/'stage_b/config_resolved.yaml')
    cfg['backbone']['pretrained_weights']=str(repo/cfg['backbone']['pretrained_weights'])
    check(not cfg['experiment']['feature_cache_enabled'],'Legacy cache enabled')
    for name in ('scene_predicates','reason_grammar'):
        f=Path(cfg['primary'][name]);check(sha(f)==sha(repo/f),'Legacy config mismatch')
    pkg=types.ModuleType('ci29_legacy');pkg.__path__=[str(repo/'fate_oia/models')];sys.modules[pkg.__name__]=pkg
    cls=importlib.import_module('ci29_legacy.aie_oia_model').AIEOIAModel
    with patch.object(build,'AIEOIAModel',cls):
        net=build.build_model(cfg,torch.device('cuda')).eval()
    net.load_state_dict(build.canonical_model_state_dict(state['model']),strict=True)
    for block in net.foundation.dino.backbone.blocks:
        block.attn.save_attention_map=lambda z:None
    scales={k+'_scale':state['inference_scales'][k] for k in ['action','reason']}
    check(scales=={'action_scale':1.,'reason_scale':.6},'Scale mismatch')
    return net.requires_grad_(False),dep,scales


@torch.no_grad()
def predict(p,old,rgb):
    model,d,scale=old
    original=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        z=parent.encode(p,rgb)[2].cpu();f=parent.encode(p,rgb.flip(-1))[2][:,:4].cpu()
        torch.set_float32_matmul_precision('highest')
        def legacy(batch):
            out=model(batch,**scale)
            return torch.cat([out['action_logits_final'],out['reason_logits_final']],1).float().cpu()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=torch.cat([legacy(batch) for batch in rgb.split(6)])
            b=torch.cat([legacy(batch.flip(-1))[:,:4] for batch in rgb.split(6)])
    finally:
        torch.set_float32_matmul_precision(original)
    return combine(z,f,a,b,p.tau,d),z,f,a,b


def run(root,legacy,repo):
    from fate_oia.engine.ci26_base import atomic,digest_state,OrderedImages,truth,log
    from fate_oia.engine.ci26_deploy import metrics
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    p=parent.prepare('full');old=restore(legacy,repo)
    source=Path('../ci28_replay_predicate_paths01.npz'); archive=Path('../ci29_margin01/paired.npz')
    check(sha(source)=='0090e4a80aa7d571c4f6ee1b622679d77fc8e84cd2d8cd4be5bbd30c9172d027' and
          sha(archive)=='5e5d73c8073711eef5cd4358b61283d51c4be8f44801b591f2b75c61ae335382','Wrong independent replay')
    with np.load(source,allow_pickle=False) as h,np.load(archive,allow_pickle=False) as r:
        for a in (h,r):
            check(a['names'].tolist()==p.names and np.array_equal(a['y'],p.y),'Sample order')
        native=h['native'][:,0];mirror=h['flip'][:,0];ref=r['rerun'];base=r['base']
    old_sha=digest_state(old[0].state_dict());fresh_sha=digest_state(p.net.state_dict())
    manifest=dict(old=WEIGHT,decoder=DECODER,split=p.ck,split_state=fresh_sha,old_state=old_sha,
                  tau=p.tau.tolist(),public=p.public,mode='full',n=len(p.names),mirror=.25,old_weight=.25,
                  labels_in_predict=False,feature_cache=False,training=False,independent_test=False,
                  source={q.name:sha(q) for q in Path(__file__).parent.glob('ci29_*.py')})
    atomic(root/'manifest.json',manifest);log(root,'start',n=len(p.names))
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,parent.SEED+1);pos=0; diffs=np.zeros(4,dtype=np.int64); all_z=[]
    for batch in loader.order(p.outer):
        n=check_batch_names([batch],p.names,pos); s=slice(pos,pos+n)
        check(np.array_equal(truth(batch).numpy(),p.y[s]),'Wrong labels')
        out,z,f,a,b=predict(p,old,batch['image'].cuda(non_blocking=True))
        delta=np.array([(v.numpy()!=expected[s]).sum() for v,expected in
                        [(z,p.native),(f,p.mirror),(a,native),(b[:,[0,1,3,2]],mirror)]])
        diffs+=delta;pos+=n;all_z.append(out['logits'].numpy())
        if pos==30 or pos%600==0 or pos==len(p.names):
            log(root,'verification',n=pos,differences=diffs.tolist(),peak_mib=torch.cuda.max_memory_reserved()//2**20)
        if pos==30:
            check(not delta.any(),'First paired RGB batch failed replay: '+str(delta))
            initial=verify_legacy(old[0],old_sha)
            log(root,'legacy_state',n=pos,**initial)
    pred=np.concatenate(all_z);cut=np.log(p.tau/(1.-p.tau));bits=pred>=cut
    check(pos==4572 and np.isfinite(pred).all(),'Incomplete RGB')
    final=verify_legacy(old[0],old_sha)
    check(initial==final and digest_state(p.net.state_dict())==fresh_sha and
          digest_state(p.backbone.state_dict())==p.public,'Weights changed')
    log(root,'legacy_state',n=pos,**final)
    q=metrics(p.y,bits);scores=[q[k] for k in p.mod.full.METRICS]
    result=dict(n=pos,metrics=scores,changes=int((bits!=(ref>=cut)).sum()),max_error=float(np.abs(pred-ref).max()),
                differences=diffs.tolist(),base_changes=int((bits!=(base>=cut)).sum()))
    log(root,'comparison',**result)
    check(not diffs.any() and not result['changes'] and result['max_error']<1.e-10,'Unexpected replay change')
    h=atomic_npz(root/'pred.npz',names=np.asarray(p.names),y=p.y,tau=p.tau,logits=pred,bits=bits)
    atomic(root/'COMPLETE.json',dict(**result,exact_decisions=True,file=h,manifest=sha(root/'manifest.json'),
                                    legacy_state=final,split_state=fresh_sha,backbone=p.public))
    log(root,'complete',n=pos,scores=scores)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--mode',choices=['full'])
    ap.add_argument('--legacy',type=Path,default=OLD);ap.add_argument('--repo',type=Path,default=REPO)
    args=ap.parse_args();args.root.mkdir(exist_ok=False)
    run(args.root,args.legacy,args.repo)

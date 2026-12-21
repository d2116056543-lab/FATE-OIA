"""Read-only Stage C replay. No reader from a different checkpoint is attached."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from fate_oia.engine.ci26_base import (atomic, file_sha256, load, loader, object_sha256,
                                       remap_horizontal_flip_actions, replay, truth)
from fate_oia.engine.ci26_deploy import metrics, NAMES


WEIGHT = 'aa078f10157e445016397fab09718a3087e2193cdcd0d421c70c8b1592b9b8a6'
DECODER = 'a7d2a9bc3228da2a7671663354ac70cad4c6faaf89dbd2c923594b9cfbffc8ef'
ARCHIVE = 'd2af8c6c0f6c9e647111ec557cd7e2b1fcbc95e95dadebf3e85bca945b5c48ae'
SCORES = (.7338077882448473,.7530457023625227,.412166673543502,.5828394128644735)


def decode(action,flip,reason,dep):
    weight = dep['original_weight']
    x = weight*action.float().cpu()+(1.-weight)*flip.float().cpu()
    z = ((x.double()-dep['mean'])/dep['scale'])@dep['coefficient'].double().T+dep['intercept']
    code = dep['class_codes'][:,None]
    bits = ((code & (1 << torch.arange(4)))>0).double()
    return torch.cat((z.softmax(1)@bits,reason.cpu().double().sigmoid()),1)


def init(root,config):
    opt = replay.load_config('configs/vetra_ci26.yaml')
    wp,dp,tp = root/'averaged_weights.pth',root/'deploy/vetra_from_scratch_deploy.pth',root/'tta_outputs.pt'
    if tuple(file_sha256(p) for p in (wp,dp,tp))!=(WEIGHT,DECODER,ARCHIVE):
        raise ValueError('Unexpected historical artifact')
    state,dep,arc = map(load,(wp,dp,tp))
    if (file_sha256(config)!=state['identity']['config_hash'] or dep['source_checkpoint_sha256']!=WEIGHT or
            arc['metadata']['stage_a_checkpoint_sha256']!=WEIGHT or file_sha256(Path(opt['backbone']))!=opt['public_sha256']):
        raise ValueError('Broken Stage C provenance')
    cfg = replay.load_config(config)
    cfg['backbone']['pretrained_weights'] = opt['backbone']
    if cfg['experiment'].get('feature_cache_enabled',False) or not opt['image_only']:
        raise ValueError('Only direct RGB')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    net = replay.build_model(cfg,torch.device('cpu')).eval()
    net.load_state_dict(state['model'],strict=True)
    net.requires_grad_(False).cuda()
    train,test = [replay.make_dataset(cfg,s) for s in ('train','test')]
    names = [r.file_name for r in test.samples]
    train_names = [r.file_name for r in train.samples]
    if (len(set(names))!=len(test) or len(test)!=4572 or len(set(train_names))!=16082 or
            len(train)!=16082 or set(train_names)&set(names)):
        raise ValueError('Wrong input split')
    a,f = [arc[k]['test'] for k in ('original','flip')]
    if any(list(row['file_name'])!=names for row in (a,f)):
        raise ValueError('Historical image order mismatch')
    tau = torch.cat((dep['action_thresholds'],dep['reason_thresholds'])).double()
    p = decode(a['action_final'],f['action_final'],a['reason_final'],dep)
    y = torch.cat((a['action_target'],a['reason_target']),1).bool()
    base = metrics(y,p>=tau)
    if not np.allclose([base[k] for k in NAMES],SCORES,rtol=0,atol=1.e-10):
        raise ValueError('Archive endpoint mismatch: '+str([base[k] for k in NAMES]))
    ref = dict(p=p,y=y,a=a['action_final'],r=a['reason_final'],f=f['action_final'],names=names)
    scale = {k+'_scale':state['inference_scales'][k] for k in ('action','reason')}
    return net,train,test,cfg,scale,dep,tau,ref


def check(ref,start,names,y,p,a,r,f,tau):
    span = slice(start,start+len(names))
    if names!=ref['names'][span] or not torch.equal(y.bool(),ref['y'][span]):
        raise ValueError('Evaluation data mismatch')
    if p.shape!=ref['p'][span].shape or not torch.isfinite(p).all():
        raise ValueError('Nonfinite prediction')
    counts = {k:int((z.cpu()!=ref[k][span]).sum()) for k,z in [('a',a),('f',f),('r',r)]}
    counts['bits'] = int(((p>=tau)!=(ref['p'][span]>=tau)).sum())
    return counts


@torch.no_grad()
def rgb(net,images,scale,dep,*,retain_map=False):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        flipped = net(images.flip(-1),**scale)
        f = remap_horizontal_flip_actions(flipped['action_logits_final']).float()
        if retain_map:
            fmap = remap_horizontal_flip_actions(flipped['label_attention'][:,:4]).float()
        del flipped
        out = net(images,**scale)
        if retain_map:
            out['flip_map'] = fmap.reshape(len(f),4,45,80).flip(-1).flatten(2)
    a,r = out['action_logits_final'].float(),out['reason_logits_final'].float()
    p = decode(a,f,r,dep)
    return p,a,r,f,out


@torch.no_grad()
def run(root,config,dest,limit):
    if dest.exists() or root.resolve() in dest.resolve().parents or not 0<limit<=4572:
        raise ValueError('Need fresh output and a valid check size')
    net,_,test,cfg,scale,dep,tau,ref = init(root,config)
    counts = dict(a=0,r=0,f=0,bits=0)
    seen = 0
    for batch in loader(test,list(range(limit)),cfg,4,2,20260806):
        p,a,r,f,out = rgb(net,batch['image'].cuda(),scale,dep)
        err = check(ref,seen,list(batch['file_name']),truth(batch),p,a,r,f,tau)
        for k,v in err.items():
            counts[k] += v
        seen += len(p)
        if seen%500==0 or seen==limit:
            print('STAGE_C_RGB',seen,counts,flush=True)
        del out
    record = dict(n=seen,total=len(test),reference=WEIGHT,decoder=DECODER,archive=ARCHIVE,
                  config=file_sha256(config),order=object_sha256(ref['names'][:seen]),scale=scale,
                  differences=counts,archive_scores=dict(zip(NAMES,SCORES)),full_match=seen==4572 and not any(counts.values()))
    atomic(dest,record)
    if seen!=limit or any(counts.values()):
        raise ValueError('Direct image control did not reproduce archive')


if __name__=='__main__':
    parser = ArgumentParser()
    for field in ('root','config','dest'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--limit',type=int,default=4572)
    run(**vars(parser.parse_args()))

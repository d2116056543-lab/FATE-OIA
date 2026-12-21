"""Single RGB inference using one exported task model and the frozen public backbone."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from fate_oia.engine.ci26_base import load, make_base, restore_task, file_sha256
from fate_oia.engine.ci26_deploy import device_copy, views
from fate_oia.models.ci26_repair import build_policy
from fate_oia.transforms import AspectRatioLetterboxTransform


def restore(package,backbone=None):
    ck = load(package)
    opt,cfg = ck['opt'],ck['cfg']
    path = backbone or opt['backbone']
    if file_sha256(path)!=opt['public_sha256']:
        raise ValueError('Incorrect frozen DINO')
    cfg['backbone']['pretrained_weights']=str(path)
    model = make_base(cfg,opt)
    restore_task(model,ck['model'])
    policy = build_policy(model.foundation.predicate_head.names,cfg,opt).cuda()
    policy.load_state_dict(ck['policy'],strict=True)
    return model.eval().requires_grad_(False),policy.eval().requires_grad_(False),device_copy(ck['dep'])


@torch.inference_mode()
def infer(deployed,images):
    model,policy,dep = deployed
    s = views(model,{'image':images},dep,True)
    state,path = policy(s,dep['ref'])
    result = dict(p0=s['p0'],p=state['p'],b=state['p']>=s['tau'],tau=s['tau'],reads=state['spent'])
    for t,step in enumerate(path):
        prefix = 'read%d_'%(t+1)
        for key in ('question','centers','op','partner','permission'):
            result[prefix+key] = step['ins'][key][:,0]
        if 'sites' in step['ins']:
            result[prefix+'sites'] = step['ins']['sites'][:,0]
        for key in ('approved','undo','increment'):
            result[prefix+key] = step['decision'][key][:,0]
        result[prefix+'purchased'] = step['obs']['active'][:,0]
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('package',type=Path)
    parser.add_argument('image',type=Path)
    parser.add_argument('--backbone',type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    with Image.open(args.image) as im:
        x = AspectRatioLetterboxTransform(360,640,patch_size=8)(im.convert('RGB'))
    output = infer(restore(args.package,args.backbone),x[None].cuda())
    print(json.dumps({k:v.tolist() for k,v in output.items()},allow_nan=False))

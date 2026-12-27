"""Make one self-contained model; check the merged FFN independently on RGB batches."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import ci28_trunk as trunk
import ci33_image as image
from ci33_full_verify import ID, RUN, check, read, audit, axis, dec
from ci33_tail_trial import batches, setup, infer, dataset, model, axes
from fate_oia.engine.ci26_base import digest_state, atomic, object_sha256


@torch.no_grad()
def load_bundle(path, device):
    # No access to the data split, parent checkpoint or public encoder in this loader.
    ck=torch.load(path,weights_only=True,map_location='cpu')
    check(ck['parent']==ID and ck['format']=='merged_tail_v1','Wrong bundle')
    check(ck['hash']==digest_state({k:v for k,v in ck.items() if k!='hash'}),'Corrupt state')
    mod=SimpleNamespace(exchange=image.exchange,addon=image.addon,driver=image.driver,source=image.source)
    b=torch.nn.Module(); b.patch_embed=torch.nn.Module(); b.patch_embed.proj=torch.nn.Conv2d(3,384,14,stride=14)
    for key in ('cls_token','register_tokens','mask_token','pos_embed'):
        b.register_parameter(key,torch.nn.Parameter(torch.empty_like(ck['backbone'][key])))
    b.blocks=torch.nn.ModuleList(trunk.Block() for _ in range(12)); b.norm=torch.nn.LayerNorm(384,eps=1.e-6)
    b.load_state_dict(ck['backbone'],strict=True); b.prepare=trunk.RegSmall.prepare.__get__(b)
    net=image.build(mod,ck).to(device)
    return SimpleNamespace(mod=mod,net=net,backbone=b.to(device).eval().requires_grad_(False),spec=ck['spec'],device=device)


@torch.no_grad()
def predict(p, rgb):
    x=torch.cat([rgb,rgb.flip(-1)])
    raw=p.mod.driver.encode(p.backbone,x,p.mod.source)
    z=image.predict(p.mod,p.net,raw,'live')[1]['z']
    return torch.stack(z.chunk(2),1).cpu().numpy()


@torch.no_grad()
def export(data, root, device):
    torch.set_num_threads(3); torch.set_float32_matmul_precision('high')
    parent=setup(data,device); m=read(root/'manifest.json'); e=read(root/'COMPLETE.json')
    check(m['identity']==e['identity'] and all(audit.sha(root/k)==v for k,v in e['files'].items()),'Incomplete source')
    ck=torch.load(root/'role.pth',weights_only=True,map_location='cpu'); note=read(root/'train_choice.json')
    check(ck['parent']==ID and ck['weights']==parent.digest==digest_state(ck['model']) and ck['spec']==parent.spec
          and ck['layer']=='blocks.11.mlp.fc2.weight' and ck['identity']==m['identity'] and ck['lock']==e['lock'],'Wrong parent or arm')
    sketch=torch.load(root/'sketch.pth',weights_only=True,map_location='cpu')
    check(sketch['identity']==m['identity'] and sketch['step']==64,'Incomplete sketch')
    directions,_=axes.build(sketch['sum'].to(device).sum(0)/64)
    updates={k:d*note['absolute'] for k,d in directions.items()}
    check(e['lock']==object_sha256([m['identity'],digest_state(updates),audit.sha(root/'train_choice.json')]),'Update lock')
    np.testing.assert_array_equal(ck['delta'].numpy(),updates['role'].cpu().numpy())
    check(abs(float(ck['delta'].norm())/float(parent.weight.norm())-note['relative'])<1.e-7,'Step size')
    state={k:v.cpu() for k,v in parent.backbone.state_dict().items()}
    state[ck['layer']]=state[ck['layer']]+ck['delta']
    bundle=dict(parent=ID,format='merged_tail_v1',backbone=state,model=ck['model'],spec=ck['spec'],source=e['lock'])
    bundle['hash']=digest_state(bundle); target=root/'role_merged.pth'
    if not target.exists():atomic(target,bundle)
    merged=load_bundle(target,device)
    check(digest_state(merged.backbone.state_dict())==digest_state(state) and digest_state(merged.net.state_dict())==parent.digest
          and merged.spec==parent.spec,'Reload drift')
    ds=dataset(read(data/'ci33_local_rgb.json')['images'],'test'); bs=m['micro']; positions=[]
    for start in (0, (len(ds)//(2*bs))*bs, ((len(ds)-1)//bs)*bs):
        positions.extend(range(start,min(start+bs,len(ds))))
    with np.load(root/'pred.npz',allow_pickle=False) as z:
        for batch,ids in batches(ds,positions,bs,0):
            x=batch['image'].to(device); a=predict(merged,x); b=infer(parent,x,{'role':updates['role']})['role']
            np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a,z['role'][ids])
            np.testing.assert_array_equal(axis.read(a[:,0],a[:,1],merged.spec)>=dec.logit(merged.spec['tau']),
                                          axis.read(b[:,0],b[:,1],parent.spec)>=dec.logit(parent.spec['tau']))
    result=dict(model_count=1,views=2,merged=True,verified_rows=positions,exact_logits=True,
                sha256=audit.sha(target),state=bundle['hash'],identity=m['identity'],source=audit.sha(root/'COMPLETE.json'))
    audit.save(root/'export_verified.json',result);print('MERGED_RELOAD_OK',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--device',default='cuda');export(**vars(ap.parse_args()))

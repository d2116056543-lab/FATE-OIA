"""Single-file deployment of the prespecified late-phase whole-head diagnostic."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
import ci33_mass_image as packed
from ci33_phase_rgb import prepare, PACK
from ci33_jec_reference import read,check,audit,dataset,batches,atomic,log,atomic_npz,file_sha256,digest_state

HEAD='bdefcfd2ca8d6ba23ff61e3b4bb8d1bfbd4f33c7c0dd74a39c6e5a3d5d34bd76'
SCHEMA='ci33-late-signed-mass-v1'


@torch.no_grad()
def export(data,path):
    check(not path.exists(),'Destination exists')
    _,nets,m=prepare(data);src=data/'ci33_phase01'
    check(m==read(src/'manifest.json') and m['weights']['all']==HEAD and m['packing']==PACK,'Not the verified mean')
    payload=torch.load(data/'ci33_mass_replay01/ci33_mass.pth',map_location='cpu',weights_only=True)
    payload['model']=nets['all'].cpu().state_dict();payload['version']=SCHEMA
    payload['calibration']['spec']=m['specs']['all'];payload['calibration_hash']=digest_state(payload['calibration'])
    payload['phase']=[5,12];payload['history']=m['checkpoint']
    atomic(path,payload)


def load(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True);c=ck['calibration'];spec=c['spec']
    check(ck['version']==SCHEMA and ck['epoch']==12 and ck['phase']==[5,12] and
          digest_state(ck['encoder'])==packed.ENCODER and digest_state(ck['model'])==HEAD and
          digest_state(c)==ck['calibration_hash'],'Wrong late checkpoint')
    image=packed.image
    mod=SimpleNamespace(exchange=image.exchange,addon=image.addon,driver=image.driver,source=image.source)
    net=image.build(mod,ck).to(device);f=net['field'];encoder=packed.PackedEncoder(ck['encoder']).to(device)
    np.testing.assert_array_equal(f.prior.cpu().numpy(),spec['prior'])
    np.testing.assert_allclose((f.signs*F.softplus(f.factor)).cpu().numpy(),spec['edges'],rtol=1.e-6,atol=1.e-8)
    check(len(spec['tau'])==25 and spec['mirror']==.25 and all(c[k].shape==(12,2) for k in ('weights','center')),'Readout')
    return SimpleNamespace(mod=mod,net=net,backbone=encoder,spec=spec,w=c['weights'].numpy(),mu=c['center'].numpy())


def replay(data,root):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high');root.mkdir(exist_ok=False)
    path=root/'ci33_late.pth';export(data,path);sha=audit.sha(path);p=load(path,'cuda')
    ds=dataset(Path(read(data/'ci33_local_rgb.json')['images']),'test');hashes=read(data/'ci27_scan01/data.json')['test_hashes']
    names=np.asarray([s.file_name for s in ds.samples]);pos=0;out=[];check(len(ds)==4572,'Coverage')
    atomic(root/'manifest.json',dict(checkpoint=sha,head=HEAD,independent_test=False,batch=5,images=len(ds),
           code={k:audit.sha(Path(__file__).with_name(k)) for k in ('ci33_phase_image.py','ci33_mass_image.py','ci33_phase_rgb.py')}))
    log(root,'init',checkpoint=sha)
    for batch,ix in batches(ds,list(range(len(ds))),5,0):
        np.testing.assert_array_equal(ix,np.arange(pos,pos+len(ix)))
        check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'RGB mismatch')
        out.append(packed.logits(p,batch['image'].cuda()));pos+=len(ix)
        if pos==5 or pos%500==0 or pos==len(ds):log(root,'rgb',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
    z=np.concatenate(out);bits=packed.dec.sigmoid(z)>=p.spec['tau']
    check(z.shape==(4572,25) and np.isfinite(z).all() and audit.sha(path)==sha,'Output mismatch')
    pred=atomic_npz(root/'pred.npz',names=names,z=z,bits=bits)
    atomic(root/'COMPLETE.json',dict(checkpoint=sha,sha=pred,n=pos,manifest=audit.sha(root/'manifest.json')))
    log(root,'complete',sha=pred)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path);ap.add_argument('--data',type=Path)
    ap.add_argument('--root',type=Path);ap.add_argument('images',type=Path,nargs='*')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    a=ap.parse_args()
    if a.checkpoint:
        from PIL import Image
        from fate_oia.transforms import AspectRatioLetterboxTransform
        check(bool(a.images),'No RGB input');torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
        p=load(a.checkpoint,a.device);transform=AspectRatioLetterboxTransform(360,640,patch_size=8)
        for path in a.images:
            with Image.open(path) as im:rgb=transform(im.convert('RGB')).unsqueeze(0).to(a.device)
            prob=packed.dec.sigmoid(packed.logits(p,rgb))[0];bits=prob>=p.spec['tau']
            print(json.dumps(dict(image=path.name,probabilities=prob.tolist(),actions=bits[:4].tolist(),
                                  reason_indices=np.flatnonzero(bits[4:]).tolist()),allow_nan=False))
    elif a.data and a.root:replay(a.data,a.root)
    else:ap.error('Use --checkpoint with RGB paths or --data and --root for archival replay')

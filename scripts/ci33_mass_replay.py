"""Validate the packaged model by a fresh RGB pass, before reading the comparison archive."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_mass_image as deploy
from ci33_jec_reference import (read,check,audit,dataset,batches,atomic,log,atomic_npz,file_sha256)


def run(data,root):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high');root.mkdir(exist_ok=False)
    path=root/'ci33_mass.pth';deploy.export(data,path);p=deploy.load(path,'cuda')
    ds=dataset(Path(read(data/'ci33_local_rgb.json')['images']),'test');hashes=read(data/'ci27_scan01/data.json')['test_hashes']
    names=np.asarray([s.file_name for s in ds.samples]);pos=0;out=[];check(len(ds)==4572,'Coverage')
    meta=dict(checkpoint=audit.sha(path),n=4572,batch=5,independent_test=False,calibration='fixed from training pilot',
              code={k:audit.sha(Path(__file__).with_name(k)) for k in ['ci33_mass_image.py','ci33_mass_replay.py']})
    atomic(root/'manifest.json',meta);log(root,'init',checkpoint=meta['checkpoint'])
    for batch,ix in batches(ds,list(range(len(ds))),5,0):
        np.testing.assert_array_equal(ix,np.arange(pos,pos+len(ix)))
        check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'Image mismatch')
        out.append(deploy.logits(p,batch['image'].cuda()));pos+=len(ix)
        if pos==5 or pos%500==0 or pos==len(ds):log(root,'rgb',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
    z=np.concatenate(out);bits=deploy.dec.sigmoid(z)>=p.spec['tau']
    check(pos==4572 and z.shape==(4572,25) and np.isfinite(z).all() and audit.sha(path)==meta['checkpoint'],'Output')
    sha=atomic_npz(root/'pred.npz',names=names,z=z,bits=bits)
    atomic(root/'COMPLETE.json',dict(checkpoint=meta['checkpoint'],sha=sha,n=pos,manifest=audit.sha(root/'manifest.json')))
    log(root,'complete',sha=sha)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    run(**vars(ap.parse_args()))

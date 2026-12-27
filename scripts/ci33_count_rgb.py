"""Complete the missing training-side calibration energies, without storing backbone features."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_arbitrate_rgb as rgb
from ci33_mid_probe import prepare,batches,atomic,atomic_npz,read,log,audit,check,digest_state
from ci33_jec_reference import file_sha256


@torch.no_grad()
def run(data,root):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    p=rgb.setup(data,data/'ci33_mid01');ds,_,ids,_,_,_=prepare(data);n=len(ids)
    names=np.asarray([ds.samples[i].file_name for i in ids]);scan=read(data/'ci27_scan01/data.json')
    with np.load(data/'ci29_ci33cfs01/pred.npz',allow_pickle=False) as src:
        np.testing.assert_array_equal(names,src['cal_names']);v=src['cal_views']
    check(n==1312 and len(set(names))==n,'Calibration split')
    root.mkdir(exist_ok=False);meta=dict(n=n,weight=rgb.WEIGHT,batch=5,cache=False,uses_test=False,primary='count_conditional',
             code=audit.sha(Path(__file__)),source=audit.sha(data/'ci29_ci33cfs01/pred.npz'))
    atomic(root/'manifest.json',meta);log(root,'init',weight=rgb.WEIGHT);pos=0;energies=[];views=[]
    for batch,ix in batches(ds,ids,5,0):
        np.testing.assert_array_equal(ix,ids[pos:pos+len(ix)])
        check(all(file_sha256(ds.samples[i].image_path)==scan['hashes'][i] for i in ix),'RGB changed')
        raw=rgb.image.encode(p,batch['image'].cuda());loc=rgb.model.predict(p.mod,p.net,raw,'live')[1]
        def pair(x):return torch.stack(x.chunk(2),1).cpu().numpy()
        energies.append(pair(loc['energy']));views.append(pair(loc['z']));pos+=len(ix)
        if pos==5 or pos%300==0 or pos==n:log(root,'rgb',n=pos)
    z=np.concatenate(views);err=float(abs(z-v).max())
    check(pos==n and digest_state(p.net.state_dict())==rgb.WEIGHT and np.isfinite(z).all(),'Coverage or weights')
    sha=atomic_npz(root/'pred.npz',names=names,views=z,energy=np.concatenate(energies),states=p.net['field'].states.cpu().numpy())
    atomic(root/'COMPLETE.json',dict(n=n,sha=sha,manifest=audit.sha(root/'manifest.json'),max_abs=err,exact=bool(np.array_equal(z,v))))
    log(root,'complete',sha=sha,max_abs=err)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    run(**vars(ap.parse_args()))

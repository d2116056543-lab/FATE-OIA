"""Paired 30-image replay. Keep all outputs from this device together, even on a mismatch."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_count_rgb as run
import ci33_daw_trial as tr


@torch.no_grad()
def collect(data,root):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high');p=run.rgb.setup(data,data/'ci33_mid01')
    ds,_,ids,_,_,_=run.prepare(data);n=len(ids);scan=run.read(data/'ci27_scan01/data.json')
    names=np.asarray([ds.samples[i].file_name for i in ids]);src=data/'ci29_ci33cfs01/pred.npz'
    with np.load(src,allow_pickle=False) as a:
        np.testing.assert_array_equal(names,a['cal_names']);views=a['cal_views']
    src2=data/'ci29_ci33bpe01/COMPLETE.json';run.check(run.audit.sha(src2)==tr.tr.RECEIPT,'Calibration')
    par=run.read(src2)['params']['bipolar'];pars=[torch.as_tensor(np.asarray(par[k])[13:,1::2],device='cuda') for k in ('mean','coef')]
    run.check(n==1312 and len(set(names))==1312,'Calibration images');root.mkdir(exist_ok=False)
    meta=dict(n=n,weight=run.rgb.WEIGHT,batch=30,cache=False,uses_test=False,primary='count_conditional',
              code=run.audit.sha(Path(__file__)),source=run.audit.sha(src))
    run.atomic(root/'manifest.json',meta);run.log(root,'init',weight=run.rgb.WEIGHT);pos=0;rows={}
    for batch,ix in run.batches(ds,ids,30,0):
        np.testing.assert_array_equal(ix,ids[pos:pos+len(ix)])
        run.check(all(run.file_sha256(ds.samples[i].image_path)==scan['hashes'][i] for i in ix),'File bytes changed')
        raw=tr.tr.run4.encode(p,batch['image'].cuda());loc=run.rgb.model.predict(p.mod,p.net,raw,'live')[1]
        v=tr.observe(p,p.net,raw,pars);v['energy']=torch.stack(loc['energy'].chunk(2),1).cpu().numpy()
        for k in ('views','static','shift','energy','moments','delta'):rows.setdefault(k,[]).append(v[k])
        pos+=len(ix)
        if pos==30 or pos%300==0 or pos==n:run.log(root,'rgb',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
    out={k:np.concatenate(t) for k,t in rows.items()};err=float(abs(out['views']-views).max())
    run.check(pos==n and run.digest_state(p.net.state_dict())==run.rgb.WEIGHT,'Coverage or state')
    sha=run.atomic_npz(root/'pred.npz',names=names,states=p.net['field'].states.cpu().numpy(),**out)
    run.atomic(root/'COMPLETE.json',dict(n=n,sha=sha,manifest=run.audit.sha(root/'manifest.json'),max_abs=err,exact=bool(np.array_equal(out['views'],views))))
    run.log(root,'complete',sha=sha,max_abs=err)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    collect(**vars(ap.parse_args()))

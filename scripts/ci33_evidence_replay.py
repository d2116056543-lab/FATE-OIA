"""Run the same read-only checks on the machine holding the large archives."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import traceback

import numpy as np
import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis
import ci33_conditional as cond
import ci33_full_verify as full
from ci33_moments import grammar, population
from ci33_witness_verify import archive

PILOT = 'ci29_ci33fine01'
STUDIES = ['binding','increment','full','address','null','nullexact']


def link_inputs(data, view, name, files):
    folder=view/name;folder.mkdir(exist_ok=True)
    for f in files:
        src=data/name/f;dest=folder/f
        if not dest.exists():os.link(src,dest)
        audit.require(os.path.samefile(src,dest),'Not the original file: '+str(src))


def prepare(data,view,stage):
    # Only read the linked files. All newly created evidence stays in the separate view.
    view.mkdir(exist_ok=True)
    link_inputs(data,view,'ci27_scan01',['data.json'])
    link_inputs(data,view,'ci28_scores01',['COMPLETE.json','outer.npz',*['oof%d.npz'%i for i in range(4)]])
    if stage in ('full','address'):
        link_inputs(data,view,'ci29_single_full01',['development.npz','manifest.json'])
        folder=view/'ci33_axis_full01';folder.mkdir(exist_ok=True)
        if not (folder/'pred.npz').exists():
            x,m,y,g,n=cond.load(view,'development');spec=axis.export(population(view,'development'),m)
            z=axis.read(x['z'],x['flip'],spec);tau=np.asarray(m['tau']);pred=dec.sigmoid(z)>=tau
            audit.require(hashlib.sha256(pred.tobytes()).hexdigest()==
                          'd53afbe069c99966a44865a88c9f7b25ce2501c331de38267abf1e2d7b52a400','Local reference decisions')
            tmp=folder/'building.npz';np.savez_compressed(tmp,names=n,y=y,tau=tau,z=z,pred=pred)
            tmp.replace(folder/'pred.npz')
    else:
        link_inputs(data,view,'ci29_single_pilot01',['outer.npz','cal.npz'])
        link_inputs(data,view,'ci29_single_pilot02',['manifest.json'])
        link_inputs(data,view,PILOT,['manifest.json','events.jsonl','COMPLETE.json','pred.npz','gradients.json'])
        _,meta,y,g,n=cond.load(view,'outer');tau=np.array(meta['tau'])
        m,_,extra,_=archive(view/PILOT,y,n,tau)
        spec=dict(tau=m['tau'],mirror=.25,reflect=dec.PI.tolist(),groups=grammar(population(view,'outer'))[:2],
                  prior=extra['prior'].tolist(),edges=extra['edges'].tolist())
        z=axis.read(extra['paired_native'],extra['paired_flip'],spec)
        f1=full.count(y,z>=dec.logit(tau))
        audit.require(f1==[.7541112320177645,.7772775170035444,.5054743115460918,.6363841044692109],'Pilot reference')
        audit.save(view/PILOT/'joint_replay.json',dict(spec=spec,f1=f1))
    name='ci29_ci33'+stage+'01';r=full.read(data/name/'COMPLETE.json')
    files={'manifest.json','events.jsonl','COMPLETE.json',*r['files']}
    if stage=='full':files.update('epoch_%02d.npz'%i for i in range(1,13))
    if stage in ('binding','increment','null','nullexact'):
        weight='probe.pth' if stage.startswith('null') else 'last.pth';files.add(weight)
        audit.require(audit.sha(data/name/weight)==r['checkpoint'],'Weights SHA')
    link_inputs(data,view,name,sorted(files))
    return name


def run(data,view,stages):
    audit.require(view.resolve().parent!=data.resolve() and view.resolve()!=data.resolve(),'Separate audit view required')
    for stage in stages:
        try:
            name=prepare(data,view,stage);root=view/name;out=root/'verified.json'
            if not out.exists():
                with contextlib.redirect_stdout(io.StringIO()):
                    if stage=='full':full.verify(root,full.check_inputs(view,root))
                    else:
                        import importlib
                        kind={'address':'query','nullexact':'null'}.get(stage,stage)
                        importlib.import_module('ci33_'+kind+'_verify').verify(view,name)
            result=full.read(out)
            audit.require(result['n']==(4572 if stage in ('full','address') else 3124),'Report size')
            print(stage,'PASS',audit.sha(out),out.stat().st_size,flush=True)
        except Exception:
            print(stage,'FAIL',traceback.format_exc()[-1400:],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--view',type=Path,required=True);p.add_argument('stages',nargs='+',choices=STUDIES)
    run(**vars(p.parse_args()))

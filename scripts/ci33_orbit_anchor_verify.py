"""Independently reproduce both the original discrepancy and the repaired training path."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_orbit_verify as run
from ci33_mass import project
from ci33_pivot_verify import offset


def compare(t,source,part,data,m,e,ref):
    b=run.b;p=part+'_';y,g,tau,spec,v,en,dx,z,stats=run.prepare(data,part,m,e,ref,t)
    for k in ['views','energy','names','action','delta','static_shift',*[s+'_shift' for s in run.ACT]]:
        np.testing.assert_array_equal(t[p+k],source[p+k])
    np.testing.assert_array_equal(t[p+'legacy_reasons'],source[p+'reasons'])
    def raw(v):return b.dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'],mode='mirror_only')[:,13:]
    old=raw(v);u=v.astype(float);u[:,0,13:]+=dx;u[:,1,13:]+=t[p+'legacy_dx_mirror']
    legacy=project(old,raw(u),spec['edges']);standard=old+offset(v,spec,dx)
    a=run.shifted(v,en,t[p+'orbit_shift']);noalloc=run.decode(a,spec,dx);message=noalloc[:,13:]-standard
    def score(base,shift):return message+project(base,base+shift,spec['edges'])
    left=score(legacy,source[p+'orbit_update']);right=score(standard,t[p+'orbit_update'])
    np.testing.assert_allclose(left,source[p+'reasons'],atol=6e-6,rtol=0)
    np.testing.assert_allclose(right,t[p+'reasons'],atol=6e-6,rtol=0)
    cut=b.dec.logit(tau);saved=source[p+'reasons'];cf=score(standard,source[p+'orbit_update'])
    np.testing.assert_array_equal(left>=cut[13:],saved>=cut[13:]);np.testing.assert_array_equal(right>=cut[13:],t[p+'reasons']>=cut[13:])
    drift=abs(cf-saved);n=int(((cf>=cut[13:])!=(saved>=cut[13:])).sum())
    b.check(n=={'outer':23,'cal':10}[part],'Failure could not be reproduced')
    out=dict(legacy_max=float(abs(left-saved).max()),corrected_max=float(abs(right-t[p+'reasons']).max()),
             mismatch_before=float(drift.max()),affected_before=n,refit_bits=int(((right>=cut[13:])!=(cf>=cut[13:])).sum()))
    for k in ('plain','opposite'):
        d=run.shifted(v,en,t[p+'same_'+k]);alt=run.decode(d,spec,dx)
        out[k]=run.contrast(alt[:,:4],noalloc[:,:4],y,cut[:4],g,quota=z['original'][:,:4]>=cut[:4],ref=z['original'][:,:4])
    return out


def verified(data,root):
    b=run.b;old=data/'ci33_orbit01';prior=run.check_fit(data,old,False);report=run.verify(data,root,run.ANCHOR)
    manifest=b.read(root/'manifest.json');b.check(manifest['parent']==run.ID and manifest['legacy']==prior['sha'],'Parent drift')
    def state(r):return torch.load(r/'fit.pth',map_location='cpu',weights_only=True)['nets']
    prev,now=state(old),state(root)
    b.check(all(torch.equal(v,prev[k])==k.startswith('act.') for k,v in now.items()),'Control leakage')
    report['parameter_distance']={k:float((v-prev[k]).norm()) for k,v in now.items()}
    m,e,_=run.protocol(data,data/'ci29_ci33risk01')
    with np.load(root/'pred.npz',allow_pickle=False) as t,np.load(old/'pred.npz',allow_pickle=False) as s,np.load(data/'ci29_ci33risk01/pred.npz',allow_pickle=False) as ref:
        for part in run.PARTS:report['parts'][part]['anchor']=compare(t,s,part,data,m,e,ref)
    report.update(repair=b.audit.sha(Path(__file__)),legacy=prior['sha']);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--partial',action='store_true');a=p.parse_args()
    if a.partial:print(run.check_fit(a.data,a.root,True,run.ANCHOR)['n'])
    else:run.b.audit.save(a.root/'verified.json',verified(a.data,a.root))

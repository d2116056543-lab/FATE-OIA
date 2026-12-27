"""Independent test of the two possible correction orders on real per-view diagnostics."""
import argparse
from pathlib import Path
import numpy as np
import torch
from ci33_orbit_mirror import anchored_mix, core
from ci33_pivot_verify import offset, b
from ci33_claim_screen import load, restore
from ci33_mid_probe import atomic, audit


def compare(t, data):
    v=t['views'].astype(float);n=len(v)
    _,_,dx,spec=restore(data,t)
    other={'views':v[:,::-1], 'moments':t['moments'][:,::-1]}
    _,_,rev,_=restore(data,other)
    d=torch.from_numpy(np.vstack([dx,rev]));r=torch.from_numpy(np.vstack([v[:,0,13:],v[:,1,13:]]))
    w=torch.tensor(abs(np.asarray(spec['edges'])[:,9:]).sum(0));a=core.mix(r)
    def committed(z):return core.conserve(a,z-a,w).numpy()
    original=committed(core.mix(r+d));fixed=committed(anchored_mix(r,d))
    standard=[]
    for inp,shift in [(v,dx),(v[:,::-1],rev)]:
        raw=b.dec.signed_readout(inp[:,0],inp[:,1],spec['edges'],spec['prior'],mode='mirror_only')[:,13:]
        standard.append(raw+offset(inp,spec,shift))
    reference=np.vstack(standard);np.testing.assert_allclose(fixed,reference,rtol=0,atol=2.e-12)
    check = abs(original-reference)
    return dict(n=n, mismatch=(check[:n]>6.e-6).sum().item(),max=float(check[:n].max()),
                mirror_max=float(check[n:].max()),corrected_max=float(abs(fixed-reference).max()),
                mean_abs=float(check.mean()),different_dx=float((abs(d-core.paired(d))>1.e-8).double().mean()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);t,_,_,sha=load(a.data,a.root,'fit');q=compare(t,a.data)
    q.update(source=sha,code=audit.sha(Path(__file__)),fix=audit.sha(Path(__file__).with_name('ci33_orbit_mirror.py')))
    print(q,flush=True);atomic(a.root/'mirror_check.json',q)

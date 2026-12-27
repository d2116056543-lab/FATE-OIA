"""Forensic replay, not a replacement for the failed Orbit deployment verifier."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_orbit as core
import ci33_orbit_verify as audit
from ci33_mass import project
from ci33_pivot_verify import offset
from ci33_reversal import explain_gap


def anchored_mix(r, dx):
    # Each orientation is an anchor during fitting. Its ONE correction has to be
    # applied to both aligned inputs, before mixing their probabilities.
    import torch.nn.functional as F
    a, b = r+dx, core.paired(r)+dx
    def blend(x,y):
        return torch.logaddexp(F.logsigmoid(x)+x.new_tensor(.75).log(),
                               F.logsigmoid(y)+x.new_tensor(.25).log())
    return blend(a,b)-blend(-a,-b)


def corrected(s):
    a=s['evidence']; r=s['r'][:,9:].double()
    goal=anchored_mix(r,s['dx']);return core.conserve(a,goal-a,s['weight'])


def evaluate(data,root):
    b=audit.b; out={};fit=audit.check_fit(data,root,False);m,e,_=audit.protocol(data,data/'ci29_ci33risk01')
    src=data/'ci33_pivot01/pred.npz';b.check(b.audit.sha(src)==audit.PIVOT,'Source drift')
    with np.load(data/'ci29_ci33risk01/pred.npz',allow_pickle=False) as ref, np.load(root/'pred.npz',allow_pickle=False) as f, np.load(src,allow_pickle=False) as prev:
        np.testing.assert_array_equal(f['states'],audit.STATES)
        for part in audit.PARTS:
            y,g,tau,spec,v,en,dx,z,stats=audit.prepare(data,part,m,e,ref,f);p=part+'_';cut=b.dec.logit(tau)
            for j in ('views','delta','names','energy'): np.testing.assert_array_equal(f[p+j],prev[p+j])
            for k in audit.ACT+['static']:
                shift=f[p+k+'_shift']; key='action_only' if k=='orbit' else 'a_'+k
                z[key]=audit.decode(audit.shifted(v,en,shift),spec,dx)
                if k!='static':
                    change=f[p+k+'_change'];stats[k]=dict(cells=float(change.mean()),affected=float((change>0).mean()),abs=float(abs(shift).mean()))
            a=z['action_only'];np.testing.assert_allclose(a[:,2:4],f[p+'action'],atol=6.e-6,rtol=0)
            raw=b.dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'],mode='mirror_only')[:,13:]
            base=raw+offset(v,spec,dx)
            for k in audit.EXP:
                change=f[p+k+'_update'];b.check(change.shape==(len(y),12) and np.isfinite(change).all() and abs(change).max()<=.5,'Update')
                diff=project(base,base+change,spec['edges'])-base
                key=k if k=='orbit' else 'r_'+k
                z[key]=a.copy();z[key][:,13:]+=diff
            z['saved']=a.copy();z['saved'][:,13:]=f[p+'reasons']
            d=z['orbit']-z['saved'];stats['mismatch']=dict(count=int((abs(d)>6.e-6).sum()),max=float(abs(d).max()),
                    bits=int(((z['orbit']>=cut)!=(z['saved']>=cut)).sum()),action_max=float(abs(f[p+'action']-a[:,2:4]).max()))
            result=audit.comparison(z,y,g,tau,'orbit',stats)
            result['gap']={k:explain_gap(y[:,4:],z['original'][:,4:],z[k][:,4:],cut[4:]) for k in ('saved','orbit')}
            result['paired']=audit.compare_edits(z,y,g,tau);out[part]=result
            print(part,stats['mismatch'],flush=True)
    return dict(parts=out,fit=fit,eligible=False,verifier=b.audit.sha(Path(__file__)),
                scope='saved uses archived reason logits; orbit is post hoc canonical inference with the same updates, NOT a corrected fit')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    a=ap.parse_args();audit.b.audit.save(a.root/'discrepancy.json',evaluate(a.data,a.root))

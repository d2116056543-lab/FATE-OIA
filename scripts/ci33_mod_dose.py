"""One predeclared tenfold dose reduction, not a validation-set strength sweep."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_mod_finite as large
from ci33_mod_finite import audit, check, read, log, atomic, atomic_npz, digest_state, object_sha256
from ci33_mod_verify import recount


PLAN=dict(n=1312,cap=.005,arms=['original','true','sham','shuffled'],micro=5,
          uses_development=False,models=1,mirror=.25,feature_cache=False,primary='true')


@torch.no_grad()
def one(p,probes,params,rgb,ids):
    ctx=large.old.bridge.prefix(p,torch.cat([rgb,rgb.flip(-1)]));_,mid,h=ctx
    terms=large.mod.conditions(mid,probes,ids);patch=h[:,5:];length=patch.norm(dim=(1,2),keepdim=True)
    u=params['basis'];out={};w=params['direction']
    for arm in PLAN['arms']:
        updated=h
        if arm!='original':
            d=large.mod.delta(mid,terms[arm],u,w[arm]);mag=d.norm(dim=(1,2),keepdim=True)
            if arm=='true':check(torch.all(mag/length>=.049999),'Not the same saturated condition')
            delta=(d*(PLAN['cap']*length/mag.clamp_min(1.e-12)))@u.T
            torch.testing.assert_close(delta.norm(dim=(1,2),keepdim=True)/length,
                                       torch.full_like(length,PLAN['cap']),atol=2.e-6,rtol=0.)
            updated=torch.cat((h[:,:5],patch+delta),1)
        raw=large.old.bridge.suffix(p,ctx,updated)
        out[arm]=torch.stack(large.model.compact(p,raw)[2].chunk(2),1).cpu().numpy()
    return out


def run(data,mid,source,previous,root,resume):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    high=read(previous/'COMPLETE.json');verified=read(previous/'verified.json')
    check(high['sha']==audit.sha(previous/'pred.npz') and verified['receipt']==audit.sha(previous/'COMPLETE.json') and
          not verified['admit'] and high['identity']==verified['identity'],'High-dose receipt')
    p,probes,params,_=large.load(data,mid,source,'cuda');ids=p.cal;names=np.asarray([p.ds.samples[i].file_name for i in ids])
    with np.load(previous/'pred.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],names);original=f['original']
        np.testing.assert_allclose(f['relative'],.05,atol=1.e-6,rtol=0.)
    m=dict(plan=PLAN,weight=p.digest,previous=audit.sha(previous/'verified.json'),source=audit.sha(source/'COMPLETE.json'),
           order=object_sha256(ids),code=audit.sha(Path(__file__)),runner=audit.sha(Path(large.__file__)))
    ident=m['identity']=object_sha256(m);path=root/'pred.npz';parts={k:[] for k in PLAN['arms']};pos=0
    if resume:
        check(m==read(root/'manifest.json'),'Changed plan')
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                check(str(f['identity'])==ident,'Journal identity');pos=len(f['names'])
                np.testing.assert_array_equal(names[:pos],f['names']);np.testing.assert_array_equal(original[:pos],f['original'])
                for k in parts:parts[k].append(f[k])
    else:atomic(root/'manifest.json',m)
    log(root,'init',identity=ident,start=pos)
    for j,(batch,ix) in enumerate(large.batches(p.ds,ids[pos:],5,0),1):
        row=one(p,probes,params,batch['image'].cuda(),ix)
        np.testing.assert_array_equal(row['original'],original[pos:pos+len(ix)])
        for k in parts:parts[k].append(row[k])
        pos+=len(ix)
        if j==1 or j%60==0 or pos==len(ids):
            atomic_npz(path,identity=np.array(ident),names=names[:pos],**{k:np.concatenate(v) for k,v in parts.items()})
            log(root,'inference',n=pos)
    check(pos==len(ids)==1312 and digest_state(p.net.state_dict())==p.digest,'Frozen weights or completeness')
    y=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
    with np.load(path,allow_pickle=False) as f:
        table={k:f[k] for k in parts};np.testing.assert_array_equal(table['original'],original)
    table['relative']=np.full((len(names),2),PLAN['cap']);report=large.evaluate(table,y,names,p.spec)
    cut=large.dec.logit(p.spec['tau']);z={k:large.axis.read(table[k][:,0],table[k][:,1],p.spec) for k in parts}
    for k,v in z.items():
        direct=recount(y,z['original'],v,cut);check(all(report['scores'][k][j]==direct[j] for j in direct),'Recount')
    report.update(identity=ident,n=pos,sha=audit.sha(path),admit=False,scope='Training-side dose diagnostic only, no promotion')
    atomic(root/'COMPLETE.json',report);log(root,'complete',gates=report['gates'])


if __name__=='__main__':
    import msvcrt
    ap=argparse.ArgumentParser()
    for name in ['data','mid','source','previous','root']:ap.add_argument('--'+name,required=True,type=Path)
    ap.add_argument('--resume',action='store_true');a=ap.parse_args();a.root.mkdir(exist_ok=a.resume)
    check(not (a.root/'COMPLETE.json').exists(),'Already complete')
    with (a.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(a))
        except Exception as exc:log(a.root,'failed',error=str(exc)[:400]);raise
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

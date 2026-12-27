"""Frozen lateral replication. No fitting or selection on the replication partition."""
import argparse
import json
from pathlib import Path

import numpy as np
import ci33_bpe_verify as b
from ci33_lift_verify import archive


RECEIPT='f2f6b64b494fc6ff24dd8769080b0c11ea5081856f09be18bc2b8ba5fde6798e'
PLAN=dict(primary='side_only',replication='cal',discovery='outer',seed=334094,batch=5,
          rows=1312,mirror=.25,fit=0,reps=4000,development=False,cache=False,
          admission='both macros and quota TP strictly improve on both partitions; primary beats '
                    'variance, mean and outside by action quota and does not lose reason quota; '
                    'no net harm on unreported lateral actions. Screen, not a confirmatory test.')
KEEP=np.r_[0:2,4:13]
SIDE=np.r_[2:4,13:25]


def source(data):
    root=data/'ci29_ci33bpe01'
    m=b.read(root/'manifest.json');e=b.read(root/'COMPLETE.json')
    b.check(b.audit.sha(root/'COMPLETE.json')==RECEIPT and m['identity']==e['identity']==b.ID
            and b.digest({k:v for k,v in m.items() if k!='identity'})==b.ID
            and m['plan']['cal']==0 and m['plan']['fit']==11646 and m['plan']['arms']==b.ARMS
            and all(b.audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Source')
    return m,e['params']


def seal(old,m):
    b.check(old['spec']==m['spec'] and np.array_equal(old['tau'],m['spec']['tau']),'Readout drift')
    files=['ci33_bpe_replication.py','ci33_bpe_verify.py','ci33_bpe.py','ci33_sbef_rgb.py',
           'ci33_lift_verify.py','ci33_arbitrate_rgb.py','ci33_query_probe.py','ci33_image.py']
    meta=dict(plan=PLAN,source=RECEIPT,parent=old['source'],split=m['split'],weight=m['weight'],
              backbone=m['public'],order=b.digest(old['names'].tolist()),
              code={k:b.audit.sha(Path(__file__).with_name(k)) for k in files})
    meta['identity']=b.digest(meta)
    return meta


def collect(data,root):
    import torch
    import ci33_bpe as method
    from ci33_sbef_rgb import (setup,probe,model,image,digest_state,atomic,atomic_npz,log,file_sha256)

    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    m,params=source(data);old=archive(data,data/'ci33_lift01','cal');meta=seal(old,m)
    ds,fit,cal,outer,_,g=probe.prepare(data);parts=[fit,cal,outer]
    b.check([b.digest(list(ix)) for ix in parts]==m['split'] and [len(ix) for ix in parts]==[11646,1312,3124]
            and not any(set(g[x])&set(g[y]) for i,x in enumerate(parts) for y in parts[:i]),'Partition')
    np.testing.assert_array_equal([ds.samples[i].file_name for i in cal],old['names'])
    p=setup(data,data/'ci33_mid01');p.net.requires_grad_(True)
    hashes=b.read(data/'ci27_scan01/data.json')['hashes'];gen=torch.Generator(device='cuda').manual_seed(PLAN['seed'])
    root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta);log(root,'init',identity=meta['identity'])
    rows={};pos=0
    with torch.no_grad():
        for batch,ix in probe.batches(ds,cal,PLAN['batch'],0):
            sl=slice(pos,pos+len(ix));np.testing.assert_array_equal(ix,cal[sl])
            b.check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'RGB drift')
            raw=image.encode(p,batch['image'].cuda())
            _,local,aux,_,_=model.predict(p.mod,p.net,raw,'live')
            views=torch.stack(local['z'].chunk(2),1).cpu().numpy()
            np.testing.assert_array_equal(views,old['views']['live'][sl])
            head=p.net['detail'];v=torch.nn.functional.layer_norm(head.kv(raw.flatten(1,2)).chunk(2,-1)[1],(128,))
            b.check(torch.equal(aux['ar']@v,aux['hr']),'Wrong value stream')
            inside,outside=method.moments(head,v,aux,gen)
            delta=method.apply(method.features(inside,outside,old['live'][sl]),params)
            for k,a in dict(views=views,moments=inside,control=outside,delta=delta).items():rows.setdefault(k,[]).append(a)
            pos+=len(ix)
            if pos==5 or not pos%250 or pos==len(cal):log(root,'cal',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
    b.check(pos==PLAN['rows'] and digest_state(p.net.state_dict())==m['weight'] and
            digest_state(p.backbone.state_dict())==m['public'] and all(t.grad is None for t in p.net.parameters()),'Coverage')
    sha=atomic_npz(root/'pred.npz',names=old['names'],**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(n=pos,identity=meta['identity'],sha=sha));log(root,'complete',identity=meta['identity'])


def candidates(delta):
    b.check(delta.ndim==3 and delta.shape[1:]==(len(b.ARMS),25) and np.isfinite(delta).all(),'Delta shape')
    out={}
    for k,arm,cols in [('side_only','bipolar',SIDE),('side_reason','bipolar',np.r_[13:25]),
                       ('side_action','bipolar',np.r_[2:4]),('variance','variance',SIDE),
                       ('mean','mean',SIDE),('outside','outside',SIDE),('full','bipolar',np.arange(25))]:
        d=delta[:,b.ARMS.index(arm)];out[k]=np.zeros_like(d);out[k][:,cols]=d[:,cols]
    return out


def anchor(data,part,old,views):
    # Exact scores are device-specific. A cross-device comparison is an extra bit-level guard only.
    if part=='cal':
        ref=old['views']['live']
    else:
        root=data/'ci29_ci33fine01';receipt=b.read(root/'COMPLETE.json')
        b.check(b.audit.sha(root/'pred.npz')==receipt['files']['pred.npz'],'Remote parent archive')
        with np.load(root/'pred.npz',allow_pickle=False) as p:
            np.testing.assert_array_equal(p['names'],old['names']);np.testing.assert_array_equal(p['y'],old['y'])
            ref=np.stack((p['paired_native'],p['paired_flip']),1)
    np.testing.assert_array_equal(views,ref)
    z=b.axis.read(views[:,0],views[:,1],old['spec']);cut=b.dec.logit(old['tau'])
    np.testing.assert_array_equal(z>=cut,old['live']>=cut)
    if part=='cal':np.testing.assert_array_equal(z,old['live'])
    return z


def evaluate(data,root,part):
    m,params=source(data);old=archive(data,data/'ci33_lift01',part);spec=old['spec']
    if part=='cal':
        meta=seal(old,m);done=b.read(root/'COMPLETE.json')
        logs=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
        b.check(b.read(root/'manifest.json')==meta and done['identity']==meta['identity'] and done['n']==1312 and
                done['sha']==b.audit.sha(root/'pred.npz') and not list(root.glob('*.part')) and
                [(v['event'],v.get('n')) for v in logs]==[('init',None)]+[('cal',i) for i in [5,250,500,750,1000,1250,1312]]+
                [('complete',None)] and logs[0]['identity']==logs[-1]['identity']==meta['identity'],'Collection drift')
    else:
        b.check(part=='outer','Partition');root=data/'ci29_ci33bpe01';b.validate(data,root)
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],old['names']);v=d['views'];base=anchor(data,part,old,v)
        delta=d['delta'].astype(float);rebuilt=b.reconstruct(d['moments'].astype(float),d['control'].astype(float),base,params)
        tol=1.e-11 if part=='cal' else 2.e-5
        np.testing.assert_allclose(delta,rebuilt,rtol=tol,atol=tol)
    y=old['y'].astype(bool);g=old['group'];tau=old['tau'];cut=b.dec.logit(tau);before=base>=cut
    z={'live':base}
    for k,d in candidates(delta).items():
        z[k]=b.apply(v,spec,d)
        if k!='full':np.testing.assert_array_equal(z[k][:,KEEP],base[:,KEEP])
    report=b.score(base,z,y,g,tau,PLAN['reps']);ledger={};quota={}
    for k,t in z.items():
        q=b.fixed_volume(t,before);quota[k]=(q&y).astype(int);bits=t>=cut
        gain=(quota[k]-quota['live']).sum(0);s=report['scores'][k]
        b.check(s['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())],'Quota')
        changes=bits!=before
        ledger[k]=dict(by_label=gain.tolist(),fix=(changes&(bits==y)).sum(0).tolist(),
                       harm=(changes&(bits!=y)).sum(0).tolist(),groups=b.subgroups(y,before,bits))
        print(part,k,s['f1'][::2],s['equal_tp'],flush=True)
    contrasts={k:b.sign_test((quota['side_only']-v)[:,:4].sum(1),g) for k,v in quota.items() if k!='side_only'}
    s=report['scores']['side_only'];a,r=s['equal_tp']
    gates=dict(both=all(s['f1'][j]>report['baseline']['f1'][j] for j in (0,2)),volume=min(a,r)>0,
               controls=all(a>report['scores'][k]['equal_tp'][0] and r>=report['scores'][k]['equal_tp'][1]
                            for k in ('mean','variance','outside')),silent=ledger['side_only']['groups']['side_silent']['net']>=0)
    report.update(part=part,n=len(y),prefixes=len(set(g)),plan=PLAN,discovery=part=='outer',independent_test=False,
                  ledger=ledger,contrasts=contrasts,gates=gates,eligible=all(gates.values()),sha=b.audit.sha(root/'pred.npz'),
                  replay_max=float(abs(rebuilt-delta).max()),verifier=b.audit.sha(Path(__file__)),
                  peer_max_abs=float(abs(base-old['live']).max()),peer_bit_changes=0)
    print(part,gates,flush=True);return report


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--collect',action='store_true');ap.add_argument('--part',choices=['cal','outer'],default='cal');args=ap.parse_args()
    if args.collect:
        b.check(args.part=='cal','Collection is replication only');collect(args.data,args.root)
    b.audit.save(args.root/(args.part+'_verified.json'),evaluate(args.data,args.root,args.part))

"""Read-only training-side replay of matched finite interventions. No GPU or fitting."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
from ci33_full_verify import RUN, ID, cond, axis, audit, digest, read, check, dec, count
from ci33_tail_attribution import paired
from ci33_reflection import fixed_volume


def recount(y,ref,z,cut):
    before=ref>=cut;after=z>=cut;correct=before==y;flips=before!=after;top=fixed_volume(z,before)
    def split(mask):return [int(mask[:,:4].sum()),int(mask[:,4:].sum())]
    rank=np.subtract(split(top&y),split(before&y)).tolist()
    return dict(f1=count(y,after),corrected=split(flips&~correct),harmed=split(flips&correct),equal_tp=rank,
                max_abs_rate=float(np.abs(after.mean(0)-before.mean(0)).max()),max_abs_mean=float(np.abs((z-ref).mean(0)).max()))


def verify(data,mid,source,root):
    m=read(root/'manifest.json');e=read(root/'COMPLETE.json');d=read(source/'COMPLETE.json');a=read(source/'manifest.json')
    gate=read(mid/'gate.json');parent=read(data/RUN/'COMPLETE.json');spec=read(data/RUN/'decoder.json');cut=dec.logit(spec['tau'])
    for meta,end in ((m,e),(a,d)):
        check(meta['identity']==end['identity']==digest({k:v for k,v in meta.items() if k!='identity'}),'Identity mismatch')
    check(spec==m['spec'] and spec['mirror']==.25 and parent['identity']==ID and m['weight']==a['weight']==parent['best']['weights']
          and m['source']==audit.sha(source/'COMPLETE.json') and a['gate']==audit.sha(mid/'gate.json') and
          a['channels']==m['channels']==sorted(gate['spatial']+gate['image']) and gate['spatial_screen'] and
          m['micro']==5 and not m['plan']['uses_development'] and m['plan']['scale']==1 and m['plan']['cap']==.05 and
          m['plan']['models']==1 and not m['plan']['feature_cache'] and e['n']==1312 and d['n']==1920,'Protocol')
    check(m['script']==audit.sha(Path(__file__).with_name('ci33_mod_finite.py')) and
          all(audit.sha(Path(__file__).with_name(k))==h for k,h in a['sources'].items()) and
          all(audit.sha(source/k)==h for k,h in d['files'].items()) and e['sha']==audit.sha(root/'pred.npz') and
          not any(list(r.glob('*.part')) for r in [source,root]),'Run artifacts')
    for r,kind,n in [(source,'gradient',1920),(root,'inference',1312)]:
        events=[json.loads(l) for l in (r/'events.jsonl').read_bytes().splitlines()]
        check(events[-1]['event']=='complete' and any(v['event']==kind and v['n']==n for v in events),'Partial run')
    _,_,y,g,names=cond.load(data,'cal');rows={s:i for i,s in enumerate(names)}
    all_names=read(data/'ci27_scan01/data.json')['names'];order=[i for i,n in enumerate(all_names) if n in rows]
    check(m['order']==digest(order) and len(order)==len(rows)==1312,'Calibration source')
    probes=read(mid/'manifest.json');grp=np.array([Path(n).stem.split('_')[0] for n in all_names]);_,_,_,outer,_=cond.load(data,'outer')
    exclude=set(g)|set(outer);fit=np.flatnonzero([s not in exclude for s in grp]);keys,ix=np.unique(grp[fit],return_inverse=True)
    half=np.random.RandomState(probes['plan']['half_seed']).permutation(len(keys))[ix.reshape(-1)]%2
    ids=[]
    for i in (0,1):
        f=fit[half==i].tolist();check(digest(f)==probes['halves'][i],'Half membership')
        random.Random(a['plan']['seed']+i).shuffle(f);ids.append(f[:960])
    stream=[v for j in range(32) for h in ids for v in h[j*30:j*30+30]]
    check(len(set(stream))==1920 and not set(grp[ids[0]])&set(grp[ids[1]]) and digest(stream)==a['order'],'Gradient order')
    arms={'original','true','sham','random','add','shuffled','local_basis','local_sham','local_shuffled'}
    tail=data/'ci33_tail01';check(audit.sha(tail/'select_partial.npz')==read(tail/'COMPLETE.json')['files']['select_partial.npz'],'Parent logits')
    with np.load(root/'pred.npz',allow_pickle=False) as t,np.load(tail/'select_partial.npz',allow_pickle=False) as b:
        check(set(t.files)==arms|{'relative','identity','names'} and set(e['scores'])==arms and str(t['identity'])==m['identity'],'Arms')
        np.testing.assert_array_equal(t['names'],[all_names[i] for i in order]);np.testing.assert_array_equal(t['names'],b['names'])
        np.testing.assert_array_equal(t['original'],b['original']);y=y[[rows[n] for n in t['names']]]
        v=t['relative'];check(v.shape==(1312,2) and (v>0).all() and v.max()<=.05001,'Relative energy')
        table={k:axis.read(t[k][:,0],t[k][:,1],spec) for k in sorted(arms)}
    before=table['original'];results={};contrast={}
    for k,z in table.items():
        check(z.shape==(1312,25) and np.isfinite(z).all(),'Bad row')
        s=results[k]=recount(y,before,z,cut);check(all(s[j]==e['scores'][k][j] for j in s),'Recount '+k)
        print(k,np.round(s['f1'][::2],6),s['equal_tp'],s['corrected'],s['harmed'],flush=True)
    for key,controls in [('true',['sham','random','add','shuffled']),('local_basis',['local_sham','local_shuffled','true'])]:
        contrast[key]={}
        for arm in controls:
            contrast[key][arm]={k:paired(y[:,j],before[:,j],table[arm][:,j],table[key][:,j],cut[j])
                                for k,j in [('action',slice(4)),('reason',slice(4,25))]}
    check(e['direction_pass']==d['screen']==m['screen'] and e['admit']==(d['screen'] and all(e['gates'].values())),'Wrong promotion')
    return dict(n=len(y),identity=m['identity'],scores=results,contrasts=contrast,admit=e['admit'],primary_gates=e['gates'],
                receipt=audit.sha(root/'COMPLETE.json'),code=audit.sha(Path(__file__)),scope='1312 training images; no independent score')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ['data','mid','source','root']:parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args();audit.save(args.root/'verified.json',verify(**vars(args)))

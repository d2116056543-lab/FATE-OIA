"""Fixed change-point ablation. No inference-time mixing of models, outputs or per-row choices."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_full_verify import check_inputs,RUN,ID
from ci33_mass import b,source,readout
from ci33_source_overlap import sign_test


def verify(data,root):
    m=b.read(root/'manifest.json');e=b.read(root/'COMPLETE.json');arms=['original','query','scorer','both','all']
    ref=data/'ci33_mass_replay01';train=data/RUN;hist=b.read(train/'COMPLETE.json')['history']
    b.check(m['source']==ID and m['plan']['arms']==arms and m['plan']['primary']=='query' and
            m['plan']['late']==[5,12] and m['plan']['early']==[2,4] and not m['plan']['cache'] and
            m['plan']['mirror']==.25 and m['plan']['independent_test'] is False and
            m['code']==b.audit.sha(Path(__file__).with_name('ci33_phase_rgb.py')) and
            e['manifest']==b.audit.sha(root/'manifest.json') and e['sha']==b.audit.sha(root/'pred.npz') and
            e['n']==4572 and not list(root.glob('*.part')) and not list(root.glob('*.incoming')),'Artifact drift')
    for i in (4,12):
        b.check(m['checkpoint'][str(i)]==hist[i-1]['checkpoint']==b.audit.sha(train/('epoch_%02d.pth'%i)),'Wrong phase')
    chk=b.read(ref/'verified.json')
    b.check(m['packing']==chk['checkpoint']==b.audit.sha(ref/'ci33_mass.pth') and
            b.audit.sha(ref/'pred.npz')==chk['prediction'] and m['weights']['original']==hist[-1]['weights'] and
            len(set(m['weights'].values()))==len(arms),'Parent integrity')
    keys=m['keys'];q={'detail.aq','detail.cond.0.bias','detail.cond.0.weight','detail.cond.2.weight'}
    s={'detail.aout',*('detail.path.%d.weight'%i for i in range(4))}
    b.check(not keys['original'] and set(keys['query'])==q and set(keys['scorer'])==s and
            set(keys['both'])==q|s and q|s<set(keys['all']),'Not a path intervention')
    events=[json.loads(x) for x in (root/'events.jsonl').read_bytes().splitlines()]
    b.check([(v['event'],v.get('n')) for v in events]==[('init',None)]+[('rgb',n) for n in [5,*range(500,4572,500),4572]]+
            [('complete',None)] and events[0]['weights']==m['weights'] and events[-1]['sha']==e['sha'],'Partial RGB pass')
    manifest,y,g,names,*_=check_inputs(data,train);tau=np.asarray(manifest['tau']);cut=b.dec.logit(tau)
    _,par=source(data);mu,w=[np.asarray(par['bipolar'][k])[13:,1::2] for k in ('mean','coef')]
    z={};changes={};errors={};idx=b.dec.PI[13:]-13
    with np.load(root/'pred.npz',allow_pickle=False) as a,np.load(ref/'pred.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(names,a['names']);np.testing.assert_array_equal(names,d['names'])
        b.check(set(a.files)=={'names','original_moments','all_moments'}|{k+'_'+j for k in arms for j in ('changed','views')},'Schema')
        for k in arms:
            spec=m['specs'][k];np.testing.assert_array_equal(spec['tau'],tau)
            b.check(all(spec[j]==m['specs']['original'][j] for j in spec if j!='edges' or k!='all'),'Spec mismatch')
            v=a[k+'_views'];u=a[k+'_changed'];mom=a[('all' if k=='all' else 'original')+'_moments']
            b.check(v.shape==(4572,2,25) and np.isfinite(v).all() and u.shape==(4572,2,4) and u.max()<=96 and
                    u.dtype==np.uint8 and mom.shape==(4572,2,12,2) and np.isfinite(mom).all(),'Bad arrays')
            if k!='all':np.testing.assert_array_equal(v[:,:,4:],a['original_views'][:,:,4:])
            if k in ('original','scorer'):b.check(not u.any(),'Changed query')
            if k=='both':np.testing.assert_array_equal(u,a['query_changed'])
            changes[k]=(.75*u[:,0]+.25*u[:,1,[0,1,3,2]]).mean(0).tolist()
            delta=((.75*mom[:,0]+.25*mom[:,1][:,idx]-mu)*w).sum(2).clip(-1.5,1.5)
            rows,errors[k]=readout(v,spec,delta);z[k]=rows['conserved']
            np.testing.assert_array_equal(z[k][:,:4],rows['live'][:,:4])
        np.testing.assert_array_equal(z['original']>=cut,d['bits'])
        np.testing.assert_allclose(z['original'],d['z'],atol=2.e-12,rtol=0)
    old=z['original']>=cut;truth=y.astype(int);base=old&y
    report=b.score(z['original'],z,y,g,tau,4000)
    for k,t in z.items():
        score=report['scores'][k];pred=t>=cut
        hits=(b.fixed_volume(t,old)&y).astype(int)-base.astype(int)
        score['each']=hits.sum(0).tolist();score['prefix']=sign_test(hits[:,:4].sum(1),g)
        score['ap']=[float(np.mean([b.ap(truth[:,j].astype(bool),t[:,j]) for j in block]))
                     for block in (range(4),range(4,25))]
        b.check(score['f1']==b.count(y,pred) and score['equal_tp']==[int(hits[:,:4].sum()),int(hits[:,4:].sum())],'Metric')
        print(k,score['f1'],score['equal_tp'],score['corrected'],score['harmed'],score['prefix'])
    q=report['scores']['query']['f1']
    report.update(arms=arms,primary='query',n=len(y),prefixes=len(set(g)),bits=int(y.size),baseline_mismatches=0,
                  changed=changes,conservation_error=errors,target_met=q[0]>=.76 and q[2]>=.4849884497108696,
                  retained=q[2]>=.5004191053925782,independent_test=False,source=e['sha'],verifier=b.audit.sha(Path(__file__)),
                  scope='Repeated development evaluation. Phase means reconstructed from stored float32 means; no label tuning.')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();b.audit.save(args.root/'verified.json',verify(args.data,args.root))

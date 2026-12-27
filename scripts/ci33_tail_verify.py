"""Recount same-device corrections, stable mistakes and equal-volume contrasts without fitting."""
import argparse
from pathlib import Path
import json
import random
import numpy as np
from ci33_full_verify import RUN, ID, FLOOR, TARGET, read, count, axis, dec, audit, digest, check
from ci33_verify import score
from ci33_parity_verify import paired_p, compare
from ci33_reflection import views, ledger


KEYS=['original','shared','generic','random','sham','role']


def verify(data,root):
    m=read(root/'manifest.json');e=read(root/'COMPLETE.json');src=data/RUN
    p=read(src/'manifest.json');base=read(src/'COMPLETE.json');spec=read(src/'decoder.json')
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}),'Run identity')
    check(m['parent']==ID==base['identity']==p['identity'] and m['weights']==base['best']['weights'] and
        m['tau']==p['tau']==spec['tau'] and m['mirror']==spec['mirror']==.25 and m['models']==1 and
        (m['base_train'],m['gradient_rows'],m['calibration_rows'],m['development'],e['n'])==(16082,1920,1312,4572,4572)
        and not (m['fresh'] or m['feature_cache'] or m['independent_test'] or e['independent_test']) and
        m['grid']==[.005,.015,.04] and m['primary']=='role' and set(e['scores'])==set(KEYS),'Protocol drift')
    check(all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==h for k,h in m['code'].items()),'Source drift')
    check(not list(root.glob('*.part')) and set(e['files'])=={'sketch.pth','role.pth','directions.json','train_choice.json',
        'select_partial.npz','eval_partial.npz','pred.npz'} and all(audit.sha(root/k)==h for k,h in e['files'].items()),'Artifacts')
    scan=read(data/'ci27_scan01/data.json');check(audit.sha(data/'ci27_scan01/data.json')==p['scan'],'Source scan')
    def prefix(x):return Path(x).stem.split('_')[0]
    def stable(x):return __import__('hashlib').sha256(('ci27-v1:'+x).encode()).hexdigest()
    train=scan['names'];groups=[prefix(x) for x in train];assert len(set(scan['hashes']))==len(train)==16082
    keys=sorted(set(groups),key=stable);outer=set(keys[:round(len(keys)*.2)])
    keys=sorted(set(keys)-outer,key=lambda x: stable('cal:'+x));cal=set(keys[:round(len(keys)*.1)])
    ids=[i for i,g in enumerate(groups) if g not in cal and g not in outer];random.Random(901842).shuffle(ids)
    cal_ids=[i for i,g in enumerate(groups) if g in cal];check(len(ids)==11646 and len(cal_ids)==1312 and
           digest(ids[:1920])==m['gradient_order'] and digest(cal_ids)==m['size_order'],'Training provenance')
    info=read(root/'directions.json');choice=read(root/'train_choice.json')
    check(all(abs(info['norm'][k]-1)<1.e-6 for k in KEYS[2:]) and info['fit_order']==m['gradient_order'] and
          info['sketch']==e['files']['sketch.pth'] and info['fit_n']==1920,'Energy or sketch')
    train_y={}
    for arm in ('oof0','oof1','oof2','oof3','outer'):
        path=data/'ci28_scores01'/(arm+'.npz')
        check(audit.sha(path)==read(path.parent/'COMPLETE.json')['files'][arm],'Training label reference')
        with np.load(path,allow_pickle=False) as f:train_y.update(zip(f['names'],f['y'].astype(float)))
    check(len(train_y)==16082 and digest([train_y[k].tolist() for k in train])==scan['labels'],'Training labels')
    def unpack(x):
        check(x.shape[1:]==(2,25) and np.isfinite(x).all(),'Views')
        return axis.read(x[:,0],x[:,1],spec)
    with np.load(root/'select_partial.npz',allow_pickle=False) as a:
        check(str(a['identity'])==m['identity'] and a['names'].tolist()==[train[i] for i in cal_ids],'Selection membership')
        truth=np.array([train_y[n] for n in a['names']]);risk=[]
        for k in ['original','level0','level1','level2']:
            loss=np.logaddexp(0.,np.where(truth.astype(bool),-unpack(a[k]),unpack(a[k])))
            risk.append([loss[:,:4].mean(),loss[:,4:].mean()]);np.testing.assert_allclose(risk[-1],choice['risk'][k],rtol=0,atol=1.e-12)
        relative=(np.array(risk[1:])/risk[0]).mean(1)
        check(choice['relative']==m['grid'][relative.argmin()] and choice['nonzero_probe_only']==bool(relative.min()>=1.),'Choice inconsistency')
    history=[json.loads(v) for v in (root/'events.jsonl').read_bytes().splitlines()];history=[r for r in history if r['event']!='stdout_lost']
    check(history[0]['identity']==e['identity'] and history[-1]['event']=='complete' and history[-1]['sha']==e['files']['pred.npz'] and
        history[-1]['scores']==e['scores'] and any(r['event']=='sketch' and r['n']==1920 for r in history) and
        any(r['event']=='select' and r['n']==1312 for r in history) and any(r['event']=='eval' and r['n']==4572 for r in history),'Timeline')
    prior=src/'epoch_12.npz';check(audit.sha(prior)==base['best']['pred'],'Original prediction file')
    with np.load(prior,allow_pickle=False) as old, np.load(root/'pred.npz',allow_pickle=False) as f, np.load(root/'eval_partial.npz',allow_pickle=False) as partial:
        for k in ('names','tau','y'):np.testing.assert_array_equal(f[k],old[k])
        check(str(partial['identity'])==e['lock'] and len(f['names'])==4572 and f['y'].dtype==bool,'Evaluation order')
        for k in ['names',*KEYS]:np.testing.assert_array_equal(f[k],partial[k])
        y=f['y'];tau=f['tau'];cut=dec.logit(tau);g=np.array([prefix(v) for v in f['names']]);pred={k:unpack(f[k]) for k in KEYS}
        ref=pred['original'];orig=unpack(np.stack((old['z'],old['flip']),1));np.testing.assert_array_equal(old['pred'],orig>=cut)
        native,mirror,_,_=views(f['original'][:,0],f['original'][:,1],spec);split=(native>=cut)!=(mirror>=cut)
        check(count(y,orig>=cut)==base['scores'] and all(count(y,v>=cut)==e['scores'][k] for k,v in pred.items()),'Independent count')
    result=score(ref,pred,y,g,tau,4000);role=pred['role'];controls={}
    for k,v in pred.items():
        result['scores'][k]['strata']=ledger(v,ref,y,cut,split)
        if k!='role':controls[k]=dict(**compare(role,v,y,tau),p=paired_p(y,role>=cut,v>=cut,g))
    r=result['scores']['role'];gates=dict(target=r['f1'][0]>=TARGET and r['f1'][2]>=FLOOR,
        both_higher=all(r['f1'][i]>max(base['scores'][i],e['scores']['original'][i]) for i in [0,2]),
        ordering=r['equal_tp'][0]>0 and r['equal_tp'][1]>=0 and r['delta_ci'][0][0]>0,
        specific=all(controls[k]['delta'][0]>0 and controls[k]['equal_tp'][0]>0 and controls[k]['p']<.05 for k in ('sham','generic','random')),
        train_supported=not choice['nonzero_probe_only'])
    result.update(identity=e['identity'],n=len(y),prefixes=len(set(g)),fresh=False,independent_test=False,controls=controls,
        gates=gates,admit=all(gates.values()),comparison_to_archive=compare(ref,orig,y,tau),directions=info,choice=choice,
        receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)))
    for k,r in result['scores'].items():print(k,r['f1'],r['equal_tp'],r['corrected'],r['harmed'],r['delta_ci'],flush=True)
    print('GATES',gates,'ARCHIVE',result['comparison_to_archive']);return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    a=ap.parse_args();audit.save(a.root/'verified.json',verify(a.data,a.root))

"""Audit the full-image bandwidth change, with unchanged input positions and decision cuts."""
from pathlib import Path
import argparse
import json
import numpy as np

from ci33_ground_verify import load, audit, read, check, digest, dec, axis, count
from ci33_verify import score
from ci33_addr_verify import conditional_ap


ID='84e18c3d1d46657d15340a5d3dc3565ffe4c279f82fdf2bf28986e7b87a9ccf6'


def verify(data,root):
    parent=data/'ci33_ground01';m=read(root/'manifest.json');e=read(root/'COMPLETE.json')
    check(ID==m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}),'Identity')
    check(m['parent']==audit.sha(parent/'COMPLETE.json') and m['spec']==read(parent/'manifest.json')['spec'] and
          m['weight']==read(parent/'manifest.json')['weight'] and m['backbone']==read(data/'ci29_ci33fine01/manifest.json')['frozen'], 'Weight drift')
    check(all(audit.sha(Path(__file__).with_name(k))==v for k,v in m['code'].items()), 'Implementation changed')
    check(not list(root.glob('*.part')) and not list(root.glob('*.incoming')), 'Partial file')
    events=[json.loads(x) for x in (root/'events.jsonl').read_bytes().splitlines()]
    check(events[0]['matched_low'] and events[0]['identity']==events[-1]['identity']==ID and events[-1]['event']=='complete','Replay')
    reports={};groups=set()
    for part,n in [('cal',1312),('outer',3124)]:
        a=load(data,parent,part);y=a['y'];g=a['group'];tau=a['tau'];ref=a['live'];cut=dec.logit(tau)
        path=root/(part+'.npz');rec=e['results'][part]
        check(rec['n']==n==len(y) and audit.sha(path)==rec['sha'] and not groups.intersection(g), 'Split or hash')
        groups.update(g)
        check([b['n'] for b in events if b['event']==part]==[5,*range(250,n,250),n],'Steps')
        with np.load(path,allow_pickle=False) as f:
            np.testing.assert_array_equal(f['names'],a['names']);np.testing.assert_array_equal(y,f['y'])
            candidates={}
            for tag,key in [('native','views'),('static','static'),('native_early','field')]:
                v=f[key];check(v.shape==(n,2,25) and np.isfinite(v).all(),'Output shape')
                candidates[tag]=axis.read(v[:,0],v[:,1],m['spec'])
            np.testing.assert_array_equal(f['views'][:,:,4:],f['static'][:,:,4:])
            shift=f['shift'];check(shift.shape==(n,2,4) and np.all((shift>=0)&(shift<=1)),'Overlap')
            np.testing.assert_allclose(shift*96,np.rint(shift*96),atol=1.e-5)
        candidates['low_early']=a['early'];native=candidates['native']
        check(count(y,ref>=cut)==rec['base'] and count(y,native>=cut)==rec['native'],'F1')
        out=score(ref,candidates,y,g,tau,4000);base=out['baseline'];s=out['scores']['native']
        out['dynamic_change_fraction']=float(shift.mean());out['conditional_ap']={}
        for key,z in dict(low=ref,**candidates).items():
            out['conditional_ap'][key]=conditional_ap(y,z[:,19:25])
        delta=native-ref
        out['class_shift_energy']=[float(np.square(x.mean(0)).sum()/np.square(x).sum()*len(x)) for x in (delta[:,:4],delta[:,4:])]
        out['map_gain']=np.subtract(s['mAP'],base['mAP']).tolist()
        reports[part]=out
        print(part, 'F1',s['f1'],'AP gain',out['map_gain'],'equal',s['equal_tp'],'fixed',s['corrected'],'harm',s['harmed'],
              'decomposition',s['decomposition'],'CI',s['delta_ci'],'conditional', {k:v['mean'] for k,v in out['conditional_ap'].items()})
    outer=reports['outer'];native=outer['scores']['native']
    passed=all(x>y for x,y in zip(native['f1'][::2],outer['baseline']['f1'][::2])) and min(native['equal_tp'])>=0 and reports['cal']['map_gain'][0]>0
    reports.update(passed=bool(passed),identity=ID,verifier=audit.sha(Path(__file__)),receipt=audit.sha(root/'COMPLETE.json'),
                   scope='Frozen pilot, training-side only. No repeated-resolution score fusion, no cutoff fit or retraining.')
    print('pass',passed);audit.save(root/'verified.json',reports)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--data',type=Path,required=True);data=arg.parse_args().data
    verify(data,data/'ci33_band01')

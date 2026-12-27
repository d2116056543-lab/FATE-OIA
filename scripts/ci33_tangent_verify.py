"""Reconstruct constrained readouts, holding each independent head's actions fixed."""
import argparse
import json
from pathlib import Path
import numpy as np
import ci33_tangent as t
from ci33_risk_verify import protocol,PARTS,b,offset


ID='6d5256fb50d25405bc9a0e3295c3849582f764bbf80076e3d0d17d95ec2678e9'


def validate(data,root):
    parent=root.parent/'ci29_ci33risk01';m,e,_=protocol(data,parent)
    f=b.read(root/'manifest.json');s=b.read(root/'COMPLETE.json')
    b.check(ID==s['identity']==f['identity']==b.digest({k:v for k,v in f.items() if k!='identity'}) and
            f['plan']==t.PLAN and f['public']==m['public'] and f['split']==m['split'] and
            m['identity']==t.PARENT and f['checkpoint']==e['checkpoint']==t.CHECKPOINT and
            t.PRED==e['files']['pred.npz'] and f['trained']=={k:e['trained'][k] for k in t.ARMS} and
            s['n']==11646 and set(s['stats'])==set(t.ARMS) and not list(root.glob('*.part')) and
            not list(root.glob('*.incoming')),'Wrong experiment')
    b.check(all(Path(k).name==k and b.audit.sha(Path(__file__).with_name(k))==v for k,v in f['source'].items()),'Source drift')
    log=[json.loads(a) for a in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in a]
    steps=[30,*range(1500,11646,1500),11646]
    b.check([(u['event'],u.get('n')) for u in log]==[('init',None)]+[('fit',n) for n in steps]+[('complete',11646)] and
            log[0]['identity']==ID and log[-1]['digest']==b.audit.sha(root/'COMPLETE.json'),'Incomplete journal')
    all_names=b.read(data/'ci27_scan01/data.json')['names']
    held=set().union(*(set(b.cond.load(data,k)[4]) for k in PARTS));names=[x for x in all_names if x not in held]
    b.check(len(set(names))==len(names)==11646 and b.digest(names)==s['order'],'Fit order')
    old=tuple(np.asarray(m['pars'][k])[13:,1::2] for k in ('mean','coef'))
    weights={k:{'refit':t.solve(v,False),'tangent':t.solve(v,True)} for k,v in s['stats'].items()}
    for a,c in zip(old,weights['original']['refit']):np.testing.assert_allclose(a,c,atol=3.e-8,rtol=1.e-8)
    return parent,m,e,weights


def evaluate(y,groups,cut,off,rows):
    ref=off>=cut;truth=y[:,13:];base=b.fixed_volume(off,ref);scores={};hit={}
    for key,z in rows.items():
        np.testing.assert_array_equal(z[:,:13],off[:,:13]);pred=z>=cut
        eq=b.fixed_volume(z,ref);q=(eq&y).astype(int)-(base&y).astype(int)
        total=q[:,13:].sum(1);hit[key]=total
        true=(pred&y).sum(0);den=pred.sum(0)+y.sum(0);f1=2*true/np.maximum(den,1)
        metrics=b.count(y,pred);np.testing.assert_allclose(f1[4:].mean(),metrics[2],rtol=0,atol=1.e-14)
        changes=(pred!=ref)[:,13:];fix=int((changes&(pred[:,13:]==truth)).sum())
        scores[key]=dict(f1=metrics,by_class=f1[13:].tolist(),equal=int(total.sum()),each=q[:,13:].sum(0).tolist(),
                         fixes=fix,harms=int(changes.sum())-fix,protected=len(y)*13,
                         bce=float((np.logaddexp(0.,z[:,13:])-truth*z[:,13:]).mean()))
    tests={k:b.sign_test(hit['tangent']-hit[k],groups) for k in t.PLAN['controls']}
    gates={k:tests[k]['tp']>0 and scores['tangent']['f1'][2]>scores[k]['f1'][2] for k in tests}
    if len(y)==3124:gates['prefix']=tests['refit']['p']<.05
    return dict(scores=scores,contrasts=tests,gates=gates)


def verify(data,root):
    parent,m,e,weights=validate(data,root);parts={};gates={}
    with np.load(parent/'pred.npz',allow_pickle=False) as datafile:
        for part in PARTS:
            _,meta,y,g,names=b.cond.load(data,part);cut=b.dec.logit(m['tau']);np.testing.assert_array_equal(m['tau'],meta['tau'])
            np.testing.assert_array_equal(datafile[part+'_names'],names);np.testing.assert_array_equal(datafile[part+'_y'],y)
            parts[part]={}
            for k in t.ARMS:
                prefix=part+'_'+k+'_';v=datafile[prefix+'views'];obs=datafile[prefix+'moments']
                spec=dict(edges=datafile[k+'_edges'],prior=m['prior'],groups=m['groups'],tau=m['tau'],mirror=.25,reflect=b.dec.PI)
                off=b.axis.read(v[:,0],v[:,1],spec);rows={'off':off}
                deltas=dict(transfer=datafile[prefix+'delta'],refit=t.proposed(obs,weights[k]['refit']),
                            tangent=t.proposed(obs,weights[k]['tangent']),shuffled=t.proposed(obs,weights[k]['tangent'],True))
                for label,dx in deltas.items():
                    z=off.copy();z[:,13:]+=offset(v,spec,dx);rows[label]=z
                r=parts[part][k]=evaluate(y,g,cut,off,rows);q=r['scores']
                b.check(q['transfer']['f1']==e['scores'][part][k],'Original deployment mismatch')
                if k=='original':np.testing.assert_array_equal(rows['refit']>=cut,rows['transfer']>=cut)
                print(part,k,[(l,round(v['f1'][2],6),v['equal']) for l,v in q.items()])
            gates[part]=all(parts[part]['direction']['gates'].values())
    return dict(n=3124,cal=1312,identity=ID,independent_test=False,verifier=b.audit.sha(Path(__file__)),
                receipt=b.audit.sha(root/'COMPLETE.json'),parts=parts,gates=gates,eligible=all(gates.values()),
                scope='Fixed trained heads, no combined predictions. Reason-only diagnostic; actions cannot improve.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    a=p.parse_args();b.audit.save(a.root/'verified.json',verify(a.data,a.root))

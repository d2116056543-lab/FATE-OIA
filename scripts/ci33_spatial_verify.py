"""Independent recount from paired views, frozen logit changes and signed decoder."""
from pathlib import Path
import json
import numpy as np
from ci33_null_verify import PARENT, WEIGHT, check, digest, read, archive, score, audit, dec, axis, cond, grammar, population

ARMS=['address','owner','sham','scramble','condition','other','edge','edge_sham']


def verify(data,root):
    m,e=[read(root/k) for k in ('manifest.json','COMPLETE.json')]
    _,meta,y,g,n=cond.load(data,'outer');tau=np.asarray(meta['tau'])
    ref,_,extra,_=archive(data/'ci29_ci33fine01',y,n,tau)
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and
          e['exact'] and m['parent']==ref['identity']==PARENT and m['weights']==e['weights']==WEIGHT and
          m['public']==ref['frozen'] and m['split']==ref['split'] and m['seed']==ref['seed']==282113,'Parent')
    check(e['fit']==11646 and e['n']==len(y)==3124 and len(set(g))==1941 and m['arms']==ARMS and
          m['plan']['primary']=='condition' and m['plan']['seed']==381713 and not m['plan']['uses_test'] and
          not m['plan']['feature_cache'] and m['plan']['rms']==.35 and m['plan']['kernel']==3,'Protocol')
    check(all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()) and
          {'ci33_spatial.py','ci33_spatial_trial.py','ci33_null_exact.py'}<=m['source'].keys(),'Source')
    check(audit.sha(root/'probe.pth')==e['checkpoint'] and audit.sha(root/'pred.npz')==e['files']['pred.npz'],'SHA')
    log=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    log=[r for r in log if r['event']!='stdout_lost']
    expected=[('init',None)]+[('fit',v) for v in [30,*range(1500,11646,1500),11646]]+[('frozen',11646)]
    expected+=[('outer',v) for v in [30,1500,3000,3124]]+[('complete',None)]
    check([(r['event'],r.get('n')) for r in log]==expected and log[0]['identity']==m['identity'] and
          log[-1]['scores']==e['scores'] and log[-1]['digest']==e['files']['pred.npz'],'Ledger')
    frozen=next(r for r in log if r['event']=='frozen');check(frozen['params']==e['checkpoint'],'Probe')
    spec=dict(mirror=.25,reflect=dec.PI.tolist(),prior=extra['prior'].tolist(),edges=extra['edges'].tolist(),
              tau=tau.tolist(),groups=grammar(population(data,'outer'))[:2]);check(spec==m['spec'],'Readout')
    rows={}
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,v in [('names',n),('tau',tau),('y',y)]:np.testing.assert_array_equal(d[k],v)
        views=d['views'];j=d['donor']
        for i,k in enumerate(('paired_native','paired_flip')):np.testing.assert_array_equal(views[:,i],extra[k])
        check(j.shape==(len(n),4) and j.min()>=0 and j.max()<len(n) and d['valid'].all() and
              (j//30==np.arange(len(y))[:,None]//30).all() and (g[j]!=g[:,None]).all(),'Donor')
        z=axis.read(views[:,0],views[:,1],spec)
        for arm in ARMS:
            delta=d[arm];check(delta.shape==j.shape and np.isfinite(delta).all(),'Changes')
            rows[arm]=z.copy();rows[arm][:,:4]+=delta
    r=score(z,rows,y,g,tau,4000);base=r['baseline']['f1'];s=r['scores']
    check(base==read(data/'ci29_ci33fine01/joint_replay.json')['f1'],'Reference')
    for k,t in dict(s,baseline=r['baseline']).items():
        check(t['f1'][2:]==base[2:] and all(t[f]==e['scores'][k][f] for f in ('f1','equal_tp','corrected','harmed')),'Metrics')
    def better(k):return s[k]['f1'][0]>=base[0]+.0005 and s[k]['equal_tp'][0]>=5
    r['gates']=dict(address=better('address'),condition=better('condition') and frozen['valid_donors']==11646 and
        all(s['condition']['f1'][0]>s[k]['f1'][0] and s['condition']['equal_tp'][0]>s[k]['equal_tp'][0]
            for k in ('scramble','other')),allow_full_training=False)
    r.update(n=len(n),identity=m['identity'],independent_test=False,verifier=audit.sha(Path(__file__)),
             receipt=audit.sha(root/'COMPLETE.json'),valid_fit_donors=frozen['valid_donors'])
    return r

"""Recount frozen sparse/dense/variable-budget predictions; never choose a test threshold."""
import json
from pathlib import Path
import numpy as np
from ci33_align_verify import read,digest,check,archive,axis,dec,audit,cond,count,score,slices
from ci33_null_verify import PARENT,WEIGHT

ARMS=['full','tail','cap','cap_random','owned','sham','near','elastic','reverse']


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);cut=dec.logit(tau)
    ref,_,extra,_=archive(data/'ci29_ci33fine01',y,n,tau)
    base=read(data/'ci29_ci33fine01'/'joint_replay.json');m,e=[read(root/k) for k in ('manifest.json','COMPLETE.json')]
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and
          e['exact'] and m['parent']==ref['identity']==PARENT and m['weights']==e['weights']==WEIGHT and
          m['public']==ref['frozen'] and m['split']==ref['split'] and m['seed']==ref['seed']==282113 and
          m['arms']==ARMS and e['n']==len(y)==3124 and len(set(g))==1941,'Trial identity')
    check(m['spec']==base['spec'] and not any(m['plan'][k] for k in ['train','uses_test','cache']) and
          [m['plan'][k] for k in ['budget','predicate','quota','exchange','total']]==[96,48,3,24,384],'Protocol')
    check(e['checkpoint']==read(data/'ci29_ci33fine01'/'COMPLETE.json')['checkpoint'] and
          e['files']=={'pred.npz':audit.sha(root/'pred.npz')} and not list(root.glob('*.part')) and
          {'ci33_boundary.py','ci33_boundary_trial.py','ci33_increment.py','ci33_witness.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Artifacts')
    log=[json.loads(r) for r in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in r]
    check(log[0]['identity']==e['identity'] and log[-1]['event']=='complete' and log[-1]['scores']==e['scores'] and
          log[-1]['digest']==e['files']['pred.npz'] and [z['n'] for z in log if z['event']=='eval']==[30,900,1800,2700,3124],
          'Coverage')
    rows={}
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,v in [('y',y),('names',n),('tau',tau)]:np.testing.assert_array_equal(d[k],v)
        views=d['views'];stats=d['meta'].astype(float)
        for i,k in enumerate(('paired_native','paired_flip')):np.testing.assert_array_equal(views[:,i],extra[k])
        check(stats.shape==(3124,2,4,9) and np.isfinite(stats).all() and (stats>=0).all() and
              (stats[:,:,:,[0,2]]<=1.000002).all() and (stats[...,1]<=stats[...,3]).all() and
              (stats[...,3]<=96).all() and (stats[...,5:7]<=24).all(),'Invalid geometry')
        check(np.all(np.sort(stats[...,7:],axis=2)==np.array([48,80,112,144])[:,None]) and
              np.all(stats[...,7]+stats[...,8]==192),'Changing the total read budget')
        for k in ['original',*ARMS]:
            v=views.copy()
            if k!='original':
                check(d[k].shape==(len(y),2,4) and np.isfinite(d[k]).all(),'Missing predictions')
                v[:,:,:4]=d[k]
            rows[k]=axis.read(v[:,0],v[:,1],base['spec'])
    z=rows.pop('original');check(count(y,z>=cut)==base['f1'],'Parent drift')
    result=score(z,rows,y,g,tau,4000);r=result['scores']
    for k,v in dict(r,original=result['baseline']).items():
        check(all(v[j]==e['scores'][k][j] for j in ('f1','corrected','harmed','equal_tp')),'Recount '+k)
    geo=.75*stats[:,0]+.25*stats[:,1,[0,1,3,2]]
    wrong=(z[:,:4]>=cut[:4])!=y[:,:4]
    def bce(t):return np.logaddexp(0.,np.where(y[:,:4],-t[:,:4],t[:,:4]))
    better=bce(z)-bce(rows['full'])>.05
    names=['discarded','cells80','max_cell','covered_cells','cap_replaced','owner_near_diff','owner_sham_diff','elastic','reverse']
    geometry={key:geo[:,:,i].mean(0).tolist() for i,key in enumerate(names)}
    geometry.update(wrong=wrong.sum(0).tolist(),helped=(wrong&better).sum(0).tolist(),
                    helped_rate=float((wrong&better).sum()/wrong.sum()),peak_over_point2=(stats[...,2]>.2).mean((0,1)).tolist())
    contrasts={};gates={}
    for k,others in [('owned',['near','sham']),('cap',['cap_random']),('elastic',['reverse'])]:
        contrasts[k]={}
        for j in others:
            c=audit.evaluate(y,rows[k]>=cut,dec.sigmoid(rows[k]),rows[j]>=cut)
            contrasts[k][j]=dict(tp=c['equal_tp'],delta=(c['f1'][0]-r[j]['f1'][0]))
        gates[k]=bool(r[k]['f1'][0]-base['f1'][0]>=.0005 and r[k]['equal_tp'][0]>=5 and r[k]['f1'][2]>=.5045
                      and all(v['tp'][0]>0 and v['delta']>0 for v in contrasts[k].values()))
    gates['dense_stop']=bool(geo[...,0].mean()<.15 and geometry['helped_rate']<.1 and
                            r['full']['equal_tp'][0]<=-15 and geo[...,3].mean()>45 and r['cap']['equal_tp'][0]<=0)
    result.update(n=len(n),groups=len(set(g)),identity=m['identity'],independent_test=False,receipt=audit.sha(root/'COMPLETE.json'),
        verifier=audit.sha(Path(__file__)),geometry=geometry,gates=gates,contrasts=contrasts,
        slices={k:slices(z,v,y,tau) for k,v in rows.items()})
    return result

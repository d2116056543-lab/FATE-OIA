"""Disjoint linear-probe transfer, frozen routing and complete observable readout checks."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_ground_verify import audit, read, digest, check, cond, axis, dec, ap, auc, paired, predict
from ci33_moments import population
from ci33_verify import score
from ci33_dpr_verify import error_ledger

NAMES = ['standard','reported','flat','product','joint','product_obs','joint_obs']
SWAP = [3,4,5,0,1,2,9,10,11,6,7,8]


def validate(data,root):
    m, e = [read(root/f) for f in ['manifest.json','COMPLETE.json']]
    parent = data/'ci29_ci33fine01'; h = read(parent/'manifest.json')
    check(e['identity'] == m['identity'] == digest({k:v for k,v in m.items() if k!='identity'}) and
          m['parent'] == h['identity'] and e['exact'] and e['n'] == 3124 and e['steps'] == 389, 'Identity')
    check(m['weight'] == read(parent/'COMPLETE.json')['trained']['paired'] and m['public'] == h['frozen'] and
          m['split'] == h['split'] and m['spec'] == read(parent/'joint_replay.json')['spec'], 'Pilot drift')
    check(m['plan'] == dict(arms=NAMES[:5], seed=310728, batch=30, steps=389, lr=.003, wd=.01,
          use_action_targets=False, cache=False, test=False, mirror=.25, frozen=True,
          primary='joint',sup_ap=.01,silent_auc=.005,shared_gate='one per role, both sides'), 'Protocol')
    check({'ci33_zero.py','ci33_zero_trial.py','ci33_increment.py'}<=set(m['source']) and
          all(Path(k).name==k and audit.sha(Path(__file__).with_name(k))==v for k,v in m['source'].items()),'Source')
    check(not list(root.glob('*.part')) and not list(root.glob('*.incoming')) and
          audit.sha(root/'pred.npz')==e['files']['pred.npz'] and audit.sha(root/'last.pth')==e['checkpoint'],'Artifacts')
    logs=[json.loads(line) for line in (root/'events.jsonl').read_bytes().splitlines() if b'stdout_lost' not in line]
    check(logs[0]['identity']==logs[-1]['identity']==m['identity'] and logs[-1]['event']=='complete' and
          logs[-1]['sha']==e['files']['pred.npz'],'Receipt')
    steps=[v for v in logs if v['event']=='fit']
    check([q['step'] for q in steps]==[1,*range(50,389,50),389] and
          all(v['n']==min(v['step']*30,11646) and len(v['loss'])==5 and np.isfinite(v['loss']).all() for v in steps),'Coverage')
    check([q['n'] for q in logs if q['event']=='cal']==[30,900,1312] and
          [q['n'] for q in logs if q['event']=='outer']==[30,900,1800,2700,3124],'Evaluation')
    fit=population(data,'outer').astype(int)
    for item,(a,b) in zip(m['inventory'],[(4,7),(7,13),(13,16),(16,19),(19,22),(22,25)]):
        x=fit[:,a:b];n=x.sum(1)
        check(item==dict(start=a,end=b,counts=[(n==0).sum(),(n==1).sum(),(n>=2).sum()],pairs=(x.T@x).tolist()),'Group counts')
    check(len(m['inventory'])==6,'Missing group')
    return m


def collect(data, root, m, part):
    _,meta,y,g,names=cond.load(data,part);tau=np.asarray(meta['tau']);spec=m['spec']
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        native=d[part+'_names'];lookup={k:i for i,k in enumerate(native)};idx=[lookup[k] for k in names]
        check(len(lookup)==len(native)==len(names),'Membership')
        np.testing.assert_array_equal(d[part+'_y'][idx],y)
        views,probes,acts,changed=[d[part+'_'+k][idx] for k in ('views','probes','acts','changed')]
    n=len(y)
    check(views.shape==(n,2,25) and probes.shape==(n,2,7,12) and acts.shape==changed.shape==(n,2,8,2) and
          changed.dtype==np.uint8 and int(changed.max())<=96 and all(np.isfinite(t).all() for t in (views,probes,acts))
          and np.all((probes>=0)&(probes<=1)) and (probes[:,:,5:]<=probes[:,:,3:5]).all(),'Shapes or probabilities')
    if part=='outer':
        with np.load(data/'ci29_ci33fine01/pred.npz',allow_pickle=False) as d:
            for j,k in enumerate(['paired_native','paired_flip']):np.testing.assert_array_equal(views[:,j],d[k])
    np.testing.assert_array_equal(tau,spec['tau']);check(np.array_equal(dec.PI[13:]-13,SWAP),'Reflection')
    z=axis.read(views[:,0],views[:,1],spec)
    def mixing(x):return .75*x[:,0]+.25*x[:,1][:,:,SWAP]
    p=mixing(probes.astype(float))
    table={key:p[:,j] for j,key in enumerate(NAMES)}
    table['raw']=mixing(dec.sigmoid(views[:,:,None,13:].astype(float)))[:,0]
    return dict(y=y,g=g,z=z,probs=table,tau=tau,views=views,action=acts,changed=changed)


def features(a):
    b=a['z'][:,2:4];base=np.stack((b,np.broadcast_to([0.,1.],b.shape)),2)
    ret={'base':base};p=a['probs']
    def side(v):return np.stack((v[:,:6].reshape(-1,2,3),v[:,6:].reshape(-1,2,3)),2).reshape(-1,2,6)
    for k in [*NAMES,'raw','wrong']:
        v=side(p['joint'])[:,::-1] if k=='wrong' else side(p[k])
        ret[k]=np.concatenate([base,v],2)
        ret['adjusted_'+k]=np.concatenate([base,side(p['raw']),v],2)
    ret['adjusted_base']=ret['raw']
    return ret


def signal(cal,outer):
    check(not set(cal['g'])&set(outer['g']),'Prefix contamination')
    a=features(cal);b=features(outer);y=outer['y'];g=outer['g'].repeat(2)
    target=np.concatenate([t['y'][:,2:4].ravel() for t in [cal,outer]])
    tr=np.arange(len(target))<2*len(cal['y']);ev=~tr;truth=target[ev]
    silent=~y[:,13:].reshape(-1,2,2,3).any((1,3)).ravel()
    check(silent.sum()==2903 and truth[silent].sum()==1452,'Wrong unreported slice')
    predictions={}
    for k in a:
        x=np.concatenate([a[k],b[k]]).reshape(len(target),-1)
        predictions[k]=predict(x,target,tr,ev)
    result={}
    for label,mask in [('all',np.ones(len(truth),bool)),('silent',silent),('reported',~silent)]:
        metrics={k:auc(truth[mask],v[mask]) for k,v in predictions.items()}
        result[label]=dict(n=int(mask.sum()),auc=metrics,delta_vs_standard={k:metrics[k]-metrics['standard'] for k in NAMES},
                           adjusted_vs_standard={k:metrics['adjusted_'+k]-metrics['adjusted_standard'] for k in NAMES})
    result['silent']['paired']={}
    for c in ('standard','wrong','flat','product'):
        result['silent']['paired'][c]=paired(truth[silent],g[silent],predictions['joint'][silent],predictions[c][silent])
    return result


def verify(data,root):
    m=validate(data,root);cal,outer=[collect(data,root,m,k) for k in ('cal','outer')]
    y=outer['y'];z=outer['z'];tau=outer['tau'];spec=m['spec'];p=outer['probs'];cut=dec.logit(tau)
    signals=signal(cal,outer); support={};acts={};changes={}
    for k,v in p.items():
        aps=[ap(y[:,13+j],v[:,j]) for j in range(12)]
        support[k]=dict(ap=aps,mean=float(np.mean(aps[:6])),restriction=float(np.mean(aps[6:])),
                        observed_brier=float(np.mean((v-y[:,13:])**2)))
    for j,k in enumerate([*NAMES,'wrong']):
        u=outer['views'].copy();u[:,:,2:4]=outer['action'][:,:,j]
        changes[k]=float(outer['changed'][:,:,j].mean())
        acts[k]=axis.read(u[:,0],u[:,1],spec)
        if k in ('joint','product','standard','flat'):
            q=p[k+'_obs' if k in ('joint','product') else k]
            # Recover view-level probabilities, never replace the 75:25 mix by a mean logit.
            with np.load(root/'pred.npz',allow_pickle=False) as d:
                np.testing.assert_array_equal(d['outer_names'],cond.load(data,'outer')[4])
                idx=NAMES.index(k+'_obs' if k in ('joint','product') else k)
                r=d['outer_probes'][:,:,idx].astype(float).clip(1e-8,1.-1e-8)
            np.testing.assert_allclose(.75*r[:,0]+.25*r[:,1,SWAP],q,atol=2e-8)
            v=u.astype(float);v[:,:,13:]=dec.logit(r);acts[k+'_full']=axis.read(v[:,0],v[:,1],spec)
    s=score(z,acts,y,outer['g'],tau,2000)['scores'];detail={}
    for k,v in s.items():
        detail[k]={key:v[key] for key in ['f1','corrected','harmed','equal_tp','delta_ci']}
        detail[k]['rank']=v['decomposition']['rank'];detail[k]['rate']=v['decomposition']['rate']
        detail[k]['ledger']=error_ledger(y,z,acts[k],cut)
    gains={k:v['mean']-support['standard']['mean'] for k,v in support.items()}
    signal_gate=any(gains[k]>=.01 or signals['silent']['delta_vs_standard'][k]>=.005 for k in ['joint','reported'])
    joint_gate=gains['joint']>=.01 and gains['joint_obs']>0 and signals['silent']['delta_vs_standard']['joint']>=.005
    return dict(identity=m['identity'],inventory=m['inventory'],receipt=audit.sha(root/'COMPLETE.json'),signal=signals,
                support=support,support_gain=gains,changed_cells=changes,routing=detail,any_signal=bool(signal_gate),
                joint_signal=bool(joint_gate),verifier=audit.sha(Path(__file__)),n=len(y),independent_test=False,
                scope='One-pass probes on a frozen four-epoch head. No action supervision of probes. Conditional AUC '
                      'uses a separate calibration-only diagnostic. Neither verified physical absence nor human propensity.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True)
    args=parser.parse_args();root=args.data/'ci29_ci33zero01';r=verify(args.data,root)
    audit.save(root/'verified.json',r);print('Gates',r['any_signal'],r['joint_signal'])
    for k,v in r['support'].items():print(k,v['mean'],v['restriction'],r['signal']['silent']['auc'][k])
    for k,v in r['routing'].items():print(k,v['f1'][::2],v['equal_tp'])

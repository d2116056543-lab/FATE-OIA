"""Independent checks of the 16,082-image run. No fitting or test-time label inputs."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis
import ci33_conditional as cond
from ci33_moments import grammar, population
from ci33_pair_audit import compare
from ci33_strata import same_side
from ci33_transport import coverage, subsets
from ci33_verify import score, decompose
from ci33_order import ceiling

FLOOR = .4849884497108696
TARGET = .76
RUN = 'ci29_ci33full01'
ID = '9990edad90ed005e2117af887d396da4607794bcce1eb64b73e8e33f4cffc429'
check = audit.require


def read(path):
    return json.loads(path.read_bytes())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def check_inputs(data, root):
    m = read(root/'manifest.json')
    check(m['identity'] == ID == digest({k:v for k,v in m.items() if k != 'identity'}), 'Wrong training run')
    for fn, expected in m['scripts'].items():
        check(audit.sha(Path(__file__).parent/fn) == expected, 'Snapshot mismatch: '+fn)
    check(m['models'] == 1 and m['views'] == 2 and m['fit'] == 16082 and m['development'] == 4572
          and not m['feature_cache'] and not m['independent_test'] and m['task_init'] == 'fresh', 'Protocol')
    x, meta, y, g, names = cond.load(data, 'development')
    check(meta['tau'] == m['tau'] and digest(names.tolist()) == m['test_names'], 'Threshold or test order')
    seen = coverage(data, names, g)
    train = read(data/'ci27_scan01/data.json')['names']
    check(len(set(train)) == 16082 and digest(train) == m['training_names'], 'Training order')
    labels = population(data, 'development')
    lookup = []
    for tag in ['oof0','oof1','oof2','oof3','outer']:
        with np.load(data/'ci28_scores01'/(tag+'.npz'), allow_pickle=False) as f:
            lookup.extend(f['names'].tolist())
    order = dict(zip(lookup,range(len(lookup))))
    check(digest(labels[[order[k] for k in train]].tolist()) == m['training_labels'], 'Training targets')
    check(grammar(labels)[:2] == m['groups'], 'Longitudinal prior')
    np.testing.assert_array_equal(((labels.sum(0)+1)/(len(labels)+2)).astype('float32'), m['prior'])
    hist = np.bincount(labels[:,:4]@(1<<np.arange(4)), minlength=16)+1
    np.testing.assert_array_equal(hist/hist.sum(), m['freq'])
    check(m['plan']['mirror'] == .25 and m['plan']['floor'] == FLOOR and m['plan']['target'] == TARGET, 'Selection')
    base = cond.observe(x,meta)['q']
    joint = axis.read(x['z'],x['flip'],axis.export(labels,meta))
    with np.load(data/'ci33_axis_full01/pred.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(names,a['names'])
        np.testing.assert_array_equal(a['pred'],dec.sigmoid(joint)>=m['tau'])
        np.testing.assert_allclose(joint,a['z'],atol=2.e-12,rtol=0)
    return m, y, g, names, seen, base, joint


def count(y,b):
    ans = []
    for part in (slice(4),slice(4,25)):
        tp = np.count_nonzero(y[:,part]&b[:,part],axis=0)
        den = np.count_nonzero(y[:,part],axis=0)+np.count_nonzero(b[:,part],axis=0)
        ans.extend([float(np.mean(2*tp/np.maximum(1,den))),float(2*tp.sum()/den.sum())])
    return ans


def decode(a,m,y,names):
    for k,v in [('names',names),('tau',m['tau']),('y',y)]:
        np.testing.assert_array_equal(a[k],v,err_msg=k)
    check(a['pred'].dtype == bool and a['y'].dtype == bool and a['pred'].shape == (4572,25), 'Invalid bits')
    check(np.array_equal(np.abs(a['edges']).argmax(0),m['owners']), 'Wrong signed edge owners')
    s = dict(edges=a['edges'].tolist(),groups=m['groups'],prior=m['prior'],tau=m['tau'],reflect=dec.PI.tolist(),mirror=.25)
    z = axis.read(a['z'],a['flip'],s)
    before = axis.read(a['z'],a['flip'],s,'off')
    np.testing.assert_array_equal(z>=dec.logit(m['tau']),a['pred'])
    np.testing.assert_array_equal(z[:,np.r_[0:4,13:25]],before[:,np.r_[0:4,13:25]])
    return z, before, s


def choice(s):
    a,_,r,_ = s
    if r >= FLOOR:
        return 1,a,r
    return 0,min(a-TARGET,r-FLOOR),a+r


def epoch_read(path,inputs):
    m,y,g,names,seen,base,joint = inputs
    with np.load(path,allow_pickle=False) as a:
        z, before, s = decode(a,m,y,names)
        raw = dec.signed_readout(a['z'],a['flip'],s['edges'],m['prior'],mode='mirror_only')
        t = dec.logit(m['tau'])
        obs = audit.evaluate(y,z>=t,dec.sigmoid(z),joint>=t)
        check(obs['f1'] == count(y,a['pred']), 'Recount failed')
        prev=audit.evaluate(y,z>=t,dec.sigmoid(z),raw>=t)
        change=decompose(dec.sigmoid(raw),dec.sigmoid(z),y,np.asarray(m['tau']))
        order=decompose(dec.sigmoid(joint),dec.sigmoid(z),y,np.asarray(m['tau']))
        def part(d):return {k:d[k] for k in ('rank','rate')}
        return dict(f1=obs['f1'],without_kl=count(y,before>=t),mirror_only=count(y,raw>=t),
                    rank_bound=float(np.mean([ceiling(z[:,j],y[:,j]) for j in range(4)])),
                    versus_prior=part(order),versus_mirror=part(change),
                    message_corrected=prev['per_label']['corrected'][:4],message_harmed=prev['per_label']['harmed'][:4],
                    message_equal_tp=prev['per_label']['equal_tp'][:4],
                    raw_action=count(y,a['z']>=t)[:2],corrected=obs['corrected'],harmed=obs['harmed'],
                    equal_tp=obs['equal_tp'],ap=obs['mAP'],per_class=obs['per_label'],digest=audit.sha(path))


def timeline(root,inputs,e):
    events = [json.loads(b) for b in (root/'events.jsonl').read_bytes().splitlines()]
    log = [r for r in events if r['event'] not in ('stdout_lost','failed')]
    check(log[0]['event']=='init' and log[0]['identity']==ID and log[-1]['event']=='complete'
          and log[-1]['scores']==e['scores'] and log[-1]['epoch']==e['best']['epoch'], 'Journal boundaries')
    rows = [r for r in log if r['event']=='scores']
    check(len(rows)==len(e['history'])==e['epochs'] and e['steps']==537*len(rows),'Epoch totals')
    best,stale,curve = None,0,[]
    for i,(r,h) in enumerate(zip(rows,e['history']),1):
        order = list(range(16082));random.Random(282113+i).shuffle(order)
        cov = [v for v in log if v['event']=='coverage' and v['epoch']==i]
        check(cov and cov[-1]['n']==16082 and cov[-1]['step']==537*i and cov[-1]['order']==h['order']==digest(order), 'Coverage')
        updates = [v for v in log if v['event']=='update' and v['epoch']==i]
        check({v['n'] for v in updates}=={30,3000,6000,9000,12000,15000,16082} and
              all(v['local']==(i>1) and v['step']==537*(i-1)+(v['n']+29)//30 and np.isfinite(v['objective'])
                  for v in updates) and (i==1 or cov[-1]['min_pairs']>0), 'Update schedule')
        rec = epoch_read(root/('epoch_%02d.npz'%i),inputs)
        check(i==r['epoch']==h['epoch'] and h['n']==16082 and h['pred']==rec['digest'] and
              h['scores']==r['scores']==rec['f1'] and h['without_kl']==r['without_kl']==rec['without_kl'], 'Epoch receipt')
        check(h['pass_target']==r['pass_target']==(h['scores'][0]>=TARGET and h['scores'][2]>=FLOOR), 'Target flag')
        better = i>1 and (not best or choice(rec['f1'])>choice(best['scores']))
        check(stale<5 and r['better']==better, 'Selection path')
        if better:
            best,stale=h,0
        elif i>1:
            stale+=1
        check(stale==r['stale'] and r['best']==(best['epoch'] if best else None), 'Incorrect patience')
        curve.append(rec)
    check(stale==e['stale'] and (len(rows)==12 or stale==5) and len(rows)<=12 and best==e['best'] and
          best['scores']==e['scores'], 'Winner or stopping rule')
    return curve


def weights(path,e,s):
    import torch
    state = torch.load(path,map_location='cpu',weights_only=True)
    best=e['best']; h=hashlib.sha256()
    check(state['epoch']==best['epoch'] and state['identity']==ID and state['spec']==s and state['pred']==best['pred'], 'Checkpoint')
    for k,t in sorted(state['model'].items()):
        h.update(k.encode());h.update(str((t.shape,t.dtype)).encode())
        h.update(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    check(state['weights']==best['weights']==h.hexdigest(),'Weights digest')
    w=state['model']; np.testing.assert_array_equal(w['field.prior'].numpy(),s['prior'])
    np.testing.assert_allclose((w['field.signs']*torch.nn.functional.softplus(w['field.factor'])).numpy(),s['edges'],rtol=1e-6,atol=1e-8)
    return h.hexdigest()


def verify(root,inputs):
    m,y,g,names,seen,base,joint = inputs
    e = read(root/'COMPLETE.json'); key='epoch_%02d'%e['best']['epoch']
    check(e['identity']==ID and e['exact'] and e['n']==4572 and e['bits']==114300 and not e['independent_test'], 'Incomplete')
    check(set(e['files'])=={'decoder.json','gradients.json','preflight.json','replay.npz',key+'.pth',key+'.npz'} and
          all(audit.sha(root/k)==v for k,v in e['files'].items()) and not list(root.glob('*.part')) and
          not list(root.glob('*.incoming')) and e['best']['checkpoint']==e['files'][key+'.pth'], 'Artifact integrity')
    for fn in ('preflight.json','gradients.json'):
        d=read(root/fn)
        check(d['max_error']<1e-5 and all(0<d[k]<float('inf') for k in
              ('action_from_witness','interaction','bridge','action_query','witness_query','contrast_a','contrast_r')), 'Gradient path')
    curve=timeline(root,inputs,e); tau=np.asarray(m['tau'])
    with np.load(root/'replay.npz',allow_pickle=False) as a,np.load(root/(key+'.npz'),allow_pickle=False) as saved:
        for k in saved.files:
            np.testing.assert_array_equal(a[k],saved[k],err_msg='RGB replay: '+k)
        z,off,s=decode(a,m,y,names)
        check(s==read(root/'decoder.json') and e['scores']==count(y,a['pred']), 'Best decoder')
        identity=weights(root/(key+'.pth'),e,s)
        for ix in np.array_split(np.random.default_rng(127).permutation(len(y)),17):
            new=axis.read(a['z'][ix],a['flip'][ix],s)
            np.testing.assert_allclose(new,z[ix],atol=2e-12,rtol=0)
            np.testing.assert_array_equal(new>=dec.logit(tau),a['pred'][ix])
        raw=dec.signed_readout(a['z'],a['flip'],s['edges'],s['prior'],mode='mirror_only')
        controls=dict(no_KL=off,no_action_message=np.c_[raw[:,:4],z[:,4:]],mirror_only=raw)
        for k in ('misroute','pooled','no_cond','no_visual'):
            v=a[k];check(v.shape==(4572,2,25) and np.isfinite(v).all(), 'Invalid intervention')
            controls[k]=axis.read(v[:,0],v[:,1],s)
            if k!='pooled':
                np.testing.assert_array_equal(v[:,:,4:],np.stack((a['z'][:,4:],a['flip'][:,4:]),axis=1))
    refs=dict(baseline=base,prior_upgrade=joint,**controls)
    contrasts={}
    for k,v in refs.items():
        r=score(v,{'run':z},y,g,tau); ref=r['baseline']; candidate=r['scores']['run']
        contrasts[k]=dict(before=ref['f1'],delta=np.subtract(e['scores'],ref['f1']).tolist(),
                          ci=candidate['delta_ci'],corrected=candidate['corrected'],harmed=candidate['harmed'],
                          equal_tp=candidate['equal_tp'],decomposition=candidate['decomposition'],
                          delta_ap=np.subtract(candidate['mAP'],ref['mAP']).tolist(),
                          delta_class=np.subtract(candidate['per_label']['f1'],ref['per_label']['f1']).tolist())
        print(k,np.round(contrasts[k]['delta'],6),candidate['equal_tp'],flush=True)
    rows=dict(refs,run=z); margins={k:v[:,2:4]-dec.logit(tau[2:4]) for k,v in rows.items()}
    report=dict(identity=ID,weights=identity,epoch=e['best']['epoch'],n=len(y),groups=len(set(g)),f1=e['scores'],
                target_pass=e['best']['pass_target'],curve=curve,comparisons=contrasts,independent_test=False,
                near=same_side(y,g,margins['baseline'],margins),subsets=subsets(rows,y,g,tau,seen),
                pairing=compare(y,g,tau,rows),
                interval='4000 paired filename-prefix draws, conditional on selected models, not independent testing',
                verifier=audit.sha(Path(__file__)),receipt=audit.sha(root/'COMPLETE.json'))
    audit.save(root/'verified.json',report)
    print('VERIFIED',key,e['scores'],report['target_pass'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--check-inputs',action='store_true');p.add_argument('--epoch',type=int)
    args=p.parse_args();folder=args.data/RUN;inputs=check_inputs(args.data,folder)
    if args.check_inputs:print('INPUTS_OK',ID)
    elif args.epoch:
        out=epoch_read(folder/('epoch_%02d.npz'%args.epoch),inputs)
        print({k:v for k,v in out.items() if k!='per_class'})
    else:verify(folder,inputs)

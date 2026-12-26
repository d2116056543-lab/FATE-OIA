"""Replay every decision from a local CI30 parent and independently counted XOR ledgers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import ci30_audit as audit
from ci30_audit import require, sha
from ci30_predicate import signed_readout, sigmoid


def decisions(bits, base):
    require(bits.dtype == np.uint8 and bits.shape == (len(base), 4), 'Malformed ledger')
    unpacked = np.unpackbits(bits, axis=1).astype(bool)
    require(not unpacked[:,25:].any(), 'Padding set')
    return unpacked[:,:25] ^ base


def recount(y, before, pred):
    tp=(y & pred).sum(0); fp=(~y & pred).sum(0); fn=(y & ~pred).sum(0)
    den=2*tp + fp + fn
    fix=((before != y) & (pred == y)).sum(0)
    hurt=((before == y) & (pred != y)).sum(0)
    f=2*tp/np.maximum(den,1)
    tasks=(slice(None,4),slice(4,None))
    def totals(a): return [int(a[i].sum()) for i in tasks]
    return dict(f1=[float(v) for i in tasks for v in [f[i].mean(),2*tp[i].sum()/max(1,den[i].sum())]],
                corrected=totals(fix),harmed=totals(hurt),per_label=dict(f1=f.tolist(),tp=tp.tolist(),
                fp=fp.tolist(),fn=fn.tolist(),corrected=fix.tolist(),harmed=hurt.tolist()))


def strata(y,before,after):
    positive=y[:,13:19].reshape(len(y),2,3).any(2)
    negative=y[:,19:25].reshape(len(y),2,3).any(2)
    state=positive.astype(int)+2*negative.astype(int)
    action,old,new=(a[:,2:4] for a in (y,before,after))
    events=dict(total=np.ones_like(action),positive=action,missed=action&~old,false_alarms=~action&old,
                rescued_fn=action&~old&new,removed_fp=~action&old&~new,added_fn=action&old&~new,added_fp=~action&~old&new)
    return {name:{k:int((v & (state==i)).sum()) for k,v in events.items()}
            for i,name in enumerate(('unreported','support_only','restriction_only','both'))}


def longitudinal(y,old,new):
    stop=y[:,1]; ctrl=y[:,11:13].any(1); obstacle=y[:,7:11].any(1)
    before=old[:,1]; after=new[:,1]
    details={}
    for k,mask in {'only_control':stop&ctrl&~obstacle,'only_obstacle':stop&~ctrl&obstacle,
                   'no_report':stop&~ctrl&~obstacle,'both':stop&ctrl&obstacle,
                   'vehicle_without_control':stop&~ctrl&y[:,7],'follow_not_stop':~stop&y[:,4],
                   'forward_not_stop':~stop&y[:,0],'all_stop':stop,'all_not_stop':~stop}.items():
        correct=after==stop; fixed=mask & (before!=after) & correct
        matching=(new[:,7:13] & y[:,7:13]).any(1)
        details[k]=dict(n=int(mask.sum()),errors_before=int(((before!=stop)&mask).sum()),
            errors_after=int(((after!=stop)&mask).sum()),fixed=int(fixed.sum()),
            harmed=int((mask & (before!=after) & ~correct).sum()),
            fixed_with_any_true_stop_reason=int((fixed&matching).sum()),
            originally_forward=int(((before!=stop)&mask&old[:,0]).sum()))
    for i,j in ((1,7),(0,4)):
        joint=(old[:,i]!=y[:,i])&(new[:,i]==y[:,i])
        r=(old[:,j]!=y[:,j])&(new[:,j]==y[:,j])
        details['both_fixed_%d_%d'%(i,j)]=int((joint&r).sum())
    return details


def full_anchor(ref):
    from ci30_verify import unpack_proof
    original=ref.parent/'ci28_splitread01'/'reg_12.npz'
    mirror=ref.parent/'ci29_single_replay01'/'proof.npz'
    require(sha(original)=='9ff02d30e83ef8b7bab62f73591879c419fe0e9a7e36a4fa9a34d1495749e0ca' and
            sha(mirror)=='1048f00ad4d7827f7f49856b09225b3f06471aa92d08ddde3cd18942fb89440f','Changed deployment')
    with np.load(original,allow_pickle=False) as a, np.load(mirror,allow_pickle=False) as b:
        raw={k:a[k] for k in ('names','tau','y','z')}
        raw['flip']=np.c_[a['flip_z'],b['flip_reason']]
        raw['group']=np.array([Path(n).stem.split('_')[0] for n in raw['names']])
        raw['decisions']=unpack_proof(a['names'],b['names_sha'].item(),b['bits'])
    return raw


def scope_checks(root,ref,meta,end,raw,y,before,arms):
    front=np.r_[0,1,4:13]
    keys=['baseline','real','plain','shuffled','no_flow','swap','uniform']
    scopes={}
    for k in keys:
        b=before.copy(); b[:,front]=arms[k][:,front]; scopes[k]=b
    require(np.array_equal(scopes['real'],arms['front_only']),'Scope mismatch')
    table={k:recount(y,before,b) for k,b in scopes.items()}
    intervals=audit.bootstrap(y,[scopes['real']]+[scopes[k] for k in keys if k!='real'],raw['group'],4000)
    for k,ci in zip([k for k in keys if k!='real'],intervals):
        table[k]['real_minus_this_ci']=(-np.asarray(ci)[:,::-1]).tolist()
    report=dict(run=meta['identity'],front=table,diagnostic=True)
    if meta['mode']=='full':
        file=ref.parent/'ci27_scan01'/'data.json'
        plan=json.loads((ref.parent/'ci28_splitread01'/'manifest.json').read_bytes())
        require(sha(file)==plan['scan'],'Bad membership')
        sources={Path(n).stem.split('_')[0] for n in json.loads(file.read_bytes())['names']}
        known=np.array([g in sources for g in raw['group']]);require(known.sum()==3161,'Bad source split')
        for s,mask in [('shared',known),('unseen',~known)]:
            report[s]={k:recount(y[mask],before[mask],arms[k][mask])['f1']
                       for k in ('baseline','real','front_only','plain','shuffled','no_flow')}
    for k,r in table.items():
        print('front',k,np.round(r['f1'],6),r['corrected'],r['harmed'])
    audit.save(root/'scope.json',report)


def verify(root, ref):
    def read(p): return json.loads(p.read_bytes())
    meta, end = [read(root/f) for f in ('manifest.json','COMPLETE.json')]
    parent, anchor = [read(ref/f) for f in ('manifest.json','COMPLETE.json')]
    identity = hashlib.sha256(json.dumps({k:v for k,v in meta.items() if k!='identity'},sort_keys=True).encode()).hexdigest()
    require(identity==end['identity']==meta['identity'] and end['exact'] and meta['single_model'] and
            not meta['independent_test'] and not meta['feature_cache'], 'Bad manifest')
    pilot=meta['mode']=='pilot'
    require(meta['mode']==parent['mode']==anchor['mode'] and anchor['exact'] and
            meta['parent']==parent['parent']==(audit.PILOT if pilot else audit.FINAL) and
            meta['public']==parent['public'] and parent['mirror']==.25,'Wrong parent')
    require(meta['frozen']==parent['head_state'] and meta['primary']=='real','Parent state')
    if pilot and 'edges' not in parent:
        richer=read(ref.parent/'ci29_single_pilot02'/'manifest.json')
        for k in ('parent','public','head_state','tau','prior','mirror'):
            require(richer[k]==parent[k], 'Alternate export mismatch: '+k)
        parent=richer
    for k in ('edges','prior','tau'):
        require(np.array_equal(parent[k],meta[k]), 'Protocol mismatch: '+k)
    require(meta['train_n']==(11646 if pilot else 16082) and end['n']==meta['outer_n']==(3124 if pilot else 4572), 'Membership')
    for k in ('edits.npz','gradients.json'):
        require(sha(root/k)==end['files'][k], 'File mismatch: '+k)
    events=[json.loads(t) for t in (root/'events.jsonl').read_bytes().splitlines()]
    require([(t['epoch'],t['n']) for t in events if t['event']=='coverage']==
            [(e,meta['train_n']) for e in range(1,meta['epochs']+1)], 'Epoch coverage')
    require(end['steps']==meta['epochs']*((meta['train_n']+meta['batch']-1)//meta['batch']) and
            any(t['event']=='complete' and t['proof']==end['files']['edits.npz'] for t in events), 'Incomplete run')
    key='outer' if pilot else 'development'
    file=ref/(key+'.npz')
    if pilot or file.exists():
        require(sha(file)==anchor['files'][file.name], 'Bad parent archive')
        with np.load(file,allow_pickle=False) as f:
            raw={k:f[k] for k in ('names','group','tau','y','z','flip')}
    if not pilot:
        deployed=full_anchor(ref)
        if file.exists():
            for k in ('names','tau','y','z','flip'):
                require(np.array_equal(raw[k],deployed[k]),'Replay differs: '+k)
        raw=deployed
    require(len(set(raw['names']))==len(raw['y'])==end['n'] and all(
        Path(s).stem.split('_')[0]==g for s,g in zip(raw['names'],raw['group'])), 'Reference membership')
    require(np.array_equal(raw['tau'],meta['tau']), 'Threshold drift')
    base=signed_readout(raw['z'],raw['flip'],parent['edges'],parent['prior'])
    before=sigmoid(base)>=raw['tau']; y=raw['y'].astype(bool)
    if not pilot: require(np.array_equal(before,raw['decisions']), 'Deployment decisions differ')
    with np.load(root/'edits.npz',allow_pickle=False) as archive:
        require(set(archive.files)==set(end['scores']), 'Arm mismatch')
        arms={k:decisions(archive[k],before) for k in archive.files}
    require(all(np.array_equal(arms[k],before) for k in ('baseline','off')), 'Nonzero off')
    require(np.array_equal(arms['action_only'],np.c_[arms['real'][:,:4],before[:,4:]]) and
            np.array_equal(arms['reason_only'],np.c_[before[:,:4],arms['real'][:,4:]]), 'Branch interference')
    if meta.get('reader')=='ci32_roles':
        require(meta['ground'] is None and 'shuffled' in arms and 'no_flow' in arms, 'Unmatched reader')
        front=np.r_[0,1,4:13]; side=np.r_[2,3,13:25]
        for k,active,other in [('front_only',front,side),('side_only',side,front)]:
            require(np.array_equal(arms[k][:,active],arms['real'][:,active]) and
                    np.array_equal(arms[k][:,other],before[:,other]),'Axis leak')
        audit.save(root/'longitudinal.json',dict(run=identity,offline_labels_only=True,
                   arms={k:longitudinal(y,before,v) for k,v in arms.items()}))
    report={}
    for k,pred in arms.items():
        if meta.get('reader')!='ci32_roles':
            require(np.array_equal(pred[:,np.r_[0,1,4:19]],before[:,np.r_[0,1,4:19]]), 'Unrelated outputs changed')
        r=recount(y,before,pred); expected=end['scores'][k]
        for f in ('f1','corrected','harmed'):
            np.testing.assert_allclose(r[f],expected[f],atol=1.e-13,rtol=0)
        for f,v in r['per_label'].items():
            np.testing.assert_allclose(v,expected['per_label'][f],atol=1.e-13,rtol=0)
        report[k]=r
        print(k,np.round(r['f1'],6),r['corrected'],r['harmed'])
    audit.save(root/'recount.json',dict(verified=identity,parent=anchor['files'][key+'.npz'],
               n=len(y),groups=len(set(raw['group'])),arms=report,proof=end['files']['edits.npz']))
    audit.save(root/'strata.json',dict(run=identity,offline_labels_only=True,
               arms={k:strata(y,before,v) for k,v in arms.items()}))
    if meta.get('reader')=='ci32_roles': scope_checks(root,ref,meta,end,raw,y,before,arms)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('root','ref'): ap.add_argument('--'+k,type=Path,required=True)
    verify(**vars(ap.parse_args()))

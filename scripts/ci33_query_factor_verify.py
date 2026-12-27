"""Replay of the formal query ablation and its direct and mediated action effects."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_full_verify import check_inputs, RUN, read, check, audit, dec, axis, score, digest
from ci33_jec_verify import explain
from ci33_depth_verify import message
from ci33_mir_cond import test_delta
from ci33_parity_verify import paired_p
from ci33_reflection import fixed_volume


ID='87d0826199e07b47963c915d804ab38fa730f65790b3e9c66126c834fc5d8bee'
ARMS=['live','actions','reasons','constant','without_self','without_peers']


def paths(y, cut, ctrl, live, edges):
    def direct(u):
        return dec.combine(u[:,0],u[:,1])
    a,r = direct(ctrl),message(ctrl,edges)
    b,s = direct(live),message(live,edges)
    t = cut[:4]
    hit = y[:,:4]
    old = (a+r)>=t
    final = (b+s)>=t
    early = (b+r)>=t
    late = (a+s)>=t
    changed = final!=old
    pre = early!=old
    post = late!=old
    result={}
    for k, use in [('early_only',pre & ~post),('late_only',post & ~pre),
                   ('both_suffice',pre & post),('need_both',~pre & ~post)]:
        result[k]=[int((use & changed & (old!=hit)).sum()),int((use & changed & (old==hit)).sum())]
    check(sum(sum(v) for v in result.values())==int(changed.sum()),'Missing path')
    return dict(restore=result, direct_mae=float(abs(b-a).mean()), message_mae=float(abs(s-r).mean()),
                cancellation=int(((pre|post)&~changed).sum()),
                f1=[float(np.mean(2*(hit&q).sum(0)/np.maximum(1,hit.sum(0)+q.sum(0)))) for q in (old,early,late,final)])


def interaction(scores):
    z = {k:np.asarray(v['f1'])[::2] for k,v in scores.items()}
    with_a = z['live']-z['actions']
    without_a = z['reasons']-z['constant']
    with_r = z['live']-z['reasons']
    without_r = z['actions']-z['constant']
    a,r = .5*(with_r+without_r),.5*(with_a+without_a)
    np.testing.assert_allclose(a+r,z['live']-z['constant'],rtol=0.,atol=1.e-12)
    return dict(reasons_if_actions=with_a.tolist(),reasons_alone=without_a.tolist(),
                actions_if_reasons=with_r.tolist(),actions_alone=without_r.tolist(),
                joint_excess=(with_a-without_a).tolist(),action_share=a.tolist(),reason_share=r.tolist())


def verify(data,root):
    ref=data/RUN
    m,y,g,names,*_=check_inputs(data,ref)
    parent=data/'ci33_jec_reference01'
    meta,end=[read(root/f) for f in ('manifest.json','COMPLETE.json')]
    check(ID==meta['identity']==end['identity']==digest({k:v for k,v in meta.items() if k!='identity'}) and
          meta['parent']==m['identity'] and meta['plan']['arms']==ARMS and meta['checkpoint']==audit.sha(ref/'epoch_12.pth')
          and meta['weights']==read(ref/'COMPLETE.json')['best']['weights'] and all(
          audit.sha(Path(__file__).with_name(k))==v for k,v in meta['code'].items()),'Identity')
    check(meta['reference']==audit.sha(parent/'COMPLETE.json') and read(parent/'COMPLETE.json')['sha']==audit.sha(parent/'outputs.npz')
          and end['n']==4572 and end['sha']==audit.sha(root/'outputs.npz') and not list(root.glob('*.part')), 'Receipt')
    events=[json.loads(t) for t in (root/'events.jsonl').read_bytes().splitlines()]
    check(events[0]['identity']==events[-1]['identity']==ID and events[-1]['event']=='complete' and
          [d['n'] for d in events if d['event']=='train']==[5,400,800,1200,1312] and
          [d['n'] for d in events if d['event']=='rgb']==[5,*range(500,4572,500),4572], 'Coverage')
    z, views, addresses, condition = {},{},{},{}
    tau=np.asarray(m['tau'])
    cut=dec.logit(tau)
    with np.load(root/'outputs.npz',allow_pickle=False) as f, np.load(ref/'epoch_12.npz',allow_pickle=False) as a, \
            np.load(parent/'outputs.npz',allow_pickle=False) as src:
        np.testing.assert_array_equal(names,f['names'])
        np.testing.assert_array_equal(a['names'],names)
        np.testing.assert_array_equal(src['live'],f['live'])
        check(f['reference'].shape==(2,25) and (abs(f['reference'])<=1).all(),'Reference')
        spec=dict(prior=m['prior'],tau=m['tau'],groups=m['groups'],reflect=dec.PI.tolist(),mirror=.25,edges=a['edges'].tolist())
        for k in ARMS:
            v=views[k]=f[k].astype(float)
            check(v.shape==(4572,2,25) and np.isfinite(v).all(),'Predictions')
            t=z[k]=axis.read(v[:,0],v[:,1],spec)
            condition[k]=explain(v,y,t,cut)
            np.testing.assert_allclose(t[:,:4],dec.combine(v[:,0],v[:,1])+message(v,spec['edges']),atol=2.e-12,rtol=0.)
            if k=='live':
                np.testing.assert_array_equal(t>=cut,a['pred'])
                continue
            row=addresses[k]={}
            for suffix,num,perm in [('ar',48,dec.SIDE),('aa',96,dec.PI[:4])]:
                u=f[k+'_'+suffix]
                check(u.shape==(4572,2,len(perm)) and u.dtype==np.uint8 and u.max()<=num,'Budget')
                row[suffix]=(.75*u[:,0]+.25*u[:,1,perm]).mean(0).tolist()
    result=score(z['live'],z,y,g,tau,4000)
    check(result['baseline']['f1']==read(ref/'COMPLETE.json')['best']['scores'],'Strong replay')
    deltas={}
    for k in ARMS[1:]:
        d=paths(y,cut,views[k],views['live'],spec['edges'])
        row=result['scores'][k]
        check([sum(a) for a in zip(*d['restore'].values())]==[row['harmed'][0],row['corrected'][0]],'Repair mismatch')
        d['restore_equal_tp']=test_delta(y,z['live'],z['live']>=cut,z[k],g)
        d['fixed_p']=paired_p(y,z['live']>=cut,z[k]>=cut,g)
        d['quota_per_label']=(((z['live']>=cut)&y).astype(int)-(fixed_volume(z[k],z['live']>=cut)&y).astype(int)).sum(0).tolist()
        deltas[k]=d
        print(k,np.round(row['f1'][::2],7),row['equal_tp'],row['corrected'],row['harmed'],d['restore'])
    result.update(identity=ID,receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)),
                  n=len(y),groups=len(set(g)),conditioning=interaction(result['scores']),addresses=addresses,
                  conditional=condition,restore=deltas,bit_mismatch=0,
                  scope='Frozen development-selected full head. No fitting or ablation selection. Feature means from '
                        'training data only. Scores and quota changes are intervention minus live. Restore counts are '
                        'live minus intervention. Hybrid paths are diagnostics, not a new model. No scene-level causal claim.')
    print('Formal baseline',result['baseline']['f1'],'factorial',result['conditioning'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    audit.save(args.root/'verified.json',verify(args.data,args.root))

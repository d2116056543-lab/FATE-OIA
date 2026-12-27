"""Independent scalar replay for frozen cross-owner visual witness probes."""
import argparse
import json
from pathlib import Path

import numpy as np
from ci33_lift_verify import archive, axis, check, dec, digest, read, score, audit
from ci33_reflection import fixed_volume
from ci33_source_overlap import sign_test


ID='4c10d8c9786ad770a259f73f82e59065220478d425f939536421aa8764bbe1a0'
WIDTH={'cross':256,'scores':21,'own':256,'scene':128,'margin':1,'polarity':256}
PI=[0,1,3,2]
OWNER=np.array([0]*3+[1]*6+[2]*3+[3]*3+[2]*3+[3]*3)


def contributions(live,projection):
    """Per-action scalar projection of every donor predicate and separate recipient gate."""
    n=len(live)
    check(live.shape==(n,2,25) and projection.shape==(n,2,8,21),'Tensor schema')
    other=OWNER!=np.arange(4)[:,None]
    weights=dec.sigmoid(live[:,:,None,4:].astype(float))*other
    weights/=1.+weights.sum(-1,keepdims=True)
    z=projection.reshape(n,2,4,2,21)
    dot=np.where((OWNER<2),z[:,:,:,0],z[:,:,:,1])*other
    return (np.concatenate((.75*weights[:,0],.25*weights[:,1,PI]),2),
            np.concatenate((dot[:,0],dot[:,1,PI]),2))


def choose(order,g,rng):
    key,inverse,count=np.unique(g[order],return_inverse=True,return_counts=True)
    max_count=int(count.max())
    check(len(order)>=2*max_count,'Dominant prefix')
    ids=order[np.argsort(rng.permutation(len(key))[inverse.reshape(-1)],kind='stable')]
    other=np.roll(ids,rng.integers(max_count,len(ids)-max_count+1))
    check((g[ids]!=g[other]).all(),'Same source')
    return ids,other


def neutral(coarse,proj,g,seed=333408,bins=8):
    """Permutation per action, both views move together. No truth, gates, or improvements used."""
    rng=np.random.default_rng(seed);n=len(g)
    idx=np.zeros((n,4),int);details=[]
    for j in range(4):
        blocks=np.array_split(coarse[:,j].argsort(kind='stable'),bins)
        residual=proj[:,j].copy()
        for block in blocks:residual[block]-=residual[block].mean(0)
        denom=np.square(residual).sum()
        check(denom>0,'Empty projection')
        for attempt in range(1,257):
            for block in blocks:
                ids,other=choose(block,g,rng);idx[ids,j]=other
            cosine=float((residual*residual[idx[:,j]]).sum()/denom)
            if abs(cosine)<=.03:break
        check(abs(cosine)<=.03 and np.array_equal(np.sort(idx[:,j]),np.arange(n)) and
              (g!=g[idx[:,j]]).all() and all(set(idx[b,j])==set(b) for b in blocks),'Invalid control')
        gap=abs(coarse[:,j]-coarse[idx[:,j],j])
        details.append(dict(cosine=cosine,tries=attempt,mean_abs=float(gap.mean()),q95=float(np.quantile(gap,.95))))
    return idx,details


def effects(y,base,static,field,new):
    agree=(base==static)&(base==field);silent=np.stack([~y[:,4:][:,OWNER==j].any(1) for j in range(4)],1)
    wrong=base!=y[:,:4];different=new!=base
    target=agree&silent;front=np.arange(4)<2
    both=np.zeros_like(agree)
    for j in [2,3]:
        both[:,j]=y[:,4:19][:,OWNER[:15]==j].any(1)&y[:,19:][:,OWNER[15:]==j].any(1)
    out={}
    for k,subset in [('all',np.ones_like(agree)),('common',agree),('silent',target),('marked',agree&~silent),
                     ('silent_front',target&front),('silent_side',target&~front),('both',both),('other',~agree)]:
        fix=different&wrong&subset;harm=different&~wrong&subset
        fp=(~y[:,:4]).astype(bool)
        out[k]=dict(n=int(subset.sum()),errors=int((wrong&subset).sum()),fix=int(fix.sum()),harm=int(harm.sum()),
                    net=int(fix.sum()-harm.sum()),fp_net=int((fix&fp).sum()-(harm&fp).sum()),
                    fn_net=int((fix&~fp).sum()-(harm&~fp).sum()),by_action=(fix.sum(0)-harm.sum(0)).tolist())
    check(all(out['silent'][k]+out['marked'][k]==out['common'][k] and
              out['common'][k]+out['other'][k]==out['all'][k] for k in ['n','errors','fix','harm','net']), 'Partition')
    return out


def replay(v,d,spec):
    q=v.astype(float);delta=np.clip(d,-1.5,1.5)
    q[:,0,:4]+=delta;q[:,1,:4]+=delta[:,PI]
    return axis.read(q[:,0],q[:,1],spec)


def eligibility(s,l,t):
    b=s['live'];c=s['cross'];m=l['cross']
    return dict(volume=c['equal_tp'][0]>=8, silent=m['silent']['net']>=12,
                strata=min(m['silent_front']['fp_net'],m['silent_side']['fp_net'],m['silent_side']['fn_net'])>0,
                own=t['own']['tp']>=5 and t['own']['p']<.05,
                neutral=t['neutral']['tp']>=6 and t['neutral']['p']<.05,
                macros=all(c['f1'][j]>=b['f1'][j] for j in [0,2]), rate=abs(m['rate'])<=.0015)


def validate(data,root,old):
    m,e=[read(root/k) for k in ('manifest.json','COMPLETE.json')]
    check(m['identity']==e['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}) and
          m['parent']==old['source'] and m['split']==read(data/'ci33_local_rgb.json')['split'] and
          m['plan']['arms']==list(WIDTH) and not m['plan']['development'] and not m['plan']['cache'] and
          all(audit.sha(Path(__file__).with_name(k))==v for k,v in m['code'].items()),'Protocol')
    check(e['fit']==11646 and e['n']==3124 and audit.sha(root/'outputs.npz')==e['sha'] and
          not list(root.glob('*.part')),'Artifacts')
    logs=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    check(logs[0]['identity']==logs[-1]['identity']==ID and
          [(r['event'],r.get('n')) for r in logs]==[('init',None)]+[(part,t) for part,n in
          [('fit',11646),('outer',3124)] for t in [5,*range(500,n,500),n]]+[('complete',None)],'Coverage')
    with np.load(root/'outputs.npz',allow_pickle=False) as d:
        names={'names','live','coarse','intercept','projection',*WIDTH,*(k+u for k in WIDTH for u in ['_b','_w'])}
        check(set(d.files)==names and all(np.isfinite(d[k]).all() for k in names-{'names'}),'Outputs')
        np.testing.assert_array_equal(d['names'],old['names']);np.testing.assert_array_equal(d['live'],old['views']['live'])
        with np.load(data/'ci33_ground01'/'outer.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(d['names'],f['names']);np.testing.assert_array_equal(d['coarse'],f['field'][:,:,:4])
        for k,width in WIDTH.items():
            w,b=d[k+'_w'],d[k+'_b']
            check(w.shape==(4,width) and b.shape==(4,) and np.array_equal(w[2],w[3]) and b[2]==b[3] and
                  d[k].shape==(3124,4) and d[k].std(0).min()>0,'Head '+k)
        check(d['intercept'].shape==(3124,4) and not np.ptp(d['intercept'],axis=0).any(),'Intercept')
        return {k:d[k] for k in names}


def verify(data,root):
    old=archive(data,data/'ci33_lift01','outer');d=validate(data,root,old)
    y,g,tau,spec,base=[old[k] for k in ['y','group','tau','spec','live']];cut=dec.logit(tau)
    check(len(set(g))==1941 and y.dtype==bool,'Prefix or labels')
    b=base>=cut;static=old['z']['static']>=cut
    field=d['live'].copy();field[:,:,:4]=d['coarse'];field=axis.read(field[:,0],field[:,1],spec)>=cut
    coarse=.75*d['coarse'][:,0].astype(float)+.25*d['coarse'][:,1,PI].astype(float)
    w,proj=contributions(d['live'],d['projection'])
    np.testing.assert_allclose((w*proj).sum(2)+d['cross_b'],d['cross'],rtol=0,atol=1.e-10)
    idx,diags=neutral(coarse,proj,g)
    delta={k:d[k] for k in [*WIDTH,'intercept']}
    delta['neutral']=(w*proj[idx,np.arange(4)]).sum(2)+d['cross_b']
    z={'live':base,**{k:replay(d['live'],v,spec) for k,v in delta.items()}}
    report=score(base,z,y,g,tau,4000);ledger={};tp={}
    for k,q in z.items():
        bits=q>=cut
        if k!='live':np.testing.assert_allclose(q[:,:4]-base[:,:4],np.clip(delta[k],-1.5,1.5),atol=1.e-12,rtol=0)
        m=effects(y,b[:,:4],static[:,:4],field[:,:4],bits[:,:4]);ledger[k]=m
        check([m[u]['errors'] for u in ['all','common','silent']]==[2325,1957,1203],'Anchor')
        tp[k]=(fixed_volume(q,b)&y).astype(int)
        gain=(tp[k]-tp['live']).sum(0)
        row=report['scores'][k]
        check(row['equal_tp']==[int(gain[:4].sum()),int(gain[4:].sum())],'Quota')
        m.update(rate=float(bits[:,:4].mean()-b[:,:4].mean()),by_label=gain.tolist(),
                 mean_absolute_logit=np.abs(q[:,:4]-base[:,:4]).mean(0).tolist())
        print(k,row['f1'][::2],row['equal_tp'],m['silent']['net'],flush=True)
    tests={k:sign_test((tp['cross']-v)[:,:4].sum(1),g) for k,v in tp.items() if k!='cross'}
    gates=eligibility(report['scores'],ledger,tests)
    report.update(identity=ID,n=len(g),prefixes=len(set(g)),ledger=ledger,contrasts=tests,neutral=diags,
                  assignment=digest(idx.tolist()),gates=gates,eligible=all(gates.values()),
                  receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)),
                  scope='Screen only. One Fisher step, not refitted logits or a new checkpoint. Both tasks replayed. '
                        'Neutral = per-action aggregate cosine of within-bin centered projected values, not per pair '
                        'or full-feature independence. Label strata are used only after prediction.')
    print(gates);return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();audit.save(a.root/'verified.json',verify(a.data,a.root))

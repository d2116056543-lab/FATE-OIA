"""Factorial raw/terminal audit at a single per-class reporting count, without fitting."""
from pathlib import Path
import numpy as np
from ci33_parity_verify import read,check,audit,cond,dec,axis,paired_p,PARENT


def select(x,quota):
    order=np.argsort(-x,axis=0,kind='stable');out=np.zeros_like(x,dtype=bool)
    np.put_along_axis(out,order,np.arange(len(x))[:,None]<quota,axis=0)
    np.testing.assert_array_equal(out.sum(0),quota)
    return out


def ledger(y,base,new):
    fix=(~(base==y)&(new==y)).sum(0);hurt=((base==y)&~(new==y)).sum(0)
    return dict(repaired=fix.tolist(),harmed=hurt.tolist(),delta_tp=((y&new).sum(0)-(y&base).sum(0)).tolist())


def cross(y,g,truth_raw,truth_deploy,alt_raw,alt_deploy,tau):
    # Array order: no extra path, pair only, terminal only, both.
    z=np.stack([truth_raw,alt_raw,truth_deploy,alt_deploy])[:,:,:4];target=y[:,:4]
    cuts=dec.logit(tau[:4]);bits=z>=cuts;out={}
    for name,q in [('fixed',None),('deployed_k',bits[2].sum(0)),('raw_k',bits[0].sum(0))]:
        b=bits if q is None else np.stack([select(s,q) for s in z]);tp=(b&target).sum(1)
        denom=b.sum(1)+target.sum(0);f1=2*tp/np.maximum(1,denom)
        effect=np.stack([tp[1]-tp[0],tp[3]-tp[2]]);moment=f1[3]-f1[2]-f1[1]+f1[0]
        right=b==target;fix0=right[1]&~right[0];fix1=right[3]&~right[2]
        harm0=~right[1]&right[0];harm1=~right[3]&right[2]
        trace=dict(gain_both=fix0&fix1,gain_taken_by_message=fix0&right[2],gain_suppressed=fix0&~right[2]&~right[3],
                   extra_fix=~fix0&fix1,harm_both=harm0&harm1,harm_prevented=harm0&right[3],
                   new_harm=harm1&~harm0)
        np.testing.assert_array_equal(fix0,trace['gain_both']|trace['gain_taken_by_message']|trace['gain_suppressed'])
        stats=out[name]=dict(reports=b.sum(1).tolist(),tp=tp.tolist(),macro=f1.mean(1).tolist(),
                    effect=effect.tolist(),effect_total=effect.sum(1).tolist(),interaction=float(moment.mean()),
                    exclusive={k:v.sum(0).tolist() for k,v in trace.items()},
                    raw=ledger(target,b[0],b[1]),live=ledger(target,b[2],b[3]))
        if name=='deployed_k':
            # Fixed ranks are selected once; the interval conditions on this observed operating point.
            _,ix=np.unique(g,return_inverse=True);ix=ix.reshape(-1);size=int(ix.max())+1
            grouped=np.zeros(size);contrast=((b[3].astype(int)-b[2]-b[1]+b[0])*target).sum(1)
            np.add.at(grouped,ix,contrast);rng=np.random.default_rng(53716)
            s=np.concatenate([grouped[rng.integers(size,size=(125,size))].sum(1) for _ in range(32)])
            stats['fixed_selection_interaction_tp_ci']=np.percentile(s,[2.5,97.5]).tolist()
    return out


def verify(data,root):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.asarray(meta['tau']);out={}
    m,e=[read(root/k) for k in ['manifest.json','COMPLETE.json']]
    check(e['identity']==m['identity']=='b34db71a49ba8f9fc5abb305107a5e24ad0d29db19cfb32f7e218213c474b72e'
          and audit.sha(root/'pred.npz')==e['files']['pred.npz'] and e['n']==len(y)==3124,'Parity data')
    scores={};raw={};final={}
    with np.load(root/'pred.npz',allow_pickle=False) as d:
        for k,v in [('names',n),('y',y),('tau',tau)]:np.testing.assert_array_equal(d[k],v)
        for k in ['original','guard','guard_sham','joint','sham']:
            v=d[k+'_views'];w=d[k+'_edges']
            spec=dict(prior=m['prior'],groups=m['groups'],mirror=.25,tau=m['tau'],reflect=dec.PI.tolist(),edges=w.tolist())
            raw[k]=dec.signed_readout(v[:,0],v[:,1],w,m['prior'],mode='mirror_only')
            final[k]=axis.read(v[:,0],v[:,1],spec);bits=final[k]>=dec.logit(tau)
            scores[k]=audit.evaluate(y,bits,dec.sigmoid(final[k]),bits)['f1']
            check(scores[k]==e['scores'][k],'Score mismatch')
            if k=='original':continue
            if k.startswith('guard'):
                check(e['parent'][k]==PARENT,'Parent drift')
                np.testing.assert_array_equal(w,d['original_edges'])
                np.testing.assert_array_equal(v[:,:,4:],d['original_views'][:,:,4:])
                np.testing.assert_allclose(final[k][:,:4]-final['original'][:,:4],raw[k][:,:4]-raw['original'][:,:4],atol=1.e-12,rtol=0.)
            out[k]=cross(y,g,raw['original'],final['original'],raw[k],final[k],tau)
    out['guard_vs_sham']=cross(y,g,raw['guard_sham'],final['guard_sham'],raw['guard'],final['guard'],tau)
    return dict(crossed=out,n=len(y),groups=len(set(g)),scores=scores,independent_test=False,
                receipt=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)),
                note='Only protected arms have identical terminal messages. Fixed-quota selections are diagnostic.')

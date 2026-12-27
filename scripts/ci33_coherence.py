"""Conditioned common-mode diagnostic. No fitting of new thresholds or action labels at prediction."""
import argparse
from pathlib import Path
import numpy as np
from ci33_coalitions import inputs, dec, audit, score, count, read, RUN
from ci33_moments import population
from ci33_pair_audit import concordance


def pairs(u,v):
    a=u.astype(int)@[1,2];b=v.astype(int)@[1,2]
    z=np.bincount(4*a+b,minlength=16).reshape(4,4)
    np.testing.assert_array_equal(z.sum(0),np.bincount(b,minlength=4))
    np.testing.assert_array_equal(z.sum(1),np.bincount(a,minlength=4))
    return z.tolist()


def flags(y):
    left=y[:,[13,14,15,19,20,21]].any(1);right=y[:,[16,17,18,22,23,24]].any(1)
    return {'none':~(left|right),'one':left^right,'two':left&right}


def prior_stats(y):
    ans={}
    for key,m in flags(y).items():
        v=y[m,2:4];ans[key]=dict(n=len(v),same=int((v[:,0]==v[:,1]).sum()),longitudinal_vs_lateral=pairs(y[m,:2],v))
    return ans


def weights(raw,threshold,train):
    # Product is a proxy, not a calibrated joint probability. Never use true reporting at inference.
    q=dec.sigmoid(raw[:,13:]);gate=np.prod(1.-q,axis=1)
    return dict(product=gate,hard=(q<threshold[13:]).all(1).astype(float),
                constant=np.full(len(raw),float(flags(train)['none'].mean())),all=np.ones(len(raw)))


def transform(raw,z,w,edges,prior):
    # Intervene upstream of both signed messages. Recompute rather than copy lateral explanations.
    x=raw.copy();a=x[:,2:4];a+=w[:,None]*(a.mean(1,keepdims=True)-a)
    b=dec.signed_readout(x,x[:,dec.PI],edges,prior)
    b[:,4:13]=z[:,4:13]
    np.testing.assert_allclose(b[:,:2],z[:,:2],rtol=0,atol=2.e-12)
    np.testing.assert_allclose(b[:,2:4].sum(1),z[:,2:4].sum(1),rtol=0,atol=3.e-12)
    return b


def run(data,stage):
    raw,z,y,g,tau,_,filehash=inputs(data,stage);cut=dec.logit(tau);base=z>=cut
    train=population(data,stage);split=flags(y);params=weights(raw,tau,train)
    if stage=='outer':spec=read(data/'ci29_ci33fine01'/'joint_replay.json')['spec']
    else:spec=read(data/RUN/'decoder.json')
    ed=np.array(spec['edges']);pi=spec['prior']
    work=lambda w:transform(raw,z,w,ed,pi)
    np.testing.assert_allclose(work(np.zeros(len(z))),z,rtol=0,atol=2.e-12)
    # An equal set of weights reassigned to different sources is a diagnostic, not an inference method.
    idx=np.argsort(g,kind='stable');permutation=np.empty_like(idx)
    permutation[idx]=np.roll(idx,len(y)//2);assert (g[permutation]!=g).all()
    params['sham']=params['product'][permutation];rows={k:work(w) for k,w in params.items()}
    rows['oracle_report_mask']=work(split['none'].astype(float))
    out=score(z,rows,y,g,tau,4000);parts={}
    for k,m in split.items():
        a=y[m,2:4];b=base[m,2:4];truth=a[:,0]!=a[:,1];pred=b[:,0]!=b[:,1];tab=pairs(a,b)
        assert np.array(tab)[:,[1,2]].sum()==pred.sum() and np.array(tab)[[1,2]].sum()==truth.sum()
        u=parts[k]=dict(n=int(m.sum()),true_different=int(truth.sum()),predicted_different=int(pred.sum()),
                        correct_different_status=int((truth&pred).sum()),false_different=int((~truth&pred).sum()),
                        hidden_different=int((truth&~pred).sum()),truth_vs_pred=tab,errors=int((a!=b).sum()),
                        common_wrong=int((~truth&~pred&(a[:,0]!=b[:,0])).sum()),
                        mean_gate=float(params['product'][m].mean()),intervention={})
        for arm,r in rows.items():
            p=(r>=cut)[m,2:4];fix=(b!=a)&(p==a);harm=(b==a)&(p!=a)
            u['intervention'][arm]=dict(fix=int(fix.sum()),harm=int(harm.sum()),changed=int((p!=b).sum()),
                                        shift=float(np.abs(r[m,2:4]-z[m,2:4]).mean()))
    gate_result=out['scores']['product'];controls=['constant','all','sham'];candidates={}
    for c in controls:
        at=audit.evaluate(y,rows['product']>=cut,dec.sigmoid(rows['product']),rows[c]>=cut)
        candidates[c]=dict(delta=np.subtract(at['f1'],out['scores'][c]['f1']).tolist(),equal_tp=at['equal_tp'])
    criteria=dict(improves=gate_result['f1'][0]>=out['baseline']['f1'][0]+.002 and gate_result['equal_tp'][0]>=8,
                  guards=gate_result['f1'][2]>=.505 and gate_result['equal_tp'][1]>=-1,
                  matched=all(q['delta'][0]>0 and q['equal_tp'][0]>0 for q in candidates.values()))
    mask=split['none'];detected=params['hard']>0
    out.update(fit=prior_stats(train),holdout=prior_stats(y),states=['00','10','01','11'],parts=parts,
               signal=concordance(params['product'],mask,g,np.ones(len(y),bool)),
               hard_tp=int((mask&detected).sum()),hard_fp=int((~mask&detected).sum()),
               threshold=tau.tolist(),stage=stage,code=audit.sha(Path(__file__)),source=filehash,independent_test=False,
               controls=candidates,diagnostic_only=['sham','oracle_report_mask'],criteria=criteria,
               allow_development=bool(all(criteria.values()) and stage=='outer'))
    audit.save(data/('ci33_coherence_'+stage+'.json'),out)
    print('verified',stage,len(y),len(set(g)),out['baseline']['f1'],out['criteria'])
    for k,s in out['scores'].items():print(k,s['f1'][::2],s['equal_tp'],s['corrected'],s['harmed'])
    for k,s in parts.items():print(k,{j:v for j,v in s.items() if j not in ['truth_vs_pred','intervention']})
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);data=p.parse_args().data
    if run(data,'outer')['allow_development']:run(data,'development')

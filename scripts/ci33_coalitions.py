"""Exact marginal utility of terminal predicate messages, not of removing the concept itself."""
import argparse
from math import comb
from pathlib import Path
import numpy as np
from ci33_full_verify import RUN,ID,dec,axis,cond,audit,count,read,decode,score
from ci33_moments import SETS
from ci33_witness_verify import archive


def shapley(values,d):
    n=1<<d
    assert len(values)==n
    weights=[1./(d*comb(d-1,k)) for k in range(d)]
    out=np.stack([sum((values[i|1<<j]-values[i])*weights[bin(i).count('1')]
                      for i in range(n) if not i&(1<<j)) for j in range(d)])
    np.testing.assert_allclose(out.sum(0),values[-1]-values[0],rtol=0,atol=1.e-11)
    return out


def inputs(data,stage):
    _,meta,y,g,n=cond.load(data,stage);tau=np.array(meta['tau'])
    if stage=='outer':
        root=data/'ci29_ci33fine01';spec=read(root/'joint_replay.json')['spec']
        _,_,q,_=archive(root,y,n,tau);u,v=q['paired_native'],q['paired_flip']
        z=axis.read(u,v,spec);wanted=read(root/'joint_replay.json')['f1'];path=root/'pred.npz'
    else:
        root=data/RUN;e=read(root/'COMPLETE.json');manifest=read(root/'manifest.json')
        path=root/'epoch_12.npz';assert e['identity']==manifest['identity']==ID
        assert e['best']['epoch']==12 and audit.sha(path)==e['files'][path.name]
        with np.load(path,allow_pickle=False) as f:
            z,_,spec=decode(f,manifest,y,n);u,v=f['z'],f['flip']
        wanted=e['scores']
    assert wanted==count(y,z>=dec.logit(tau));np.testing.assert_array_equal(spec['tau'],tau)
    raw=dec.signed_readout(u,v,spec['edges'],spec['prior'],mode='mirror_only')
    w=np.array(spec['edges']);votes=np.logaddexp(0.,raw[:,4:])*w.sum(0)
    np.testing.assert_allclose(raw[:,:4]+np.logaddexp(0.,raw[:,4:])@w.T,z[:,:4],atol=1.e-12,rtol=0)
    return raw,z,y,g,tau,votes,audit.sha(path)


def attribute(raw,z,y,g,tau,votes,source):
    cut=dec.logit(tau);bits=z>=cut;parts={};sums=[];games=[]
    for a,*ids in SETS:
        d=len(ids);truth=y[:,a];k=int(bits[:,a].sum());pos=int(truth.sum())
        masks=(np.arange(1<<d)[:,None]>>np.arange(d))&1
        x=raw[:,a,None]+votes[:,np.array(ids)-4]@masks.T
        q=x>=cut[a];np.testing.assert_array_equal(q[:,-1],bits[:,a]);good=q==truth[:,None]
        ranking=np.argsort(-x,axis=0,kind='stable')[:k]
        measures=np.stack([2*(q&truth[:,None]).sum(0)/(pos+q.sum(0)),truth[ranking].sum(0),good.sum(0)],1)
        phi=shapley(measures,d);sums.append((measures[-1]-measures[0]).tolist());games.append(measures)
        for j,label in enumerate(ids):
            other=(1<<d)-1-(1<<j);diff=measures[-1]-measures[other];fixed=good[:,-1]&~good[:,other]
            harm=~good[:,-1]&good[:,other];empty=~y[:,ids].any(1)
            assert diff[2]==fixed.sum()-harm.sum()
            parts[label]=dict(action=a,sign=int(np.sign(votes[:,label-4].mean())),shapley=phi[j].tolist(),
                remove_delta_full_minus_cut=diff.tolist(),solo=(measures[1<<j]-measures[0]).tolist(),
                corrected=int(fixed.sum()),harmed=int(harm.sum()),blank=[int((empty&fixed).sum()),int((empty&harm).sum())],
                reported_true=[int((fixed&y[:,label]).sum()),int((harm&y[:,label]).sum())])
    assert sorted(parts)==list(range(4,25))
    silent=z.copy();silent[:,:4]=raw[:,:4]
    assert abs(np.mean(sums,0)[0]-(count(y,bits)[0]-count(y,silent>=cut)[0]))<1.e-10
    # Scores are separable across actions. Never save the label-selected masks or a tuned prediction.
    oracle=float(sum(v[:,0].max() for v in games)/4)
    mirrored=float((games[0][:,0].max()+games[1][:,0].max()+(games[2][:,0]+games[3][:,0]).max())/4)
    assert mirrored<=oracle+1.e-12 and oracle>=count(y,bits)[0]-1.e-12
    return dict(n=len(y),prefixes=len(set(g)),full=count(y,bits),no_message=count(y,silent>=cut),
                diagnostic_only=dict(unrestricted_static_ceiling=oracle,mirror_tied_ceiling=mirrored,
                    best_possible_extra_tp_at_fixed_counts=int(sum(v[:,1].max()-v[-1,1] for v in games))),
                columns=['action_class_f1','tp_at_original_count','correct_bits'],contributions=parts,
                class_totals=sums,source=source,combinations=sum(1<<(len(s)-1) for s in SETS))


def select(stats):
    # Predefined, left/right symmetric. Do not search for best subsets or use development labels.
    parts=stats['contributions'];drop=[]
    for j in range(4,25):
        pair={j,int(dec.PI[j])}
        if min(pair)!=j:continue
        if all(parts[i]['shapley'][0]<0 and parts[i]['remove_delta_full_minus_cut'][0]<0
               and parts[i]['shapley'][1]<=0 and parts[i]['remove_delta_full_minus_cut'][1]<=0 for i in pair):
            drop.extend(sorted(pair))
    return drop


def prune(drop,raw,z,y,g,tau,votes,source):
    out=z.copy()
    for a,*ids in SETS:
        for i in ids:
            if i in drop:out[:,a]-=votes[:,i-4]
    np.testing.assert_array_equal(out[:,4:],z[:,4:])
    result=score(z,dict(filtered=out),y,g,tau,4000)['scores']['filtered']
    return {k:result[k] for k in ('f1','corrected','harmed','equal_tp','delta_ci')}


def run(data):
    val=inputs(data,'outer');pilot=attribute(*val);drop=select(pilot);p=prune(drop,*val)
    eligible=p['f1'][0]-pilot['full'][0]>=.0005 and p['equal_tp'][0]>=5
    report=dict(pilot=pilot,rule='negative F1 and non-positive fixed-count TP in both Shapley and leave-one; mirror tied',
                admitted=eligible,drop=drop,pilot_filter=p,code=audit.sha(Path(__file__)),independent_test=False)
    dev=inputs(data,'development');report['development']=attribute(*dev)
    if eligible:report['development_filter']=prune(drop,*dev)
    for name in ('pilot','development'):
        t=report[name];print(name,len(t['contributions']),t['full'],t['no_message'])
        print('group totals',np.round(t['class_totals'],6))
        for j,s in sorted(t['contributions'].items()):print(j,*np.round(s['shapley'],6),s['corrected'],s['harmed'])
    print('selected',drop,p,'admit',eligible)
    for tag in ('pilot','development'):print(tag,report[tag]['diagnostic_only'])
    audit.save(data/'ci33_coalitions_bounds.json',report)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);run(**vars(ap.parse_args()))

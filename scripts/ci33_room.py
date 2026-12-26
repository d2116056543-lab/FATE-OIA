"""Bound the actual leverage of the last action message, then test one observable rule."""
import argparse
from pathlib import Path
import numpy as np
import ci30_predicate as dec
import ci30_audit as audit
from ci33_order import ceiling
from ci33_moments import SETS
from ci33_full_verify import check_inputs, count, decode, RUN


def deploy(native,flip,edges,prior,tau):
    signed=dec.signed_readout(native,flip,edges,prior)
    visual=dec.signed_readout(native,flip,edges,prior,mode='mirror_only')
    # A missing prediction is not proof of absence: abstain only from the last veto,
    # and only if two aligned views support the action and neither names a reason.
    cut=dec.logit(tau); f=flip[:,dec.PI];z=signed[:,:4].copy();flag=np.zeros_like(z,bool)
    for j,*rs in SETS[2:]:
        empty=(native[:,rs]<cut[rs]).all(1)&(f[:,rs]<cut[rs]).all(1)
        both=(native[:,j]>=cut[j])&(f[:,j]>=cut[j])
        flag[:,j]=empty&both&(signed[:,j]<visual[:,j])
    return np.where(flag,visual[:,:4],z),flag


def evaluate(native,flip,edges,prior,tau,y,final):
    cut=dec.logit(tau);b=final>=cut
    raw=dec.signed_readout(native,flip,edges,prior,mode='mirror_only')
    before=raw[:,:4]>=cut[:4];truth=y[:,:4];a=b[:,:4]
    diff=a!=before;rescue=diff&(a!=truth);helped=diff&~rescue
    side=np.zeros_like(a);side[:,2:]=True;missing=np.zeros_like(a)
    for j,*rs in SETS[2:]:missing[:,j]=~y[:,rs].any(1)
    def outcome(f):return count(y,np.c_[np.where(f,before,a),b[:,4:]])[:2]
    score,gate=deploy(native,flip,edges,prior,tau)
    np.testing.assert_array_equal(score>=cut[:4],np.where(gate,before,a))
    bounds={}
    for k,mask in [('only_empty',missing),('all_sides',side),('all_actions',np.ones_like(a))]:
        bounds[k]=dict(max_score=outcome(rescue&mask),reversible_errors=(rescue&mask).sum(0).tolist(),
                       known_group_mute_all=outcome(mask),benefits_at_risk=(helped&mask).sum(0).tolist())
    rank=[ceiling(z,t) for z,t in zip(final[:,:4].T,truth.T)]
    return dict(n=len(y),fixed=count(y,b),no_message=outcome(np.ones_like(a)),
                oracle_only=dict(rank_ceiling=float(np.mean(rank)),by_class=rank,limits=bounds),
                observable=dict(selected=gate.sum(0).tolist(),corrected=(gate&rescue).sum(0).tolist(),
                                harmed=(gate&helped).sum(0).tolist(),scores=outcome(gate)),
                both_wrong=((before!=truth)&(a!=truth)).sum(0).tolist())


def pilot(data):
    import ci33_axis as axis
    import ci33_conditional as cond
    from ci33_moments import grammar,population
    from ci33_witness_verify import archive
    x,m,y,g,n=cond.load(data,'outer');tau=np.array(m['tau'])
    _,_,q,_=archive(data/'ci29_ci33fine01',y,n,tau)
    spec=dict(groups=grammar(population(data,'outer'))[:2],mirror=.25,edges=q['edges'].tolist(),
              prior=q['prior'].tolist(),reflect=dec.PI.tolist(),tau=tau.tolist())
    a,b=q['paired_native'],q['paired_flip']
    return evaluate(a,b,q['edges'],q['prior'],tau,y,axis.read(a,b,spec))


def full(data,k):
    root=data/RUN;m,y,g,n,*_=check_inputs(data,root)
    with np.load(root/('epoch_%02d.npz'%k),allow_pickle=False) as a:
        final,_,_=decode(a,m,y,n)
        return evaluate(a['z'],a['flip'],a['edges'],m['prior'],a['tau'],y,final)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--epoch',type=int)
    a=p.parse_args();result=full(a.data,a.epoch) if a.epoch else pilot(a.data)
    root=a.data/(RUN if a.epoch else 'ci29_ci33fine01')
    audit.save(root/('message_room_%02d.json'%(a.epoch or 4)),result);print(result)

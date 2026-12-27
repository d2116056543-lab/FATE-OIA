"""Does observed co-reporting justify an exception to signed terminal messages?"""
import argparse
from pathlib import Path
import numpy as np
from ci33_veto import SETS, audit, dec, load_pilot, cond, population, score
from ci33_witness_verify import archive


def side_bits(y):
    return np.stack([y[:,ix].any(1) for ix in (slice(13,16),slice(16,19),slice(19,22),slice(22,25))],1)


def counts(y):
    s=side_bits(y);state=s[:,:2].astype(int)+2*s[:,2:]
    return [np.bincount(2*state[:,j]+y[:,j+2],minlength=8).reshape(4,2).tolist() for j in range(2)]


def proposals(raw,base,edges):
    # No labels or batch statistics. Only attenuate the existing negative edge.
    risk=-(np.logaddexp(0.,raw[:,4:])@np.minimum(edges,0.).T)[:,2:4]
    p=dec.sigmoid(raw[:,13:19]).reshape(-1,2,3);support=1.-(1.-p).prod(2)
    def lift(v):
        z=base.copy();z[:,2:4]+=risk*v;return z
    return dict(owner=lift(support),opposite=lift(support[:,::-1]),remove_negative=lift(1.))


def check(data):
    (_,raw,base,_),y,g,n,tau=load_pilot(data);tau=np.array(tau)
    _,_,a,_=archive(data/'ci29_ci33fine01',y,n,tau);edges=a['edges'];train=population(data,'outer')
    rows=proposals(raw,base,edges);bits=base>=dec.logit(tau);no=rows['remove_negative']>=dec.logit(tau)
    for ix in (slice(0,1),slice(27,107),slice(-1,None)):
        for k,v in proposals(raw[ix],base[ix],edges).items():np.testing.assert_allclose(rows[k][ix],v,atol=1.e-12,rtol=0.)
    s=side_bits(y);status=s[:,:2].astype(int)+2*s[:,2:];oracle=base.copy();summary={}
    for j in (0,1):
        a=j+2;state=status[:,j];delta=no[:,a]!=bits[:,a];positive=y[:,a]
        for idx,tag in enumerate(('silent','support','limit','both')):
            mask=state==idx
            summary[str(a)+'_'+tag]=dict(n=int(mask.sum()),positive=int((mask&positive).sum()),
                false_negative=int((mask&positive&~bits[:,a]).sum()),false_positive=int((mask&~positive&bits[:,a]).sum()),
                reverse_fix=int((mask&positive&delta).sum()),reverse_harm=int((mask&~positive&delta).sum()))
        selected=(state==3)&positive&delta
        oracle[selected,a]=rows['remove_negative'][selected,a]
    rows['oracle_both_correct_only']=oracle
    r=score(base,rows,y,g,tau);v=r['scores'];b=r['baseline']['f1'][0]
    only=v['oracle_both_correct_only']['f1'][0]-b
    take=(v['owner']['f1'][0]-b>=.001 and v['owner']['f1'][0]>v['opposite']['f1'][0] and
          v['owner']['equal_tp'][0]>0 and v['owner']['equal_tp'][0]>v['opposite']['equal_tp'][0])
    r.update(counts_fit=counts(train),counts_holdout=counts(y),slices=summary,n=len(y),groups=len(set(g)),
             upper_only_undo_both=only,advance=bool(take),uses_development=False,independent_test=False,
             source=audit.sha(data/'ci29_ci33fine01'/'pred.npz'),code=audit.sha(Path(__file__)))
    audit.save(data/'ci33_polarity.json',r)
    for k,t in v.items():print(k,np.round(t['f1'],6),t['equal_tp'],t['corrected'],t['harmed'])
    print('Co-reported',summary['2_both'],summary['3_both'],'upper',only,'advance',take)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);check(**vars(p.parse_args()))

"""Cross-fitted mirror diagnostics on one pilot; never fit or read the development set."""
import argparse
from pathlib import Path
import numpy as np
from ci33_veto import cond,dec,axis,audit,score,archive,SETS
from ci33_full_verify import count,read,digest
from ci33_reflection import views,ledger,fixed_volume

SEED=13051


def terms(u,v,z,q,j,wrong=False):
    # The wrong-mirror control changes reliability descriptors only, not deployment.
    d=u-v[:,dec.PI];a=z[:,j];r=abs(d[:,j]);s=d[:,j]
    err=abs(u-v) if wrong else abs(d)
    own=list(SETS[j][1:]);other=list(SETS[j^1][1:]);p=dec.sigmoid(q)
    co=np.minimum(p[:,own[:3]].max(1),p[:,own[3:]].max(1)) if j>=2 else p[:,own].max(1)
    return np.column_stack([a,r,a*r,s,err[:,own].mean(1),err[:,own].max(1),z[:,j^1],
                            p[:,other].max(1),err[:,other].mean(1),co])


def fit(x,y):
    # Keep the calibrated one-dimensional reference strictly monotone, without clipping its tails.
    m=x.mean(0);sd=np.maximum(.05,x.std(0));h=np.column_stack([np.ones(len(x)),(x-m)/sd]);b=np.zeros(h.shape[1])
    ridge=np.eye(len(b))*12;ridge[0,0]=0
    for _ in range(50):
        p=dec.sigmoid(h@b);step=np.linalg.solve((h.T*(p*(1-p)))@h+ridge,h.T@(p-y)+ridge@b);b-=step
        if np.linalg.norm(step)<1.e-9:break
    if not (np.isfinite(b).all() and np.linalg.norm(step)<1.e-7 and b[1]>0):raise ValueError('Degenerate fit')
    return m,sd,b


def apply(x,rec):
    m,sd,b=rec;return (x-m)/sd@b[1:]+b[0]


def swap(x,g,rng):
    out=x.copy()
    for box in np.array_split(x[:,0].argsort(kind='stable'),20):
        # Sort by prefix and cyclically move by at least the maximum multiplicity.
        idx=box[np.argsort(g[box],kind='stable')];n=np.unique(g[box],return_counts=True)[1].max()
        if n*2>len(idx):raise ValueError('Unmatched score stratum')
        pick=np.roll(idx,rng.integers(n,len(idx)-n+1));assert not (g[idx]==g[pick]).any()
        out[idx,4:]=x[pick,4:]
    return out


def deployment(q,s,z,delta):
    r=q.copy();r[:,:4]+=delta
    out=axis.read(r,r[:,dec.PI],s)
    np.testing.assert_allclose(out[:,:4],z[:,:4]+delta,rtol=0.,atol=1.e-12)
    return out


def test_delta(y,z,b,c,g):
    # Compare paired hits at the same global per-class quota using prefix sign flips.
    x=fixed_volume(z,b);w=fixed_volume(c,b);d=((x[:,:4]&y[:,:4]).astype(int)-(w[:,:4]&y[:,:4])).sum(1)
    idx=np.unique(g,return_inverse=True)[1].reshape(-1);sums=np.bincount(idx,weights=d);sums=sums[sums!=0]
    rng=np.random.default_rng(77404);wins=0
    for _ in range(40):wins+=int(((rng.integers(0,2,(250,len(sums)))*2-1)@sums>=d.sum()).sum())
    return dict(tp=int(d.sum()),p=float((wins+1)/10001),changed_prefix=int(len(sums)))


def run(data):
    _,meta,y,g,n=cond.load(data,'outer');tau=np.array(meta['tau']);cut=dec.logit(tau);root=data/'ci29_ci33fine01'
    _,_,extra,_=archive(root,y,n,tau);u,v=extra['paired_native'],extra['paired_flip'];r=read(root/'joint_replay.json');s=r['spec']
    a,f,z,q=views(u,v,s);b=z>=cut;assert count(y,b)==r['f1'];diff=(a>=cut)!=(f>=cut)
    cats,idx=np.unique(g,return_inverse=True);assert len(cats)==1941
    folds=np.random.RandomState(SEED).permutation(len(cats))[idx.reshape(-1)]%5
    names=['margin','own','context','wrong_mirror','no_disagreement']+['permuted%02d'%i for i in range(24)]
    pred={k:np.full((len(y),4),np.nan) for k in names};fold_info=[]
    for i in range(5):
        fit_ix=folds!=i;val=~fit_ix;assert not set(g[fit_ix])&set(g[val])
        fold_info.append(dict(n=int(val.sum()),prefix=len(set(g[val])),ids=digest(n[val].tolist())))
        for j in range(4):
            x=terms(u,v,z,q,j);bad=terms(u,v,z,q,j,True);target=y[fit_ix,j]
            for k,xx in [('margin',x[:,:1]),('own',x[:,:4]),('context',x),('wrong_mirror',bad),('no_disagreement',x[:,[0,6,7,9]])]:
                pred[k][val,j]=apply(xx[val],fit(xx[fit_ix],target))
            assert np.array_equal(x[val,0].argsort(kind='stable'),pred['margin'][val,j].argsort(kind='stable'))
            for w in range(24):
                rng=np.random.default_rng(42137+1000*i+100*j+w)
                h=swap(x[fit_ix],g[fit_ix],rng);t=swap(x[val],g[val],rng)
                pred['permuted%02d'%w][val,j]=apply(t,fit(h,target))
    assert all(np.isfinite(v).all() for v in pred.values())
    # Remove the whole marginal calibrator including intercept; no change of the 25 cutoffs.
    d={k:v-pred['margin'] for k,v in pred.items()};noise=np.random.default_rng(84271).normal(size=d['context'].shape)
    d['noise']=noise*np.sqrt((d['context']**2).sum(0)/(noise**2).sum(0))
    keys=['margin','own','context','wrong_mirror','no_disagreement','permuted00','noise']
    out={k:deployment(q,s,z,d[k]) for k in keys};np.testing.assert_allclose(z,out['margin'],atol=2.e-12,rtol=0.)
    table=score(z,out,y,g,tau,4000);assert table['scores']['margin']['equal_tp']==[0,0]
    def bce(logits):return float(np.logaddexp(0.,(1-2*y[:,:4].astype(float))*logits).mean())
    table['probability_bce']={k:bce(pred[k]) for k in names};table['base_bce']=bce(z[:,:4]);table['control_quotas']=[]
    for k in names[5:]:
        w=z.copy();w[:,:4]+=d[k];table['control_quotas'].append(int(((fixed_volume(w,b)&y)[:,:4]).sum()-(b&y)[:,:4].sum()))
    table['comparison']={k:test_delta(y,out['context'],b,out[k],g) for k in keys if k!='context'}
    for key,val in out.items():
        rec=table['scores'][key];rec['strata']=ledger(val,z,y,cut,diff);rec['action_bce']=bce(val[:,:4])
        print(key,np.round(rec['f1'][::2],7),rec['equal_tp'],rec['corrected'][0],rec['harmed'][0],rec['delta_ci'][0],
              {a:r['equal_tp']['action'] for a,r in rec['strata'].items()},flush=True)
    x=table['scores']['context'];cmp=table['comparison']
    gates=dict(action=x['f1'][0]>=.7568 and x['equal_tp'][0]>=10 and x['delta_ci'][0][0]>0,
               reason=x['f1'][2]>=.505 and x['equal_tp'][1]>=0,
               ordering=all(cmp[k]['tp']>0 and cmp[k]['p']<.05 for k in ('own','wrong_mirror','permuted00','no_disagreement')),
               content=bool(x['equal_tp'][0]>np.percentile(table['control_quotas'],95) and bce(pred['context'])<bce(pred['margin'])))
    table.update(n=len(y),groups=len(cats),split=fold_info,uses_development=False,independent_test=False,gate=gates,admit=all(gates.values()),
                 scope='Exploratory prefix cross-fit on 3124. Not an independently deployed network. N1 is a negative control, not conditional independence.',
                 source=audit.sha(root/'pred.npz'),code=audit.sha(Path(__file__)),seed=SEED)
    print(gates,table['control_quotas'],table['comparison']);audit.save(data/'ci33_mir_cond.json',table)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);run(ap.parse_args().data)

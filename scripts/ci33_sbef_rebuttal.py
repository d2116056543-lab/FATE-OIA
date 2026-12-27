"""Test two post-screen explanations, without scanning deployments or fitting to evaluation labels."""
import argparse
from pathlib import Path
import numpy as np
from ci33_sbef_verify import data_part, nuisance, dec, axis, standardize, ridge, fit, check, score, audit, read
from ci33_reflection import fixed_volume


def inputs(c,r,j,tag):
    a,b=nuisance(c,j),nuisance(r,j)
    q,h=standardize(a,b)
    q=np.c_[np.ones(len(q)),q]
    h=np.c_[np.ones(len(h)),h]
    target=c['y'][:,j].astype(float)-dec.sigmoid(a[:,0])
    w=ridge(q,target)
    u,v=standardize(c['fields'][tag][:,j],r['fields'][tag][:,j])
    center=ridge(q,u)
    return h@w, u-q@center, v-h@center, target-q@w


def fit_controls(c,r):
    baseline,_=fit(c,r)
    cand={k:baseline[k] for k in ('scores','signed','unsigned')}
    def replay(d):
        w=r['views']['live'].astype(float).copy()
        w[:,0,:4]+=4*d
        w[:,1,:4]+=4*d[:,[0,1,3,2]]
        return axis.read(w[:,0],w[:,1],r['spec'])
    for tag in ('signed','unsigned'):
        rows=[inputs(c,r,j,tag) for j in range(4)]
        new=np.column_stack([off+t@ridge(x,res,False) for off,x,t,res in rows])
        np.testing.assert_allclose(replay(new),cand[tag],rtol=0.,atol=2.e-12)
        if tag=='signed':
            off,x,t,res=rows[0]
            # Remove all additional stop-dependent field columns, including both products.
            keep=[0,2,5,7]
            d=new.copy()
            d[:,0]=off+t[:,keep]@ridge(x[:,keep],res,False)
            cand['forward_only']=replay(d)
            # There is no forced sign in the fitted ridge. Negating both sides cannot change predictions.
            signs=np.array([1,-1,1,-1,1]*2)
            reverse=off+(t*signs)@ridge(x*signs,res,False)
            np.testing.assert_allclose(reverse,new[:,0],atol=2.e-12,rtol=0.)
        x=np.concatenate([rows[j][1] for j in (2,3)])
        y=np.concatenate([rows[j][3] for j in (2,3)])
        # Equal average loss per direction: doubling both sample count and penalty.
        w=np.linalg.solve(x.T@x+64*np.eye(x.shape[1]),x.T@y)
        for j in (2,3):
            new[:,j]=rows[j][0]+rows[j][2]@w
        cand[tag+'_tied']=replay(new)
    return cand


def contrast(y,base,alt,ref,groups,j):
    tp=fixed_volume(alt,base)&y
    prev=fixed_volume(ref,base)&y
    diff=tp[:,j].astype(int)-prev[:,j].astype(int)
    ix=np.unique(groups,return_inverse=True)[1].reshape(-1)
    s=np.bincount(ix,weights=diff)
    s=s[s!=0]
    rng=np.random.default_rng(332612)
    sims=(rng.integers(0,2,(10000,len(s)))*2-1)@s
    return dict(delta=int(s.sum()),prefixes=len(s),p_two_sided=(1+int((abs(sims)>=abs(s.sum())).sum()))/10001.)


def run(data,root):
    c,r=[data_part(data,root,key) for key in ('cal','outer')]
    y,g,tau=r['y'],r['group'],r['tau']
    b=r['live']>=dec.logit(tau)
    variants=fit_controls(c,r)
    result=score(r['live'],variants,y,g,tau,4000)
    original=read(root/'verified.json')
    check(original['eligible'] is False,'Original screen changed')
    for k in ['scores','signed','unsigned']:
        for field in ['equal_tp','f1','corrected','harmed']:
            check(result['scores'][k][field]==original['scores'][k][field],'Exact replay')
    details={}
    for name,anchor,j in [('forward_only','signed',0),('signed_tied','signed',2),('unsigned_tied','unsigned',2),
                          ('unsigned','scores',2),('signed','scores',2),('forward_only','scores',0)]:
        details[name+'-'+anchor]=contrast(y,b,variants[name],variants[anchor],g,j)
    result.update(contrasts=details,n=len(y),groups=len(set(g)),parent=audit.sha(root/'verified.json'),
                  code=audit.sha(Path(__file__)),sign_flip_invariant=True,
                  scope='Post-hoc pilot checks, not an eligible arm. Forward-only removes stop-related new field columns, '
                        'not the common score controls. Tied uses one shared residual coefficient after separate nuisance fits.')
    for k,row in result['scores'].items():
        print(k,row['per_label']['equal_tp'][:4],row['equal_tp'])
    print(details)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    audit.save(args.root/'rebuttal.json',run(args.data,args.root))

"""Source-matched screening of the extra information in pre-address predicate fields."""
import argparse
import json
from pathlib import Path

import numpy as np
from ci33_lift_verify import archive
from ci33_ground_verify import OWNER,ap,audit,axis,check,dec,digest,read
from ci33_mir_cond import test_delta
from ci33_verify import score
from ci33_moments import population


ID='d288a2f8b5b6e0f03fe4b450b6a31ddc0dc47fda02c5463cc89258afdce61f0b'
FIELDS=['signed','unsigned','subshuffle','location','noprod','centered']
QUERY=['train_prior','bias_only']


def data_part(data,root,key):
    source=data/'ci33_lift01';r=archive(data,source,key);m=read(root/'manifest.json');end=read(root/'COMPLETE.json')
    check(m['identity']==end['identity']==ID==digest({k:v for k,v in m.items() if k!='identity'}),'Identity')
    check(m['parent']==audit.sha(source/'COMPLETE.json') and m['weight']==read(source/'manifest.json')['weight'] and
          m['backbone']==read(source/'manifest.json')['backbone'],'Model drift')
    check(all(audit.sha(Path(__file__).with_name(k))==v for k,v in m['code'].items()),'Modified implementation')
    n=m['plan'][key];p=root/(key+'.npz');d=end['results'][key]
    events=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    check(events[0]['identity']==events[-1]['identity']==ID and events[-1]['event']=='complete' and
          [e['n'] for e in events if e['event']==key]==[5,*range(400,n,400),n],'Coverage')
    check(not list(root.glob('*.part')) and n==d['n']==len(r['names']) and d['exact'] and audit.sha(p)==d['sha'],'File')
    r.update(fields={},query={},overlap={},visual={},sbef_sha=d['sha'])
    with np.load(p,allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],r['names'])
        extras=['probe_raw','probe_kv'] if key=='outer' else []
        check(set(f.files)=={'names',*FIELDS,*QUERY,*(k+'_overlap' for k in QUERY),*extras},'Unexpected input')
        for k in FIELDS:
            v=f[k].astype(float);check(v.shape==(n,2,4,10) and np.isfinite(v).all(),'Field')
            r['fields'][k]=.75*v[:,0]+.25*v[:,1,[0,1,3,2]]
        check(not np.any(r['fields']['noprod'][...,[4,9]]),'Nonzero no-product control')
        np.testing.assert_allclose(r['fields']['signed'][...,[0,1,2,3,5,6,7,8]],
                                   r['fields']['noprod'][...,[0,1,2,3,5,6,7,8]],atol=1.e-7,rtol=0)
        for tag in QUERY:
            v=f[tag];u=f[tag+'_overlap'];check(v.shape==(n,2,25) and np.isfinite(v).all() and
                  u.shape==(n,2,21) and u.dtype==np.uint8 and u.max()<=48,'Query')
            r['query'][tag]=axis.read(v[:,0],v[:,1],r['spec'])
            r['overlap'][tag]=(.75*u[:,0]+.25*u[:,1,dec.SIDE])/48.
        for tag in extras:
            v=f[tag];check(v.shape==(n,4) and np.isfinite(v).all(),'Visual diagnostics');r['visual'][tag]=v
    return r


def nuisance(r,j):
    return np.c_[r['live'][:,j],r['z']['static'][:,j],r['live'][:,4:]]


def bins(a,x):
    # All bin cut points come from calibration. Do not use labels in the partition.
    return sum((5**j)*np.searchsorted(np.quantile(a[:,j],[.2,.4,.6,.8]),x[:,j]) for j in [0,1])


def placebo(v,boxes,g,seed):
    rng=np.random.default_rng(seed);out=v.copy();changed=0
    for b in np.unique(boxes):
        ids=np.flatnonzero(boxes==b);rng.shuffle(ids);ids=ids[g[ids].argsort(kind='stable')]
        d=np.unique(g[ids],return_counts=True)[1].max()
        # Infeasible tiny cells remain untouched and are disclosed, not moved across score bins.
        if 2*d>len(ids):continue
        donor=np.roll(ids,rng.integers(d,len(ids)-d+1));assert not (g[ids]==g[donor]).any()
        out[ids]=v[donor];changed+=len(ids)
    return out,changed


def standardize(x,t):
    mu=x.mean(0);sd=np.maximum(x.std(0),1.e-5)
    return [(v-mu).clip(-5*sd,5*sd)/sd for v in (x,t)]


def ridge(x,y,intercept=True):
    reg=np.eye(x.shape[1])*32.
    if intercept:reg[0,0]=0.
    return np.linalg.solve(x.T@x+reg,x.T@y)


def fit(c,r):
    # Two-stage residualization. The score-only arm and all fields have the very same offset.
    arms=['scores',*FIELDS,'binperm'];pred={k:np.zeros((len(r['y']),4)) for k in arms};swaps=[]
    for j in range(4):
        a,b=nuisance(c,j),nuisance(r,j);q,h=standardize(a,b);q=np.c_[np.ones(len(q)),q];h=np.c_[np.ones(len(h)),h]
        p=dec.sigmoid(a[:,0]);target=c['y'][:,j].astype(float)-p
        coef=ridge(q,target);remaining=target-q@coef;pred['scores'][:,j]=h@coef
        for k in arms[1:]:
            tag='signed' if k=='binperm' else k
            x=c['fields'][tag][:,j];t=r['fields'][tag][:,j]
            if k=='binperm':
                x,cf=placebo(x,bins(a,a),np.asarray(c['group']),7780+j)
                t,rf=placebo(t,bins(a,b),np.asarray(r['group']),7840+j);swaps.append([cf,rf])
            x,t=standardize(x,t);beta=ridge(q,x);s=x-q@beta
            pred[k][:,j]=pred['scores'][:,j]+(t-h@beta)@ridge(s,remaining,False)
    v=r['views']['live'].astype(float);out={}
    for k,d in pred.items():
        # Fixed first-order conversion at p=0.5. The common score-only model includes an intercept.
        w=v.copy();w[:,0,:4]+=4*d;w[:,1,:4]+=4*d[:,[0,1,3,2]]
        out[k]=axis.read(w[:,0],w[:,1],r['spec'])
        np.testing.assert_allclose(out[k][:,:4],r['live'][:,:4]+4*d,atol=2.e-12,rtol=0)
    return out,swaps


def concordance(c,r,scores):
    y=r['y'];t=dec.logit(r['tau']);g=np.asarray(r['group']);b=r['live']>=t;other=r['z']['static']>=t
    labels=['all','silent','marked','predicted_silent','predicted_marked'];rows={}; keys=list(scores)
    for j in range(4):
        a=nuisance(c,j);v=nuisance(r,j);cell=bins(a,v);agree=b[:,j]==other[:,j]
        own=np.where(OWNER==j)[0]+4;quiet=~y[:,own].any(1);pred=~b[:,own].any(1)
        x=np.column_stack([scores[k][:,j] for k in keys]);m={name:np.zeros(len(keys)) for name in labels}
        n={name:0 for name in labels};used=np.zeros(len(y),bool)
        for box in np.unique(cell):
            for bit in [False,True]:
                sel=agree&(b[:,j]==bit)&(cell==box);p=np.flatnonzero(sel&y[:,j]);q=np.flatnonzero(sel&~y[:,j])
                if not len(p) or not len(q):continue
                i,h=np.where(g[p,None]!=g[q]);i,h=p[i],q[h];used[i]=used[h]=True
                win=.5+.5*np.sign(x[i]-x[h]);slices=[np.ones(len(i),bool),quiet[i]&quiet[h],~quiet[i]&~quiet[h],
                                                     pred[i]&pred[h],~pred[i]&~pred[h]]
                for name,mask in zip(labels,slices):n[name]+=int(mask.sum());m[name]+=win[mask].sum(0)
        rows[j]=dict(images=int(used.sum()),pairs=n,ranking={name:dict(zip(keys,(m[name]/n[name]).tolist())) if n[name] else None for name in labels})
    return rows


def probe_ledger(r,z):
    y=r['y'];cut=dec.logit(r['tau']);live=r['live']>=cut;fixed=r['z']['static']>=cut;pred=z>=cut
    equal=live[:,:4]==fixed[:,:4];wrong=live[:,:4]!=y[:,:4];changed=live[:,:4]!=pred[:,:4]
    side=np.arange(4)[None,:]>=2;quiet=np.stack([~y[:,4:][:,OWNER==j].any(1) for j in range(4)],1)
    obs=np.stack([~live[:,4:][:,OWNER==j].any(1) for j in range(4)],1)
    rows={}
    for k,use in [('common',equal),('different',~equal),('silent',quiet&side),('marked',~quiet&side),
                  ('predicted_silent',obs&side),('predicted_marked',~obs&side)]:
        rows[k]=dict(errors=int((wrong&use).sum()),fix=int((changed&wrong&use).sum()),harm=int((changed&~wrong&use).sum()))
    return rows


def query_details(r,z,k):
    y=r['y'];cut=dec.logit(r['tau']);b=r['live']>=cut;p=z>=cut
    support=y[:,13:19].reshape(-1,2,3).any(-1);restriction=y[:,19:].reshape(-1,2,3).any(-1)
    sides=y[:,2:4];old=b[:,2:4];new=p[:,2:4]; result={}
    for tag,where in [('reported_support_fn',support&sides&~old),('pure_restriction_fp',~support&restriction&~sides&old),
                      ('unreported_error',~support&~restriction&(sides!=old))]:
        result[tag]=dict(n=int(where.sum()),fixed=int((where&(sides==new)).sum()))
    # Raw reason indices 5:9 form the obstacle group; do not assign subcategories from the legacy display YAML.
    m=y[:,9:13].any(1)&~y[:,7:9].any(1)&y[:,1]&~b[:,1]
    result['stop_obstacle_only_fn']=dict(n=int(m.sum()),fixed=int((m&p[:,1]).sum()))
    result['overlap']=r['overlap'][k].mean(0).tolist()
    result['overlap_mean']=float(r['overlap'][k].mean())
    for label,ids in [('support',range(13,19)),('restriction',range(19,25))]:
        result[label+'_ap']=[float(np.mean([ap(y[:,i],q[:,i]) for i in ids])) for q in (r['live'],z)]
    return result


def training_roles(data):
    y=population(data,'development');assert y.shape==(16082,25)
    counts=y[:,4:].astype(int).T@y[:,:4].astype(int);pos=y[:,4:].sum(0)
    return dict(n=len(y),reason_positive=pos.tolist(),action_cooccurrence=counts.tolist(),
                role=OWNER.tolist(),aligned=[float(counts[k,j]/pos[k]) for k,j in enumerate(OWNER)],
                scope='16,082 training labels only; no exact natural-language names are implied by correlations.')


def verify(data,root):
    c,r=[data_part(data,root,k) for k in ['cal','outer']]
    check(not set(c['group'])&set(r['group']) and len(set(r['group']))==1941,'Group overlap')
    field,changed=fit(c,r);full={**field,**r['query']};y=r['y'];live=r['live'];tau=r['tau'];b=live>=dec.logit(tau)
    result=score(live,full,y,r['group'],tau,4000);check(abs(result['baseline']['f1'][0]-.7541112320177645)<1.e-12,'Baseline')
    contrast={k:test_delta(y,full['signed'],b,z,r['group']) for k,z in field.items() if k!='signed'}
    diagnostics={k:probe_ledger(r,z) for k,z in full.items()};details={k:query_details(r,full[k],k) for k in QUERY}
    signals={'live':live,**field,**r['visual']}
    for k in FIELDS:signals['increment_'+k]=field[k]-field['scores']
    ranks=concordance(c,r,signals);s=result['scores']['signed'];base=result['baseline']['f1']
    fg=dict(gain=s['equal_tp'][0]>=5,over_scores=contrast['scores']['tp']>0,
            controls=all(contrast[k]['tp']>=3 and contrast[k]['p']<.05 for k in ['unsigned','subshuffle','binperm']))
    def passed(x):return x['f1'][0]>base[0] and x['f1'][2]>base[2] and x['equal_tp'][0]>=5 and x['equal_tp'][1]>=2
    qg={k:passed(result['scores'][k]) for k in QUERY}
    result.update(identity=ID,n=len(y),groups=len(set(r['group'])),code=audit.sha(Path(__file__)),
                  files=[c['sbef_sha'],r['sbef_sha']],swapped=changed,contrast=contrast,ledger=diagnostics,
                  query=details,ranks=ranks,field_gates=fg,query_gates=qg,training_roles=training_roles(data),
                  eligible=all(fg.values()) or any(qg.values()),
                  scope='Diagnostic only. 1312 fit; 3124 prefix-held-out. No read of the 4572 labels. '
                        'Bin permutations are placebo controls only, not deployed. Per-view projections are probes, not a trained '
                        'integrated energy head. Neighbor pairs are dependent. A weak spatial-mean probe does not bound a backbone.')
    for k,t in result['scores'].items():
        print(k,np.round(t['f1'][::2],7),t['equal_tp'],t['corrected'],t['harmed'],diagnostics[k]['common'])
    print('Contrasts',contrast,'gates',fg,qg);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();audit.save(args.root/'verified.json',verify(args.data,args.root))

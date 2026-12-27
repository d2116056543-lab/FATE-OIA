"""Verify the probe independently, and measure out-of-prefix incremental information."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
from ci33_full_verify import read, check, digest, audit, dec, cond, count, axis
from ci33_witness_verify import archive
from ci33_reflection import views, ledger
from ci33_verify import score
from ci33_moments import SETS
from ci33_mir_cond import test_delta


ARMS=['top','conditional_sham','permuted','global','contrast']


def predictions(data,root):
    m=read(root/'manifest.json');e=read(root/'COMPLETE.json');plan=m['plan']
    check(m['identity']==e['identity']==digest({k:v for k,v in m.items() if k!='identity'}),'Invalid manifest')
    check(plan['arms']==ARMS and plan['topk']==48 and plan['layer']==7 and plan['epochs']==1 and plan['batch']==30
          and plan['mirror']==.25 and plan['seed']==330721 and plan['lr']==.003 and plan['wd']==.01
          and not any(plan[k] for k in ('backbone_cache','task_checkpoint','test_used')),'Protocol drift')
    check(e['n']==11646 and m['archive']==audit.sha(data/'ci33_local_rgb.json') and
          m['public']==audit.sha(data/'dinov2_vits14_reg4_pretrain.pth') and
          m['code']==audit.sha(Path(__file__).with_name('ci33_mid_probe.py')),'Provenance')
    check(set(e['files'])=={'fit.pth','cal.npz','outer.npz'} and not list(root.glob('*.part')) and
          all(audit.sha(root/k)==v for k,v in e['files'].items()),'Missing predictions')
    trace=[json.loads(l) for l in (root/'events.jsonl').read_bytes().splitlines()]
    check(any(x['event']=='fit' and x['step']==389 and x['n']==11646 for x in trace) and
          any(x['event']=='complete' and x['identity']==m['identity'] for x in trace),'No complete fit')
    src=read(data/'ci27_scan01/data.json');train=src['names'];all_names=set(train);used=set();parts={}
    for tag,size in (('cal',1312),('outer',3124)):
        _,meta,y,g,names=cond.load(data,tag)
        with np.load(root/(tag+'.npz'),allow_pickle=False) as f:
            ix={name:i for i,name in enumerate(f['names'])}
            check(len(ix)==len(f['names'])==size and set(ix)==set(names) and not set(ix)&used and
                  str(f['identity'])==m['identity'],'Invalid population')
            order=[ix[k] for k in names];used.update(ix);pred=f['logits'][order].astype(float);ol=f['overlap'][order]
        check(pred.shape==(size,5,2,21) and ol.shape==(size,5,21) and np.isfinite(pred).all() and
              (ol>=0).all() and (ol<=48).all(),'Invalid probe output')
        p=.75*dec.sigmoid(pred[:,:,0])+.25*dec.sigmoid(pred[:,:,1][:,:,dec.SIDE])
        parts[tag]=(p,ol,y,g,names,meta)
    ids=[i for i,n in enumerate(train) if n not in used];random.Random(330721).shuffle(ids)
    check(len(ids)==11646 and used<=all_names and digest(ids)==m['fit_order'],'Fit membership')
    groups=[{Path(train[i]).stem.split('_')[0] for i in ids},set(parts['cal'][3]),set(parts['outer'][3])]
    check(all(not (a&b) for j,a in enumerate(groups) for b in groups[j+1:]),'Source contamination')
    return m,parts


def ap(y,s):
    i=np.argsort(-s,kind='stable');ends=np.r_[np.flatnonzero(np.diff(s[i])),len(y)-1]
    hits=y[i].cumsum()[ends]
    return float((np.diff(np.r_[0,hits])*hits/(ends+1)).sum()/max(1,hits[-1]))


def probe_metrics(p,overlap,y,g):
    # Conditional AP uses the true action only for stratified evaluation, never for inference.
    r=y[:,4:]
    owner=np.asarray([next(k[0] for k in SETS if j in k[1:]) for j in range(4,25)])
    out={};uniq,index=np.unique(g,return_inverse=True);index=index.reshape(-1)
    rng=np.random.default_rng(44972);weights=rng.poisson(1.,size=(600,len(uniq))).astype(np.float32)
    paired=[]
    for k,label in enumerate(ARMS):
        s=p[:,k];aps=[];within=[];rep=np.zeros(len(weights))
        for j in range(21):
            t=r[:,j];v=s[:,j];aps.append(ap(t,v));w=0.;valid=0
            for side in (False,True):
                mask=y[:,owner[j]]==side;positive=int(t[mask].sum())
                if 0<positive<mask.sum():w+=positive*ap(t[mask],v[mask]);valid+=positive
            within.append(w/max(1,valid))
            order=np.argsort(-v,kind='stable');end=np.r_[np.flatnonzero(np.diff(v[order])),len(order)-1]
            sw=weights[:,index[order]];tp=np.cumsum(sw*t[order],axis=1)[:,end]
            ranked=np.cumsum(sw,axis=1)[:,end];precision=tp/np.maximum(ranked,1)
            rep+=(np.diff(tp,prepend=0.,axis=1)*precision).sum(1)/np.maximum(tp[:,-1],1)/21.
        paired.append(rep)
        out[label]=dict(map=float(np.mean(aps)),per_predicate=aps,within_action=float(np.mean(within)),
                        conditional_ap=within,mirror_overlap=float(overlap[:,k].mean()/48),
                        by_group=[float(np.mean(aps[a:b])) for a,b in [(0,9),(9,15),(15,21)]])
    for k,label in enumerate(ARMS):
        out[label]['top_minus_this_ci']=np.percentile(paired[0]-paired[k],[2.5,97.5]).tolist()
    return dict(n=len(p),prefixes=len(uniq),positives=r.sum(0).tolist(),prevalence=float(r.mean()),scores=out)


def fit(x,y):
    mean=x.mean(0);sd=np.maximum(.05,x.std(0));h=np.c_[np.ones(len(x)),(x-mean)/sd];b=np.zeros(h.shape[1])
    reg=np.eye(len(b))*24.;reg[0,0]=0
    for _ in range(40):
        p=dec.sigmoid(h@b);step=np.linalg.solve((h.T*(p*(1-p)))@h+reg,h.T@(p-y)+reg@b);b-=step
        if np.linalg.norm(step)<1.e-9:break
    check(np.isfinite(b).all() and np.linalg.norm(step)<1.e-7,'Logistic fit')
    return lambda q:(q-mean)/sd@b[1:]+b[0]


def diagnostic(data,part):
    p,_,y,g,names,meta=part;root=data/'ci29_ci33fine01';tau=np.asarray(meta['tau']);cut=dec.logit(tau)
    _,_,rec,_=archive(root,y,names,tau);s=read(root/'joint_replay.json')['spec']
    a,b,z,q=views(rec['paired_native'],rec['paired_flip'],s);dis=(a>=cut)!=(b>=cut)
    check(count(y,z>=cut)==read(root/'joint_replay.json')['f1'],'Pilot mismatch')
    keys,idx=np.unique(g,return_inverse=True);fold=np.random.RandomState(13051).permutation(len(keys))[idx.reshape(-1)]%5
    out={'base':z};errors={};pred={k:np.full(y.shape,np.nan) for k in ['margin',*ARMS]};rows=[]
    for i in range(5):
        val=fold==i;tr=~val;check(not set(g[val])&set(g[tr]),'Fold leakage')
        rows.append(dict(n=int(val.sum()),prefixes=len(set(g[val])),order=digest(names[val].tolist())))
        for j in range(25):
            # Test information beyond the owner's existing action and condition scores.
            owner=next(row for row in SETS if j in row)
            old=z[:,list(owner)] if j<4 else z[:,[j,owner[0]]]
            cols=np.array(owner[1:] if j<4 else (j,))-4
            pred['margin'][val,j]=fit(old[tr],y[tr,j])(old[val])
            for k,name in enumerate(ARMS):
                h=np.column_stack((old,dec.logit(np.clip(p[:,k,cols],1.e-6,1.-1.e-6))))
                pred[name][val,j]=fit(h[tr],y[tr,j])(h[val])
    for name,v in pred.items():
        check(np.isfinite(v).all(),'Unassigned prediction');loss=np.logaddexp(0.,np.where(y,-v,v))
        errors[name]=[float(loss[:,:4].mean()),float(loss[:,4:].mean())]
        if name!='margin':
            edited=q+v-pred['margin'];out[name]=axis.read(edited,edited[:,dec.PI],s)
    table=score(z,out,y,g,tau,4000);comparisons={}
    for k,v in out.items():
        entry=table['scores'][k];entry['strata']=ledger(v,z,y,cut,dis)
        comparisons[k]=test_delta(y,out['top'],z>=cut,v,g)
        print(k,entry['f1'][::2],entry['equal_tp'],entry['corrected'],entry['harmed'],entry['delta_ci'][0],flush=True)
    return dict(n=len(y),prefixes=len(keys),folds=rows,conditional_bce=errors,diagnostic=table,vs_top=comparisons,
                scope='Nested features with five prefix-held-out fits on pilot logits; not the deployed bridge or a new checkpoint.')


def run(data,root):
    m,parts=predictions(data,root);report={}
    for tag,part in parts.items():
        report[tag]=probe_metrics(*part[:4]);print(tag,[(k,v['map'],v['within_action']) for k,v in report[tag]['scores'].items()],flush=True)
    report.update(identity=m['identity'],source=audit.sha(root/'COMPLETE.json'),verifier=audit.sha(Path(__file__)),
                  evidence=diagnostic(data,parts['outer']),uses_development=False,independent_test=False)
    audit.save(root/'verified.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    run(**vars(parser.parse_args()))

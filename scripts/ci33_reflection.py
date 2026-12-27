"""Paired, label-free view strata and a longitudinal error ledger. No tuning."""
import argparse
from pathlib import Path
import numpy as np
from ci33_full_verify import RUN,ID,axis,dec,audit,count,check,read,decode,cond,digest
from ci33_witness_verify import archive


def views(u,v,s):
    native=axis.read(u,u[:,dec.PI],s);mirror=axis.read(v[:,dec.PI],v,s)
    live=axis.read(u,v,s);raw=dec.signed_readout(u,v,s['edges'],s['prior'],mode='mirror_only')
    check(np.isfinite([native,mirror,live,raw]).all(),'Nonfinite logits')
    return native,mirror,live,raw


def fixed_volume(z,b):
    order=np.argsort(-z,axis=0,kind='stable');out=np.zeros_like(b)
    for j,c in enumerate(b.sum(0)):out[order[:int(c),j],j]=True
    np.testing.assert_array_equal(out.sum(0),b.sum(0));return out


def ledger(z,ref,y,cut,disagree):
    b=ref>=cut;p=z>=cut;eq=fixed_volume(z,b);stats={};gains=[]
    for label,mask in [('agree',~disagree),('split',disagree)]:
        def num(v):return np.count_nonzero(v&mask,axis=0)
        valid=b==y;good=p==y;fixed=num(~valid&good);hurt=num(valid&~good)
        gain=num(eq&y)-num(b&y);gains.append(gain)
        def pack(m):return dict(action=int(m[:4].sum()),reason=int(m[4:].sum()),each=m.tolist())
        stats[label]=dict(bits=pack(num(np.ones_like(y))),errors=pack(num(~valid)),corrected=pack(fixed),harmed=pack(hurt),
                          net=pack(fixed-hurt),equal_tp=pack(gain),positive_shift=pack(num(eq)-num(b)))
    np.testing.assert_array_equal(sum(gains),(eq&y).sum(0)-(b&y).sum(0))
    return stats


def analyze(y,s,u,v):
    native,mirror,live,raw=views(u,v,s);cut=dec.logit(s['tau']);disagree=(native>=cut)!=(mirror>=cut)
    p=live>=cut;wrong=p!=y;both=((native>=cut)!=y)&((mirror>=cut)!=y)
    base=raw.copy();base[:,4:]=live[:,4:]
    def num(x):return [int(x[:,:4].sum()),int(x[:,4:].sum())]
    return dict(f1=count(y,p),views=[count(y,m>=cut) for m in (native,mirror)],errors=num(wrong),
                both_wrong=num(both),both_wrong_left=num(both&wrong),agree_correct_lost=num(~disagree&~both&wrong),
                split=num(disagree),split_wrong=num(disagree&wrong),native_to_fused=ledger(live,native,y,cut,disagree),
                action_message=ledger(live,base,y,cut,disagree),
                final_error_per_label=wrong.sum(0).tolist(),same_error_per_label=(wrong&both).sum(0).tolist()),live,disagree


def run(data):
    _,m,y,g,n=cond.load(data,'outer');a=data/'ci29_ci33fine01';tau=np.asarray(m['tau'])
    _,_,q,_=archive(a,y,n,tau);r=read(a/'joint_replay.json');s=r['spec']
    pilot,_,_=analyze(y,s,q['paired_native'],q['paired_flip']);check(pilot['f1']==r['f1'],'Pilot drift')
    _,meta,y,g,n=cond.load(data,'development');root=data/RUN
    manifest=read(root/'manifest.json');e=read(root/'COMPLETE.json')
    check(ID==manifest['identity']==e['identity']==digest({k:v for k,v in manifest.items() if k!='identity'}) and
          e['best']['epoch']==12 and len(n)==4572 and len(set(n))==4572 and meta['tau']==manifest['tau'],'Identity')
    epochs={};bits=[];hashes={};allz=[];flags=[];cut=dec.logit(meta['tau'])
    for i in range(1,13):
        path=root/('epoch_%02d.npz'%i);hashes[path.name]=audit.sha(path);h=e['history'][i-1]
        check(hashes[path.name]==h['pred'] and h['epoch']==i and h['n']==16082,'Source')
        with np.load(path,allow_pickle=False) as f:
            ref,_,spec=decode(f,manifest,y,n);stats,z,d=analyze(y,spec,f['z'],f['flip'])
        np.testing.assert_array_equal(z,ref);check(h['scores']==stats['f1'],'Epoch mismatch')
        epochs[str(i)]=stats;bits.append(z>=cut);allz.append(z);flags.append(d)
    check(epochs['12']['f1']==e['scores'],'Final score changed')
    ok=np.stack(bits)==y;wrong=~ok[-1];details={}
    for i in (2,4,8,10):
        anchor=ok[i-1];later=ok[i:];repairs=(~anchor)&later[0]&later[-1];persistent=(~anchor)&later.all(0)
        stable_wrong=(~anchor)&(~later).all(0);never_split=~np.stack(flags[i-1:]).any(0)
        details[str(i)]=dict(first_repair_survived=repairs.sum(0).tolist(),unbroken_repair=persistent.sum(0).tolist(),
            always_wrong=stable_wrong.sum(0).tolist(),always_wrong_views_agree=(stable_wrong&never_split).sum(0).tolist(),
            late_regression=(anchor&wrong).sum(0).tolist(),anchor_to_final=ledger(allz[-1],allz[i-1],y,cut,flags[i-1]))
    report=dict(development_only=True,fit=16082,n=len(n),identity=ID,source=hashes,verifier=audit.sha(Path(__file__)),
                outer=pilot,epochs=epochs,anchor=details)
    audit.save(data/'ci33_reflection.json',report)
    for k,x in [('outer',pilot),('development',epochs['12'])]:
        print(k,{j:x[j] for j in ['f1','errors','both_wrong_left','agree_correct_lost','split','split_wrong','same_error_per_label']})
        for mode in ('native_to_fused','action_message'):
            print(mode,{q:[f[u]['action'] for u in ('corrected','harmed','equal_tp')] for q,f in x[mode].items()})
    for k,d in details.items():print('since',k,{j:sum(v[:4]) for j,v in d.items() if isinstance(v,list)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);run(p.parse_args().data)

"""Disentangle left/right annotation, reporting, refinement and signed-message failure."""
import argparse
from pathlib import Path
import numpy as np

from ci33_ground_verify import load, audit, read, dec, check, count, OWNER, SIGN
import ci33_revoke as revoke


def measure(y,b):
    tp=(y&b).sum(0);fp=(~y&b).sum(0);fn=(y&~b).sum(0)
    return dict(tp=tp.tolist(), fp=fp.tolist(), fn=fn.tolist(),
                f1=(2*tp/np.maximum(2*tp+fp+fn,1)).tolist())


def path_report(a,spec,root,part):
    z=a['live'];target=a['y'][:,2:4];cut=dec.logit(a['tau']);stats=a['stats']
    with np.load(root/(part+'.npz'),allow_pickle=False) as f:
        ix={k:i for i,k in enumerate(f['names'])};idx=[ix[k] for k in a['names']]
        v=f['views'][idx].astype(float);field=f['field'][idx].astype(float)
    no_msg=dec.combine(v[:,0],v[:,1]);early=dec.combine(field[:,0],field[:,1])
    edge=np.array(spec['edges']);w=edge[OWNER,np.arange(21)]
    check(np.all(np.sign(w)==SIGN),'Unexpected edge signs')
    vote=-np.log1p(-a['prob'])*w
    by_owner=(OWNER[:,None]==np.arange(4)).astype(float)
    np.testing.assert_allclose(no_msg+vote@by_owner,z[:,:4],rtol=1.e-8,atol=1.e-8)
    stage={k:x[:,2:4]>=cut[2:4] for k,x in dict(early_no_message=early,early=a['early'],local=no_msg,live=z).items()}
    err=stage['live']!=target
    def group(b):
        return np.stack([b[:,9:15].reshape(-1,2,3),b[:,15:21].reshape(-1,2,3)],2)
    real=group(a['y'][:,4:]);reported=group(z[:,4:]>=cut[4:]);prob=group(a['prob'])
    sup,rest=real.any(-1).transpose(2,0,1)
    strata=dict(support=sup&~rest,both=sup&rest,restriction=rest&~sup,silent=~(sup|rest))
    check((sum(m.astype(int) for m in strata.values())==1).all(),'Partition')
    result=dict(samples=len(z),sources=len(set(a['group'])),stages={k:measure(target,b) for k,b in stage.items()},errors={},loo={})
    for key,mask in strata.items():
        for name,positive in [('fp',False),('fn',True)]:
            m=mask&err&(target==positive);pole=int(not positive)
            label=real[:,:,pole];bit=reported[:,:,pole];p=prob[:,:,pole]
            caught=(label&bit).any(-1);available=label.any(-1)
            row=dict(n=int(m.sum()),marked=int((m&available).sum()),reported_correct=int((m&caught).sum()),
                     missed_all=int((m&available&~caught).sum()),raw_above_03=int((m&(label&(p>.30)).any(-1)).sum()),
                     other_side_of_sign=int((m&reported[:,:,1-pole].any(-1)).sum()))
            for k,b in stage.items():row['right_before_'+k]=int((m&(b==target)).sum())
            for label_name,m2 in [('reported',m&caught),('unreported',m&available&~caught),('unmarked',m&~available)]:
                # Last transition into the final error, starting from the unmessaged global prediction.
                msg=m2&(stage['local']==target)
                detail=m2&~msg&(stage['early_no_message']==target)
                persistent=m2&~msg&~detail
                row[label_name]=[int(q.sum()) for q in (persistent,detail,msg)]
                check(sum(row[label_name])==m2.sum(),'Path accounting')
            check(row['reported_correct']+row['missed_all']==row['marked'],'Annotation accounting')
            result['errors'][key+'_'+name]=row
    check(sum(v['n'] for v in result['errors'].values())==err.sum(),'Error accounting')
    # One-at-a-time deletions, never add these finite effects to simulate joint deletion.
    for k,d in dict(message=vote,direct=stats[...,9],query=stats[...,10],condition=stats[...,9]+stats[...,10],
                    both=stats[...,9]+stats[...,10]+vote).items():
        impact=group(d);removed=z[:,2:4,None,None]-impact
        alt=removed>=cut[None,2:4,None,None];after=alt!=target[:,:,None,None]
        fix=err[:,:,None,None]&~after;harm=~err[:,:,None,None]&after
        result['loo'][k]=dict(any_fix=int(fix.any((2,3)).sum()),any_harm=int(harm.any((2,3)).sum()),
            unique_fix_no_report=int((fix.any((2,3))&strata['silent']).sum()),
            fix_unmarked=int((fix&~real).sum()),fix_marked=int((fix&real).sum()),
            harm_unmarked=int((harm&~real).sum()),harm_marked=int((harm&real).sum()),
            fix_low=int((fix&(prob<=.3)).sum()),harm_low=int((harm&(prob<=.3)).sum()),
            abs_mean=float(abs(impact).mean()))
    return result


def rollback(data):
    root=data/revoke.RUN
    rows,spec,e,z,y,g,tau,_=revoke.checked(data,root);cut=dec.logit(tau)
    early,change,arms=revoke.features(rows,spec,z,tau);ok=(early>=cut[2:4])==y[:,2:4]
    keys,idx=np.unique(g,return_inverse=True)
    folds=np.random.RandomState(revoke.PLAN['seed']).permutation(len(keys))[idx.reshape(-1)]%5
    ref=read(root/'revoke.json');results={}
    for name,x in arms.items():
        prob=np.full_like(early,np.nan)
        for i in range(5):
            tr=folds!=i;p,_=revoke.probability(x,ok,tr[:,None]&change);prob[~tr]=p[~tr]
        m=change&(prob>=revoke.PLAN['threshold']);b=z>=cut;bit=b.copy()
        bit[:,2:4]=np.where(m,early>=cut[2:4],b[:,2:4]);t=y[:,2:4]
        check(count(y,bit)==ref['details'][name]['f1'],'Rollback replay')
        b=b[:,2:4];bit=bit[:,2:4]
        row=dict(won_tp=(~b&bit&t).sum(0).tolist(),lost_tp=(b&~bit&t).sum(0).tolist(),
                 won_tn=(b&~bit&~t).sum(0).tolist(),lost_tn=(~b&bit&~t).sum(0).tolist(),
                 before=measure(t,b),after=measure(t,bit))
        check(sum(row['won_tp']+row['won_tn'])==ref['details'][name]['fixed'] and
              sum(row['lost_tp']+row['lost_tn'])==ref['details'][name]['harm'],'Flip replay')
        results[name]=row
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);data=parser.parse_args().data
    root=data/'ci33_ground01';spec=read(root/'manifest.json')['spec']
    result={key:path_report(load(data,root,key),spec,root,key) for key in ('outer','cal')}
    result.update(rollback=rollback(data),code=audit.sha(Path(__file__)),source=audit.sha(root/'COMPLETE.json'),
                  scope='Diagnostic only. Unmarked is not absent. LOO is a separate deletion for each predicate, not a joint oracle.',
                  path_order=['wrong at all three stages','last error at detail','last error at signed message'])
    audit.save(root/'failure_ledger.json',result)
    print('ROLLBACK',result['rollback']['predicate'])
    for k in ('outer','cal'):
        for label,row in result[k]['errors'].items():
            print(k,label,row['n'],row['reported'],row['unreported'],row['unmarked'])
        print(k,result[k]['loo']['both'])

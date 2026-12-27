"""Observed predicate collisions and signed writeback effects on the fixed pilot split."""
import argparse
from pathlib import Path
import numpy as np
from ci33_veto import SETS, load_pilot, population, audit, dec


def cells(y, a, rs):
    v=y[:,rs]@(1<<np.arange(len(rs)))
    return v,np.bincount(2*v+y[:,a],minlength=2<<len(rs)).reshape(-1,2)


def examine(train,y,g,raw,final,tau):
    before=raw>=dec.logit(tau); after=final>=dec.logit(tau)
    table=audit.evaluate(y,after,dec.sigmoid(final),before)
    rows=[]
    for a,*rs in SETS:
        _,fit=cells(train,a,rs);idx,hold=cells(y,a,rs)
        q=(fit[:,1]+.5)/(fit.sum(1)+1.)
        labels=y[:,a];prior=train[:,a].mean();error=after[:,a]!=labels
        was=before[:,a]!=labels
        rec=dict(fit=fit.tolist(),outer=hold.tolist(),
                 fit_fraction_explained=float(np.average((q-prior)**2,weights=fit.sum(1))/(prior*(1-prior))),
                 eval_brier_skill=float(1.-np.mean((q[idx]-labels)**2)/np.mean((prior-labels)**2)),
                 eval_unseen_patterns=int((fit.sum(1)[idx]==0).sum()),
                 equal_tp=table['per_label']['equal_tp'][a])
        for tag,mask in [('empty',idx==0),('reported',idx!=0),('all',idx>=0)]:
            z=hold.copy();z[np.unique(idx[~mask])]=0
            assert z.sum()==mask.sum()
            # Count eligible opposite-label pairs exactly, excluding same-prefix pairs.
            _,group=np.unique(g[mask],return_inverse=True)
            group=group.reshape(-1)*len(z)+idx[mask]
            shared=np.bincount(group*2+labels[mask],minlength=(int(group.max())+1)*2).reshape(-1,2)
            rec[tag]=dict(n=int(mask.sum()),pos=int((mask&labels).sum()),
                minority_count=int(z.min(1).sum()),pairs=int(z.prod(1).sum()-shared.prod(1).sum()),
                corrected=int((mask&was&~error).sum()),harmed=int((mask&~was&error).sum()),
                errors=int((mask&error).sum()),fn=int((mask&labels&error).sum()))
        assert rec['all']['pairs']==rec['empty']['pairs']+rec['reported']['pairs']
        rows.append(rec)
    return rows


def run(data):
    (_,raw,final,_),y,g,n,tau=load_pilot(data);train=population(data,'outer')
    assert len(train)==11646 and len(y)==len(n)==3124 and len(set(g))==1941
    rows=examine(train,y,g,raw,final,tau)
    for i,row in enumerate(rows):print(i,'skill',round(row['eval_brier_skill'],4),row['empty'],row['reported'])
    audit.save(data/'ci33_exception_audit.json',dict(actions=rows,fit=len(train),n=len(n),groups=len(set(g)),
        code=audit.sha(Path(__file__)),pred=audit.sha(data/'ci29_ci33fine01'/'pred.npz'),
        observed_label_diagnostic_only=True,uses_test=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);run(**vars(p.parse_args()))

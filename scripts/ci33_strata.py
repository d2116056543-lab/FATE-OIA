"""Read-only label ambiguity and task-specific ordering diagnostics. No score fitting."""
import argparse
from pathlib import Path
import numpy as np
import ci30_audit as audit
import ci33_conditional as cond
from ci33_moments import SETS,population
from ci33_identify import groupings


def ambiguity(y):
    result=[]
    for group in SETS:
        j,*ids=group
        bit=y[:,ids]@(1<<np.arange(len(ids)))
        table=np.bincount(2*bit+y[:,j],minlength=2<<len(ids)).reshape(-1,2)
        least=int(table.min(1).sum())
        mixed=table.min(1)>0
        result.append(dict(action=j,ids=ids,action_positives=int(y[:,j].sum()),min_errors=least,
                      empty=table[0].tolist(),mixed_rows=int(table[mixed].sum()),
                      nonempty_min_errors=int(table[1:].min(1).sum()),patterns=int((table.sum(1)>0).sum())))
    return result


def same_side(y,g,margin,versions):
    i,j,masks=groupings(y,margin,g)
    r=np.stack([y[:,group[1:]] for group in SETS[2:]],1).reshape(-1,6)
    diff=(r[i]!=r[j]).sum(1);masks['equal']=(diff==0)
    masks['equal_empty']=(diff==0)&~r[i].any(1);masks['equal_positive']=(diff==0)&r[i].any(1)
    masks['different']=diff>0
    result={}
    for name,flt in masks.items():
        wins={}
        for k,m in versions.items():
            d=m.ravel()[i[flt]]-m.ravel()[j[flt]]
            wins[k]=float(.5+.5*np.sign(d).mean()) if len(d) else None
        result[name]=dict(n=int(flt.sum()),images=len(np.unique(np.r_[i[flt],j[flt]]//2)),rates=wins)
    return result


def describe(data):
    output={}
    for split in ('outer','development'):
        x,m,y,g,_=cond.load(data,split);o=cond.observe(x,m);b=o['margin']>=0
        train=population(data,split);sides=o['margin'][:,2:4];cell=[]
        for j,*ids in SETS:
            empty=~y[:,ids].any(1)
            def count(mask):
                return dict(n=int(mask.sum()),positives=int(y[mask,j].sum()),fp=int((b[mask,j]&~y[mask,j]).sum()),
                            fn=int((~b[mask,j]&y[mask,j]).sum()))
            cell.append(dict(empty=count(empty),nonempty=count(~empty)))
        info=dict(fit_n=len(train),train=ambiguity(train),eval_n=len(y),eval_truth=ambiguity(y),
                  parent_errors=cell,near=same_side(y,g,sides,{'parent':sides}))
        output[split]=info
        print(split,'fit',info['train'],'errors',cell,'pairs',info['near']['equal'],info['near']['equal_empty'])
    audit.save(data/'ci33_strata.json',output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    describe(p.parse_args().data)

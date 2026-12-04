"""Estimate when a proposed action flip helps from disjoint calibration images."""
import argparse
import json
from pathlib import Path

import numpy as np

from .vetra_probe_fit import cpu, data, score


def events(t):
    base, new, swap = [cpu(t[k]) for k in ("base","selected","substituted")]
    y = cpu(t["y"][:,:4])
    i, c = np.nonzero((base >= 0) != (new >= 0))
    positive = new[i,c] >= 0
    support = (new-swap)[i,c] * (2*positive.astype(int)-1)
    x = np.stack([c,positive,np.abs(base[i,c]),support],axis=1)
    return base>=0, y, i, c, x


def strata(x, design, cut):
    key = x[:,0].astype(int)*2+x[:,1].astype(int)
    if design=="direction":
        return key
    feature = x[:,2] if design=="margin" else x[:,3]
    return key*2+(feature>=cut)


def learn(x, correct, base, y, design):
    cut = float(np.median(x[:,2 if design=="margin" else 3])) if len(x) else 0.
    keys=strata(x,design,cut)
    # A flipped bit exchanges FP/FN asymmetrically under class F1.
    f1=2*(base&y).sum(0)/np.maximum(1,base.sum(0)+y.sum(0))
    decisions={}
    for key in np.unique(keys):
        mask=keys==key
        c,d=x[mask][0,:2].astype(int)
        prob=(correct[mask].sum()+4)/(mask.sum()+8)
        decisions[int(key)]=bool(prob > (f1[c]/2 if d else 1-f1[c]/2))
    return dict(design=design,cut=cut,decisions=decisions)


def accept(x, model):
    return np.array([model["decisions"].get(int(k),False) for k in strata(x, model["design"],model["cut"])],bool)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--test",action="store_true")
    args=p.parse_args()
    state=args.root/"flip_locked.json"
    target=args.root/("flip_test.json" if args.test else "flip_audit.json")
    if target.exists() or (not args.test and state.exists()):
        raise FileExistsError(target)
    if not args.test:
        t=data(args.root,"train_calib")
        b,y,i,c,x=events(t)
        correct=~(b[i,c]==y[i,c])
        models={}
        cv={}
        for design in ("direction","margin","value"):
            pred=b.copy()
            for fold in range(4):
                held=i%4==fold
                train=np.arange(len(y))%4!=fold
                model=learn(x[~held],correct[~held],b[train],y[train],design)
                chosen=np.flatnonzero(held)[accept(x[held],model)]
                pred[i[chosen],c[chosen]]=~pred[i[chosen],c[chosen]]
            cv[design]=score(y,pred)[0]
            models[design]=learn(x,correct,b,y,design)
        cv["fixed"]=score(y,b)[0]
        winner=max(cv,key=cv.get)
        state.write_text(json.dumps(dict(cv=cv,models=models,winner=winner)),encoding="utf-8")
    saved=json.loads(state.read_text(encoding="utf-8"))
    t=data(args.root,"test" if args.test else "train_audit")
    b,y,i,c,x=events(t)
    report={"baseline":score(y,b),"winner":saved["winner"],"cv":saved["cv"],"arms":{}}
    for k,model in saved["models"].items():
        model["decisions"]={int(j):v for j,v in model["decisions"].items()}
        mask=accept(x,model)
        p=b.copy()
        p[i[mask],c[mask]]=~p[i[mask],c[mask]]
        report["arms"][k]=dict(metrics=score(y,p),fix=int(((p==y)&(b!=p)).sum()),
                               harm=int(((p!=y)&(b!=p)).sum()))
    target.write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

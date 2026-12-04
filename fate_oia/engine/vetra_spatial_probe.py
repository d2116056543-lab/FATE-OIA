"""A frozen scene prediction with signed, class-conditioned quadrant evidence."""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from .vetra_probe_fit import Probe, cpu, data, features, metrics, score


def summarize(t):
    grid=t["grid"].float().reshape(-1,9,16,768)
    quadrants=torch.stack([grid[:,a:a+4,b:b+8].mean((1,2)) for a in (0,5) for b in (0,8)],1)
    mean=grid.mean((1,2))
    return F.normalize(mean,dim=-1), F.normalize(quadrants-mean[:,None],dim=-1)


class SpatialProbe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scene=torch.nn.Linear(768,25)
        self.values=torch.nn.Linear(768,25,bias=False)
        self.address=torch.nn.Linear(768,4*25)
        torch.nn.init.zeros_(self.address.weight)
        torch.nn.init.zeros_(self.address.bias)

    def forward(self,g,x,swap=False):
        a=(self.address(g*12).reshape(-1,4,25)).softmax(1)
        v=self.values(x*12)
        if swap:
            v=v[:,[3,2,1,0]]
        return self.scene(g*12), (a*v).sum(1)


def fit(t,g,x):
    torch.manual_seed(41)
    net=SpatialProbe().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.1)
    y=t["y"].float()
    for _ in range(16):
        for i in torch.randperm(len(y),device=y.device).split(96):
            glob,local=net(g[i],x[i])
            loss=F.binary_cross_entropy_with_logits(glob+local,y[i])+F.binary_cross_entropy_with_logits(glob,y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def prepare(t,old):
    with torch.no_grad():
        reason=t["z"]-t["threshold"]+.125*old(features(t,"global"))
        a=t["base"]
        return cpu(a),cpu(reason)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--test",action="store_true")
    args=p.parse_args()
    path=args.root/("spatial_test.json" if args.test else "spatial_audit.json")
    state=args.root/"spatial_locked.pt"
    if path.exists() or (not args.test and state.exists()):
        raise FileExistsError(path)
    oldbag=torch.load(args.root/"probe_locked.pt",weights_only=False,map_location="cuda")
    assert oldbag["config"]["scales"]["global"]==.125
    old=oldbag["nets"]["global"]
    net=SpatialProbe().cuda().eval()
    if not args.test:
        t=data(args.root,"train_fit")
        net=fit(t,*summarize(t))
        del t
        t=data(args.root,"train_calib")
        a,b=prepare(t,old)
        with torch.no_grad():
            g,local=net(*summarize(t))
        v=cpu(local)
        # Calibrate only the spatial residual, around the existing frozen predictions.
        center=v.mean(0)
        scale=np.r_[a.std(0), b.std(0)]/v.std(0).clip(.01)
        v=(v-center)*scale
        y=cpu(t["y"])
        coef=[]
        for cols, anchor in [(slice(0,4),a),(slice(4,None),b)]:
            choices=(0.,.0125,.025,.05,.1,.2,.35)
            coef.append(choices[np.argmax([score(y[:,cols],anchor+k*v[:,cols]>=0)[0] for k in choices])])
        torch.save(dict(net=net.state_dict(),center=center,scale=scale,coef=coef),state)
    bag=torch.load(state,weights_only=False)
    net.load_state_dict(bag["net"])
    t=data(args.root,"test" if args.test else "train_audit")
    a,b=prepare(t,old)
    g,x=summarize(t)
    report=dict(coef=bag["coef"],anchor=metrics(t,a>=0,b>=0))
    for name,f in [("real",x),("opposite",x[:,[3,2,1,0]]),("mirror",x[:,[1,0,3,2]]),
                   ("donor",x.roll(1,0))]:
        with torch.no_grad():
            _,local=net(g,f)
        v=(cpu(local)-bag["center"])*bag["scale"]
        report[name]=metrics(t,a+v[:,:4]*bag["coef"][0]>=0,b+v[:,4:]*bag["coef"][1]>=0)
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

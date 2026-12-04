"""Class-specific pooled visual evidence, fitted on the train-fit split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .vetra_probe_fit import cpu, data, metrics, score


class ContextProbe(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.context = torch.nn.Linear(dim, 25)
        self.local = torch.nn.Linear(dim, 25, bias=False)

    def forward(self, grid, global_only=False, control=None):
        grid = grid.float()
        mean = grid.mean(dim=1, keepdim=True)
        scene = self.context(F.layer_norm(mean.squeeze(1), (grid.size(-1),)))
        if global_only:
            return scene
        local_scores = self.local(F.layer_norm(grid - mean, (grid.size(-1),)))
        positions = local_scores.topk(6, dim=1).indices
        if control == "shift":
            positions = positions // 16 * 16 + (positions % 16 + 8) % 16
        elif control == "mismatch":
            positions = positions.roll(1, dims=0)
        return scene + local_scores.gather(1, positions).mean(dim=1)


def train_probe(source, global_only):
    torch.manual_seed(211)
    net = ContextProbe(source["grid"].shape[-1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00025, weight_decay=.05)
    for _ in range(12):
        for ids in torch.randperm(len(source["names"]), device="cuda").split(96):
            pred = net(source["grid"][ids], global_only)
            loss = F.binary_cross_entropy_with_logits(pred, source["y"][ids].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, t, global_only, control=None):
    return np.concatenate([cpu(net(grid, global_only, control)) for grid in t["grid"].split(128)])


def fields(t):
    return np.concatenate([cpu(t["base"]), cpu(t["z"]-t["threshold"])], axis=1)


def standardize_fit(base, extra):
    # Residualize each auxiliary score against its baseline margin on calibration data.
    bm, em = base.mean(0), extra.mean(0)
    slope = ((base-bm)*(extra-em)).mean(0) / base.var(0).clip(1e-8)
    resid = extra-em-(base-bm)*slope
    scale = base.std(0) / resid.std(0).clip(.01)
    return [bm, em, slope, scale]


def residual(base, extra, params):
    bm, em, slope, scale = params
    return (extra-em-(base-bm)*slope)*scale


def calibrate(t, extra):
    b, y = fields(t), cpu(t["y"])
    half = len(b)//2
    params = standardize_fit(b[:half], extra[:half])
    r = residual(b[half:], extra[half:], params)
    factors = []
    for cols in (slice(0,4),slice(4,None)):
        choices = (0., .025,.05,.10,.20,.35)
        scores = [score(y[half:,cols], b[half:,cols]+v*r[:,cols]>=0)[0] for v in choices]
        factors.append(choices[np.argmax(scores)])
    return params, factors


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--test", action="store_true")
    args=p.parse_args()
    root=args.root
    locked=root/"context_locked.pt"
    dest=root/("context_test.json" if args.test else "context_audit.json")
    if dest.exists() or (not args.test and locked.exists()):
        raise FileExistsError(dest)
    if not args.test:
        src, cal = (data(root,k) for k in ("train_fit","train_calib"))
        nets, policies = {}, {}
        for key in ("global","retrieval"):
            net=train_probe(src,key=="global")
            extra=predict(net,cal,key=="global")
            policies[key]=calibrate(cal,extra)
            nets[key]=net.state_dict()
        saved=dict(weights=nets, policies=policies, training_ids=src["names"]+cal["names"])
        torch.save(saved, locked)
        del src,cal
    saved=torch.load(locked,weights_only=False)
    t=data(root,"test" if args.test else "train_audit")
    assert not set(saved["training_ids"]).intersection(t["names"])
    b=fields(t)
    report={"baseline":metrics(t,b[:,:4]>=0,b[:,4:]>=0)}
    for key in ("global","retrieval"):
        net=ContextProbe(t["grid"].shape[-1]).cuda().eval()
        net.load_state_dict(saved["weights"][key])
        params,factors=saved["policies"][key]
        report[key+"_factors"]=factors
        for control in ([None] if key=="global" else [None,"shift","mismatch","global_only"]):
            extra=predict(net,t,key=="global" or control=="global_only",control)
            r=residual(b, extra, params)
            a=b[:,:4]+r[:,:4]*factors[0]>=0
            reason=b[:,4:]+r[:,4:]*factors[1]>=0
            report[key+("_"+control if control else "")]=metrics(t,a,reason)
    dest.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(dest, flush=True)


if __name__ == "__main__":
    main()

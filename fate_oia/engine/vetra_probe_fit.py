"""Train-fold probes, calibration-only choice, image-paired audit and optional locked test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def score(y, pred):
    tp = (y & pred).sum(0)
    den = y.sum(0) + pred.sum(0)
    return [float(np.mean(2*tp/den.clip(1))), float(2*tp.sum()/den.sum().clip(1))]


def data(root, split):
    t = torch.load(root / (split+".pt"), map_location="cpu", weights_only=False)
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in t.items()}


def features(t, mode):
    grid = t["grid"].float()
    avg = grid.mean(1, keepdim=True)
    if mode == "global":
        return F.normalize(avg, dim=-1)
    grid = F.normalize(grid-avg, dim=-1)
    if mode == "scene":
        return grid
    ids = t["slots"]
    if mode == "shift":
        ids = ids//16*16+(ids%16+8)%16
    elif mode == "mismatch":
        ids = ids.roll(1, 0)
    return grid[torch.arange(len(grid), device=grid.device)[:, None], ids]


class Probe(torch.nn.Module):
    def __init__(self, dim, sink):
        super().__init__()
        self.w = torch.nn.Linear(dim, 21, bias=False)
        self.offset = torch.nn.Parameter(torch.zeros(21))
        self.sink = sink

    def forward(self, x):
        s = self.w(x) * 6
        weights = s
        if self.sink:
            weights = torch.cat([s, self.offset.expand(len(s), 1, -1)], dim=1)
        return (weights.softmax(dim=1)[:, :s.size(1)] * s).sum(dim=1)


def fit(t, mode, sink):
    torch.manual_seed(41)
    x = features(t, mode)
    net = Probe(x.shape[-1], sink).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.05)
    y = t["y"][:, 4:].float()
    cutoff = t["threshold"]
    # Predict a residual at the operating point; preserve per-reason class balance.
    weight = (1-y.mean(0)).clamp(min=.01)/y.mean(0).clamp(min=.01)
    for _ in range(20):
        for ix in torch.randperm(len(x), device=x.device).split(128):
            z = t["z"][ix]-cutoff + net(x[ix])
            loss = F.binary_cross_entropy_with_logits(z, y[ix], pos_weight=weight.sqrt())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def cpu(t):
    return t.detach().cpu().numpy()


def action_inputs(t):
    base, sel, donor = (cpu(t[key]) for key in ("base", "selected", "substituted"))
    candidate = (base >= 0) != (sel >= 0)
    sign = np.where(sel >= 0, 1., -1.)
    return candidate, {"margin": -np.abs(base), "value": sign*(sel-donor),
                       "commit": np.abs(sel), "random": np.array([
                           [int.from_bytes(hashlib.sha256((name+":"+str(c)).encode()).digest()[:8],"big")/2**64
                            for c in range(4)] for name in t["names"]])}


def action_table(t):
    flip, criteria = action_inputs(t)
    a, y = cpu(t["base"]>=0), cpu(t["y"][:, :4])
    coords = np.flatnonzero(flip)
    table = {}
    for name, v in criteria.items():
        order = coords[np.argsort(-v.ravel()[coords], kind="stable")]
        table[name] = []
        for frac in (.25,.5,.75,1.):
            pos = order[:round(len(order)*frac)]
            pred = a.copy()
            pred.flat[pos] = ~pred.flat[pos]
            fixes = int((pred.flat[pos]==y.flat[pos]).sum())
            table[name].append([len(pos),fixes,len(pos)-fixes,*score(y,pred)])
    return table


def paired(y, p, b):
    rng = np.random.default_rng(755)
    vals = []
    for _ in range(600):
        i = rng.integers(len(y), size=len(y))
        vals.append(score(y[i],p[i])[0]-score(y[i],b[i])[0])
    return np.quantile(vals,[.025,.975]).tolist()


def metrics(t, action, reason):
    y = cpu(t["y"])
    a, r = cpu(t["base"]>=0), cpu(t["z"]>=t["threshold"])
    return dict(action=score(y[:,:4],action),reason=score(y[:,4:],reason),
                action_ci=paired(y[:,:4],action,a),reason_ci=paired(y[:,4:],reason,r),
                fixes=int(((a!=y[:,:4])&(action==y[:,:4])).sum()),harms=int(((a==y[:,:4])&(action!=y[:,:4])).sum()),
                recover=int((~r&reason&y[:,4:]).sum()),new_fp=int((~r&reason&~y[:,4:]).sum()),
                lose=int((r&~reason&y[:,4:]).sum()),remove_fp=int((r&~reason&~y[:,4:]).sum()))


MODES = {"global":("global",False), "actual":("actual",True), "no_sink":("actual",False),
         "shift":("shift",True), "mismatch":("mismatch",True), "scene":("scene",True)}
SCALES = (0., .125,.25,.5,1.)


@torch.no_grad()
def reason_scores(t, nets):
    return {name:cpu(nets[name](features(t, mode))) for name,(mode,_) in MODES.items()}


def choose(cal, nets):
    y = cpu(cal["y"])
    b = cpu(cal["z"]-cal["threshold"])
    raw = reason_scores(cal,nets)
    scales, best = {}, {}
    for name, v in raw.items():
        s = [score(y[:,4:],b+k*v>=0)[0] for k in SCALES]
        scales[name] = SCALES[int(np.argmax(s))]
        best[name] = max(s)
    flip, crit = action_inputs(cal)
    a = cpu(cal["base"]>=0)
    policies = {}
    for name in ("margin","value","commit"):
        options = [np.inf] + np.quantile(crit[name][flip], [.75,.5,.25,0]).tolist() if flip.any() else [np.inf]
        f = [score(y[:,:4], a^(flip&(crit[name]>=q)))[0] for q in options]
        policies[name] = (None if not np.isfinite(options[np.argmax(f)]) else float(options[np.argmax(f)]),max(f))
    # Negative controls cannot be selected as the scientific method.
    action = max(policies, key=lambda k:policies[k][1])
    reason = max(("actual","scene"),key=lambda k:best[k])
    return dict(scales=scales, reason_cal_macro=best, policies=policies, action=action, reason=reason)


def evaluate(t, nets, cfg):
    flip, crit = action_inputs(t)
    a, b = cpu(t["base"]>=0), cpu(t["z"]-t["threshold"])
    key = cfg["action"]
    q = cfg["policies"][key][0]
    action = a if q is None else a^(flip&(crit[key]>=q))
    raw = reason_scores(t,nets)
    preds = {k:(b+v*cfg["scales"][k]>=0) for k,v in raw.items()}
    selected = cfg["reason"]
    report = dict(n=len(b), baseline=metrics(t,a,b>=0), selected=metrics(t,action,preds[selected]),
                  same_budget_actions=action_table(t), controls={k:metrics(t,a,p) for k,p in preds.items()})
    # Same parameters, same multiplier, only inference coordinates change.
    arm = nets["actual"]
    for mode in ("shift","mismatch"):
        with torch.no_grad():
            p = b+cfg["scales"]["actual"]*cpu(arm(features(t,mode)))>=0
        report["controls"]["actual_on_"+mode]=metrics(t,a,p)
    report["per_half"] = []
    y = cpu(t["y"])
    for ix in np.array_split(np.arange(len(y)),2):
        report["per_half"].append([score(y[ix,:4], x[ix])[0] for x in (a,action)] +
                                  [score(y[ix,4:], x[ix])[0] for x in (b>=0,preds[selected])])
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--test", action="store_true")
    args=p.parse_args()
    target=args.root/("test_probe.json" if args.test else "train_probe.json")
    artifact=args.root/"probe_locked.pt"
    if target.exists() or (not args.test and artifact.exists()):
        raise FileExistsError(target)
    if args.test:
        bag=torch.load(artifact,map_location="cuda",weights_only=False)
        nets,cfg=bag["nets"],bag["config"]
        t=data(args.root,"test")
        assert not set(t["names"]).intersection(bag["used"])
    else:
        fitset,cal,t=(data(args.root,k) for k in ("train_fit","train_calib","train_audit"))
        sets=[set(v["names"]) for v in (fitset,cal,t)]
        assert sum(map(len,sets))==len(set.union(*sets))
        nets={k:fit(fitset,m,sink) for k,(m,sink) in MODES.items()}
        cfg=choose(cal,nets)
        torch.save(dict(config=cfg,nets=nets,used=list(set.union(*sets))),artifact)
    report=evaluate(t,nets,cfg)
    target.write_text(json.dumps(dict(config=cfg,report=report),indent=2),encoding="utf-8")
    print("LOCKED", cfg, "EVAL", report["selected"], flush=True)


if __name__=="__main__":
    main()

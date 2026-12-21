"""Group-disjoint calibration on training rows, followed by test-only scoring."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from fate_oia.engine.ci26_base import (_fit_combo, _combo_membership, prefix, move, truth,
                                       remap_horizontal_flip_actions, digest_state)
from fate_oia.models.ci26_scene import scene

NAMES = ('Act_mF1','Act_oF1','Exp_mF1','Exp_oF1')


def metrics(y,b):
    y,b = np.asarray(y,dtype=bool),np.asarray(b,dtype=bool)
    if y.shape != b.shape or y.ndim!=2 or y.shape[1]!=25:
        raise ValueError('Expected matching [N,25] arrays')
    hits = 2*(y&b).sum(0)
    den = y.sum(0)+b.sum(0)
    by_class = hits/np.maximum(1,den)
    out = []
    for sl in (slice(4),slice(4,25)):
        out.extend([float(by_class[sl].mean()),float(hits[sl].sum()/max(1,den[sl].sum()))])
    return dict(zip(NAMES,out),joint=(out[0]+out[2])/2,per_class=by_class.tolist(),
                TP=(hits//2).tolist(),FP=(~y&b).sum(0).tolist(),FN=(y&~b).sum(0).tolist())


def thresholds(p,y):
    grid = np.linspace(.01,.99,197)
    b = p[:,:,None]>=grid
    scores = 2*(b*y[:,:,None]).sum(0)/np.maximum(1,b.sum(0)+y.sum(0)[:,None])
    return grid[scores.argmax(1)].astype(np.float32)


def folds(groups,k=5):
    return GroupKFold(min(k,len(set(groups)))).split(groups,groups,groups)


def fit_actions(x,y,groups,c):
    # Fit training-side thresholds from predictions made with entire source groups held out.
    pred = np.zeros_like(x,dtype=np.float64)
    for fit,hold in folds(groups):
        scaler,model = _fit_combo(x[fit],y[fit],c)
        pred[hold] = model.predict_proba(scaler.transform(x[hold])) @ _combo_membership(model.classes_,4)
    return thresholds(pred,y),pred


def calibrate(logits,flip,y,names,cfg,opt):
    y = y.cpu().numpy().astype(float)
    x = (.75*logits[:,:4].double()+.25*flip.double()).cpu().numpy()
    r = logits[:,4:].float().sigmoid().cpu().numpy()
    groups = np.asarray([prefix(n) for n in names])
    c_grid = cfg['stage_c']['candidate_regularization_cs']
    def best_c(c):
        scores = []
        for fit,hold in folds(groups):
            tau,_ = fit_actions(x[fit],y[fit,:4],groups[fit],c)
            sc,model = _fit_combo(x[fit],y[fit,:4],c)
            b = model.predict_proba(sc.transform(x[hold])) @ _combo_membership(model.classes_,4)>=tau
            pos = y[hold,:4]
            t = (pos*b).sum(0)*2
            d = pos.sum(0)+b.sum(0)
            scores.append(.8*(t/np.maximum(1,d)).mean()+.2*t.sum()/max(1,d.sum()))
        return np.mean(scores),-abs(c-1.),-c
    c = max(c_grid,key=best_c)
    a_tau,oof = fit_actions(x,y[:,:4],groups,c)
    scaler,model = _fit_combo(x,y[:,:4],c)
    prior = np.asarray(cfg['stage_c']['reason_threshold_prior'])
    cuts = np.empty_like(r)
    for fit,hold in folds(groups):
        cuts[hold] = thresholds(r[fit],y[fit,4:])
    alpha = 0.
    def f(a):
        b = r >= (prior*(1-a)+cuts*a)
        t = (y[:,4:]*b).sum(0)*2
        d = y[:,4:].sum(0)+b.sum(0)
        return (t/np.maximum(1,d)).mean(),t.sum()/max(1,d.sum())
    m,o = f(0.)
    for a in np.arange(.05,1.001,.05):
        m1,o1 = f(a)
        if m1>=m+.001 and o1>=o:
            alpha = float(a)
            break
    r_tau = prior*(1-alpha)+thresholds(r,y[:,4:])*alpha
    tau = torch.from_numpy(np.concatenate([a_tau,r_tau])).double()
    coef,inter = model.coef_,model.intercept_
    if len(model.classes_)==2 and coef.shape[0]==1:
        coef = np.vstack([coef*0,coef])
        inter = np.r_[0.,inter]
    dep = dict(tau=tau,mean=torch.from_numpy(scaler.mean_).float(),scale=torch.from_numpy(scaler.scale_).float(),
               coef=torch.from_numpy(coef).float(),inter=torch.from_numpy(inter).float(),c=float(c),alpha=alpha,
               bits=torch.from_numpy(_combo_membership(model.classes_,4)).double())
    pred = torch.cat((torch.from_numpy(oof),torch.from_numpy(r)),1)>=tau
    dep['ref'] = reference(torch.from_numpy(y).float(),pred,opt)
    dep['hash'] = digest_state(dep)
    return dep


def reference(y,b,opt):
    pos = y.sum(0)
    den = pos+b.sum(0)
    hits = 2*(y*b).sum(0)
    f = hits/den.clamp_min(1)
    groups = [slice(4),slice(4,25)]
    total = torch.stack([den[sl].sum() for sl in groups]).clamp_min(1)
    overall = torch.cat([(hits[sl].sum()/total[i]).expand_as(f[sl]) for i,sl in enumerate(groups)])
    deficits = torch.stack([(opt['targets'][2*i]-f[sl].mean()).clamp_min(0) for i,sl in enumerate(groups)])
    weights = 1+deficits/(deficits.sum()+1.e-6)
    return dict(f=f,den=den.clamp_min(opt['min_denominator']),overall=overall,total=total,n=len(y),
                priority=torch.stack((weights[0],weights[0]*.1,weights[1],weights[1]*.1)),
                positives=pos,tp=hits/2,reported=b.sum(0))


def device_copy(x,device='cuda'):
    if isinstance(x,dict):
        return {k:device_copy(v,device) for k,v in x.items()}
    if torch.is_tensor(x):
        return x.to(device)
    return x


def deploy(original,flip,dep):
    x = .75*original[:,:4].double()+.25*flip.double()
    logits = (x-dep['mean'])/dep['scale'] @ dep['coef'].double().T+dep['inter']
    return torch.cat((logits.softmax(1) @ dep['bits'],original[:,4:].float().sigmoid()),1)


@torch.no_grad()
def views(model,batch,dep=None,trace=False):
    model.eval()
    model.action_evidence.ci26_trace = False
    with torch.autocast('cuda',dtype=torch.bfloat16):
        flipped = model(batch['image'].flip(-1),action_scale=1.,reason_scale=.6)
        flip = remap_horizontal_flip_actions(flipped['action_logits_final']).float()
        flip_field = flipped['patch_tokens_by_layer_raw'] if trace else None
        del flipped
        model.action_evidence.ci26_trace = trace
        try:
            out = model(batch['image'],action_scale=1.,reason_scale=.6)
        finally:
            model.action_evidence.ci26_trace = False
        original = torch.cat((out['action_logits_final'],out['reason_logits_final']),1).float()
    if dep is None:
        return original,flip
    p = deploy(original,flip,dep)
    if trace:
        return dict(scene(out,p,dep['tau'],original,flip),flip_field=flip_field)
    return p,original,flip


def collect_calibration(model,ld,cfg,opt):
    rows,names = [],[]
    for cpu in ld:
        z,flip = views(model,move(cpu))
        rows.append((z.cpu(),flip.cpu(),truth(cpu)))
        names.extend(cpu['file_name'])
    return calibrate(*(torch.cat(part) for part in zip(*rows)),names,cfg,opt)

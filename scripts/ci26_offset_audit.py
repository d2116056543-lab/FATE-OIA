"""Fixed no-information intervention; never estimate an intercept on evaluation rows."""
import argparse
import json
from pathlib import Path

import numpy as np

from ci26_score_sources import measure, read


def check(z, margin, y, step=-1.):
    if z.ndim != 2 or z.shape != y.shape or z.shape != margin.shape or y.dtype != bool:
        raise ValueError('Expected aligned logit, margin and boolean target arrays')
    w = .25 + np.exp(-abs(margin))
    w /= w.sum(0)
    prob = np.exp(-np.logaddexp(0, -z))
    grad = ((prob-y)*w).sum(0)
    gain = np.logaddexp(0,z)-np.logaddexp(0,z+step)+y*step
    def part(mask):
        return float(gain[mask].mean()) if mask.any() else None
    values = (w*gain).sum(0)
    return dict(weighted_gain=float(values.mean()), gain=float(gain.mean()), per_class=values.tolist(),
                down_gradient=int((grad>0).sum()), gradient=grad.tolist(),
                down_wins=int((values>0).sum()), positive_gain=part(y), negative_gain=part(~y),
                miss_gain=part(y & (margin<0)))


def inspect(raw, p, tau, y, prior):
    if raw.shape[1]!=25 or len(tau)!=25 or len(prior)!=21 or not np.isfinite(raw).all():
        raise ValueError('Invalid frame')
    def logit(v):
        a = np.asarray(v,dtype=float).clip(1.e-12,1.-1.e-12)
        return np.log(a)-np.log1p(-a)
    z = np.column_stack((logit(p[:,:4]),raw[:,4:]))
    prior = np.r_[np.full(4,.5),prior]
    frames = dict(raw=(raw,raw-logit(prior)),deployed=(z,z-logit(tau)))
    out = {}
    for name,(a,m) in frames.items():
        out[name] = {key:check(a[:,sl],m[:,sl],y[:,sl]) for key,sl in
                     [('action',slice(4)),('reason',slice(4,None))]}
    base = p>=tau
    edited = np.where((p>0)&(p<1),z-1>=logit(tau),base)
    if np.any(edited & ~base):
        raise AssertionError('A negative constant cannot add positives')
    out.update(base=measure(y,base).tolist(),down=measure(y,edited).tolist())
    return out


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    ap.add_argument('roots',nargs='+',type=Path)
    args = ap.parse_args()
    cfg = Path(__file__).resolve().parents[1]/'configs/fate_oia_train_360x640_vetra_replay_from_scratch_v2.yaml'
    prior, = [json.loads(s.split(':',1)[1]) for s in cfg.read_text(encoding='utf8').splitlines()
              if s.strip().startswith('reason_threshold_prior:')]
    rows = []
    for root in args.roots:
        meta,data = read(root)
        r = inspect(data['z'].astype(float),data['p'],data['tau'],data['y'],prior)
        print(meta['tag'],[(k,t,r[k][t]['down_gradient'],r[k][t]['down_wins'],
                             round(r[k][t]['weighted_gain'],5)) for k in ('raw','deployed')
                            for t in ('action','reason')],np.round(r['down'],5))
        rows.append(dict(meta=meta,**r))
    with args.dest.open('x',encoding='utf8') as f:
        json.dump(dict(rows=rows,step=-1.,scope='Fixed negative constant. All focal questions, no partner, '
            'global per-column normalization rather than batch reductions. Replay at eval mode, not training, '
            'not a read policy or a fitted test operating point. F1 only in deployed frame.'),f,indent=2,allow_nan=False)

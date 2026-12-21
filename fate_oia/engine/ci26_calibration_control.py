"""Isolate historical calibration choices from task weights and reader changes."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, replay, truth, object_sha256
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import calibrate, deploy, metrics, views, NAMES
from fate_oia.engine.ci26_infer import restore
from fate_oia.utils import vetra_from_scratch as hist


def historical(z, flip, y, config):
    c = config['stage_c']
    x, f, a = z[:, :4].numpy(), flip.numpy(), y[:, :4].numpy()
    sel = hist.select_action_combo_hyperparameters(x, f, a, original_weights=c['candidate_original_weights'],
                                                  regularization_cs=c['candidate_regularization_cs'])
    weight, reg = sel['selected_original_weight'], sel['selected_regularization_c']
    fitted = hist.fit_action_combo_oof(weight*x+(1-weight)*f, a, folds=c['folds'], regularization_c=reg)
    action_cut = hist.fit_label_thresholds(fitted['oof_action_probability'], a)
    step = c['reason_prior_alpha_step']
    reason = hist.fit_prior_anchored_label_thresholds(1/(1+np.exp(-z[:, 4:].numpy())), y[:,4:].numpy(),
        prior_thresholds=np.asarray(c['reason_threshold_prior']), alpha_grid=np.arange(0,1+step*.5,step).clip(0,1),
        folds=c['reason_threshold_folds'], minimum_macro_gain=c['reason_prior_min_macro_gain'])
    return dict(weight=weight, c=reg, alpha=reason['selected_alpha'], tau=np.r_[action_cut,reason['thresholds']],
                model=fitted['model'], scaler=fitted['scaler'])


@torch.no_grad()
def run(source, dest):
    if dest.exists() or source.resolve() in dest.resolve().parents:
        raise ValueError('Destination overlaps existing run')
    opt = replay.load_config('configs/vetra_ci26.yaml')
    cfg, train, test, splits, _ = setup(opt)
    model, _, orig = restore(source/'deployment.pth')
    names = [r.file_name for r in train.samples]
    sp = cfg['data']
    parts = replay.stable_split_ids(names, sp['split_seed'], sp['train_calib_fraction'], sp['train_audit_count'])
    historic = parts['train_calib']+parts['train_audit']
    index = {n:i for i,n in enumerate(names)}
    ids = [index[n] for n in historic]
    if len(set(ids)) != 2632 or not set(ids).issubset(splits['B']):
        raise ValueError('Historical training split mismatch')
    observed, batches = [], []
    for i, batch in enumerate(loader(train, ids, cfg, 15, 6, opt['seeds'][0])):
        z, flip = views(model, {'image': batch['image'].cuda()})
        batches.append((z.cpu(),flip.cpu(),truth(batch)))
        observed.extend(batch['file_name'])
        if (i+1)%50==0:
            print('CALIBRATION_INPUT',len(observed),flush=True)
    if observed != historic:
        raise RuntimeError('Image order changed')
    z, flip, y = (torch.cat(v) for v in zip(*batches))
    group = calibrate(z, flip, y, historic, cfg, opt)
    print('CALIBRATION_GROUP_FIT',group['c'],group['alpha'],flush=True)
    h = historical(z, flip, y, cfg)
    print('CALIBRATION_HIST_FIT',h['c'],h['alpha'],flush=True)
    with np.load(source/'test/base_avg04_08.npz',allow_pickle=False) as d:
        if d['names'].tolist() != [v.file_name for v in test.samples] or set(historic)&set(d['names']):
            raise ValueError('Invalid evaluation rows')
        zz, ff = torch.from_numpy(d['z']), torch.from_numpy(d['flip'])
        mixed = h['weight']*d['z'][:, :4]+(1-h['weight'])*d['flip']
        action = h['model'].predict_proba(h['scaler'].transform(mixed)) @ hist._combo_membership(h['model'].classes_, 4)
        reason = 1/(1+np.exp(-d['z'][:,4:]))
        report = dict(checkpoint=file_sha256(source/'deployment.pth'), rows=len(zz), fit=len(ids),
                      historical_fit_hash=object_sha256(historic), shared_fit_rows=len(set(ids)&set(splits['C'])),
                      old_fit=len(splits['C']), test_selected=True, controls={})
        for name, probs, dec in [('ci26',d['orig'],orig),('grouped_historical_rows', deploy(zz,ff,group).numpy(),group),
                                 ('replay_protocol',np.c_[action,reason],h)]:
            tau = dec['tau']
            if torch.is_tensor(tau):
                tau = tau.cpu().numpy()
            b = probs >= tau
            m = metrics(d['y'], b)
            row = dict(c=dec['c'], alpha=dec['alpha'], tau=tau.tolist(), changed=(b!=d['b']).sum(0).tolist(),
                       **{k:m[k] for k in NAMES})
            report['controls'][name] = row
            print('CALIBRATION',name,[round(m[k],6) for k in NAMES],flush=True)
    atomic(dest,report)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    run(args.source,args.dest)

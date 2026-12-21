"""Read-only comparison of archived logits. No refitting, policy selection or saved feature vectors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from fate_oia.engine.ci26_base import atomic, file_sha256, load, prefix
from fate_oia.engine.ci26_deploy import metrics,NAMES
from fate_oia.engine.ci26_eval import paired


def align(data,names):
    idx = {str(n):i for i,n in enumerate(data['file_name'])}
    if len(idx)!=len(data['file_name']) or len(set(names))!=len(names) or set(names)!=set(idx):
        raise ValueError('Missing, extra or duplicate image ID')
    return [idx[n] for n in names]


def decode(payload,dep,names,y):
    orig,flip = [payload[view]['test'] for view in ('original','flip')]
    a,b = align(orig,names),align(flip,names)
    labels = torch.cat((orig['action_target'][a],orig['reason_target'][a]),1).bool().numpy()
    if not np.array_equal(labels,y) or not np.array_equal(flip['action_target'][b].bool().numpy(),y[:,:4]):
        raise ValueError('Different ground truth')
    w = dep['original_weight']
    mix = w*orig['action_final'][a].double()+(1-w)*flip['action_final'][b].double()
    code = (mix-dep['mean'])/dep['scale']@dep['coefficient'].double().T+dep['intercept']
    bits = ((dep['class_codes'][:,None] & (1<<torch.arange(4)))>0).double()
    p = np.c_[(code.softmax(1)@bits).numpy(),1/(1+np.exp(-orig['reason_final'][a].numpy()))]
    tau = torch.cat((dep['action_thresholds'],dep['reason_thresholds'])).numpy()
    return p,tau


def diff(y,p,tau,old,old_cut,beta):
    b,prev = p>=tau,old>=old_cut
    q = np.clip(p,1.e-12,1.-1.e-12)
    m = np.log(q/(1-q))-np.log(tau/(1-tau))
    near = (np.abs(m)<=beta+1.e-5)&(p>0)&(p<1)
    lost,won = (b!=y)&(prev==y),(b==y)&(prev!=y)
    stats = {}
    for k,v in [('lost',lost),('recovered',won),('both_wrong',(b!=y)&(prev!=y)),('lost_near',lost&near),
                ('lost_positive',lost&y),('lost_positive_near',lost&y&near),('near_positive',near&y)]:
        stats[k] = v.sum(0).tolist()
    for tag,prob,cls,cut in [('ci26',p,b,tau),('replay',old,prev,old_cut)]:
        scores = metrics(y,cls)
        scores['ap'] = average_precision_score(y,prob,average=None).tolist()
        scores['cut'] = cut.tolist()
        stats[tag] = scores
    stats['n_positive'] = y.sum(0).tolist()
    return stats


def run(history,source,dest):
    if dest.exists() or any(p.resolve() in dest.resolve().parents for p in (history,source)):
        raise ValueError('Use a new file outside experimental runs')
    folder = history/'stage_c/deploy_final_train_only'
    payload = history/'stage_c/tta_outputs.pt'
    checkpoint = history/'checkpoint_stage_b_continued.pth'
    deployed = folder/'vetra_from_scratch_deploy.pth'
    sha = file_sha256(checkpoint)
    if sha!='720cae7af5836921f16599be5d980cf5576772b29ad475b06373b11733122415':
        raise ValueError('Not the recorded Stage B source')
    dep = load(deployed)
    if dep['source_checkpoint_sha256']!=sha:
        raise ValueError('Deploy and Stage B do not match')
    table = source/'test/base_avg04_08.npz'
    if file_sha256(table)!='d9452b8c53a9698341c33b51f2634aeff6c41e8955b23df1e4081b7fc321f854':
        raise ValueError('Unknown CI26 reference')
    with np.load(table,allow_pickle=False) as z:
        names,y,p,tau = z['names'].tolist(),z['y'].astype(bool),z['orig'],z['tau']
    if len(names)!=4572:
        raise ValueError('Expected the entire official test set')
    old,cut = decode(load(payload),dep,names,y)
    beta = json.loads((source/'manifest.json').read_bytes())['config']['beta']
    result = diff(y,p,tau,old,cut,np.array([beta[0]]*4+[beta[1]]*21))
    ref = json.loads((folder/'metrics_summary.json').read_bytes())
    if not np.allclose(result['replay']['per_class'],ref['Act_per_label_f1']+ref['Exp_per_label_f1'],rtol=0,atol=1.e-10):
        raise AssertionError('Archived per-class scores not reproduced')
    if any(abs(result['replay'][k]-ref[k])>1.e-10 for k in NAMES):
        raise AssertionError('Archived metrics do not match')
    groups = [prefix(n) for n in names]
    result.update(rows=len(y),groups=len(set(groups)),sha256=sha,decoder=file_sha256(deployed),archive=file_sha256(payload),
                  paired=paired(y,dict(live=p>=tau,replay=old>=cut),groups,5000,24251),
                  scope='Descriptive comparison only. Test selected; not an estimate of a training schedule effect.')
    atomic(dest,result)
    print('HISTORICAL_GAP',result['rows'],[(k,result['ci26'][k]-result['replay'][k]) for k in NAMES],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('history','source','dest'):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))

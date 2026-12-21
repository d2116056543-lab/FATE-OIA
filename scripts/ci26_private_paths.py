"""Paired private-reader path removals. Same RGB forward and cut for every arm."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from ci26_cut_guard import scores
from ci26_transport import snapshot
from fate_oia.engine.ci26_base import atomic, loader, file_sha256, prefix, object_sha256, truth


def marginal(table):
    # Exact three-factor Shapley differences, relative to the private local path alone.
    parts = []
    for bit in (1, 2, 4):
        others = [x for x in (1, 2, 4) if x != bit]
        vals = []
        for k in range(3):
            vals.append(np.mean([table[sum(s)+bit]-table[sum(s)]
                                 for s in itertools.combinations(others,k)], axis=0))
        parts.append(np.mean(vals, axis=0))
    np.testing.assert_allclose(sum(parts),table[7]-table[0],atol=1.e-10,rtol=0)
    return np.stack(parts)


@torch.no_grad()
def paths(net, image):
    head = net.reason_private
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out = net(image,action_scale=1.,reason_scale=.6)
        base = out['reason_logits_primary']
        inputs = [out[key] for key in ('reason_nodes_primary','patch_tokens_by_layer_raw','evidence_token',
                  'evidence_map','reason_action_bounded_contribution','predicate_attention',
                  'predicate_probs','reason_logits_primary')]
        batch = {'base':base.float()}
        pre = []
        handle = head.private_attention.register_forward_pre_hook(lambda _,args: pre.append(args[0]))
        try:
            for i in range(4):
                pre.clear()
                r = head(*inputs,reason_scale=.6,action_prior_enabled=bool(i&1),predicate_prior_enabled=bool(i&2))
                if len(pre)!=1:
                    raise ValueError('Expected exactly one cross-reason interaction')
                raw = head.delta_head(pre[0]).squeeze(-1)
                delta = torch.as_tensor(.6,dtype=raw.dtype,device=image.device)*head.kappa*torch.tanh(raw/head.kappa)
                batch[i] = (base+delta).float()
                batch[i+4] = r['reason_logits_final'].float()
        finally:
            handle.remove()
        torch.testing.assert_close(batch[7],out['reason_logits_final'].float(),atol=0,rtol=0)
        return {k:v.cpu().numpy() for k,v in batch.items()}


def summarize(z,y,old):
    b = z >= np.log(old/(1-old))
    ap = [float(average_precision_score(target, pred)) if target.any() else None for target,pred in zip(y.T,z.T)]
    def avg(mask):
        return ((mask*z).sum(0)/np.maximum(1,mask.sum(0))).tolist()
    return dict(f1=scores(y,b),tp=(b&y).sum(0).tolist(),fp=(b&~y).sum(0).tolist(),
                positives=avg(y),negatives=avg(~y),ap=ap,mean_ap=np.mean([s for s in ap if s is not None]).item())


def run(root,dest,tag):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Fresh independent destination required')
    m,sha,cfg,ds,splits,net,dep = snapshot(root,tag)
    ids = splits['C']
    rows,targets,names = [],[],[]
    for cpu in loader(ds,ids,cfg,m['batch'],0,m['seed']):
        rows.append(paths(net,cpu['image'].cuda()))
        targets.append(truth(cpu)[:,4:].bool().numpy())
        names.extend(cpu['file_name'])
        if not len(names)%300 or len(names)==len(ids):
            print('PATHS',tag,len(names),torch.cuda.max_memory_reserved()//2**20,flush=True)
    if names != [ds.samples[i].file_name for i in ids] or len(set(names))!=1625:
        raise ValueError('Source mismatch')
    old = dep['tau'][4:].cpu().numpy()
    y = np.concatenate(targets)
    arms = {str(k):summarize(np.concatenate([r[k] for r in rows]).astype(float),y,old) for k in rows[0]}
    fields = ('tp','fp','positives','negatives','f1','mean_ap')
    effects = {key:marginal(np.asarray([arms[str(i)][key] for i in range(8)],float)).tolist() for key in fields}
    for k,values in arms.items():
        print(k,values['f1'],values['mean_ap'],sum(values['fp']),flush=True)
    atomic(dest,dict(base=sha,tag=tag,identity=m['identity'],calibration=dep['hash'],
                     script=file_sha256(Path(__file__)),order=object_sha256(names),n=len(names),
                     sources=len(set(map(prefix,names))),arms=arms,effects=effects,
                     scope='Train C only. Fixed original cuts. base is primary before private reread. '
                           '0 is private local content; bits 1,2,4 enable action prior, predicate prior, '
                           'and cross-reason attention, respectively. Effects in that order measure '
                           'conditional forward operations, not effects of retraining.'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag')
    run(**vars(p.parse_args()))

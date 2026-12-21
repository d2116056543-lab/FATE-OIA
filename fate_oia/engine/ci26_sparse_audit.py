"""Compare routing derivatives on the same raw RGB, weights, outputs and training loss."""
import argparse
import random
from pathlib import Path

import torch

from fate_oia.engine.ci26_base import atomic, file_sha256, loader, move, replay, seed_all
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_infer import restore
from fate_oia.models.acpr_sparse_ops import entmax15_bisect
from fate_oia.models.ci26_sparse import bind_spatial, exact_spatial


def collect(model, field, cfg, batch, structured, grammar, fn):
    saved = {}
    def tap(score, dim):
        p = fn(score, dim)
        score.retain_grad()
        saved[p.size(1)] = (score, p)
        return p
    model.zero_grad(set_to_none=True)
    bind_spatial(model, tap)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model.decode_from_field(field, action_scale=1., reason_scale=.6)
        replay.attach_grammar_masks(out, model)
        loss = replay.compute_losses(out,batch,structured,cfg,grammar,None,1.,0.)[0]
    loss.backward()
    values = {k:out[k].detach() for k in ('label_attention','predicate_attention',
              'action_logits_final','reason_logits_final')}
    deriv = {k: x.grad.float().detach().clone() for k,(x,p) in saved.items()}
    for k,t in [('trunk',model.foundation.trunk),('predicate',model.foundation.predicate_head)]:
        deriv[k] = torch.cat([p.grad.detach().float().flatten() for m in (t.key_proj,t.query_proj)
                              for p in m.parameters()])
    return dict(values, loss=loss.detach()), deriv


def compare(legacy, corrected, attn=None):
    x,y = legacy.double(),corrected.double()
    z = [x.square().sum(),y.square().sum(),(x*y).sum(),(x-y).square().sum()]
    if attn is not None:
        zero = attn == 0
        z += [(u.square()*zero).sum() for u in (x,y)]
        z += [((x.abs()*zero).amax(-1)>0).sum(), (x.norm(dim=-1)>0).sum()]
    return torch.stack(z).cpu()


def report(z):
    l,r,c,d = z[:4].tolist()
    out = dict(cosine=c/max(1.e-32,(l*r)**.5),relative_error=(d/max(1.e-32,r))**.5,
               legacy_norm=l**.5,implicit_norm=r**.5)
    if len(z)>4:
        out.update(legacy_off_support_energy=float(z[4])/max(l,1.e-32),
                   implicit_off_support_energy=float(z[5])/max(r,1.e-32),
                   contaminated_rows=int(z[6]),rows_with_gradient=int(z[7]))
    return out


def run(root,dest,count,batch_size):
    if dest.exists() or root.resolve() in dest.resolve().parents or not 1<=count<=16082:
        raise ValueError('Invalid destination or number of training rows')
    digest = file_sha256(root/'deployment.pth')
    if digest != '489b17ab39a909e9e4ef7c41ebfa42127e77ca5c3d94fa753f1ae7d3dfae356d':
        raise ValueError('Expected formal 9b')
    seed_all(20260806)
    cfg,ds,_,splits,_ = setup(replay.load_config('configs/vetra_ci26.yaml'))
    model,_,_ = restore(root/'deployment.pth')
    model.foundation.requires_grad_(True)
    model.foundation.dino.requires_grad_(False)
    builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'],cfg['data']['bdd100k_root'])
    grammar = replay.ACPRReasonGrammar(cfg['primary']['reason_grammar'])
    ids = random.Random(20260806).sample(splits['B'],count)
    total, names = {}, []
    for cpu in loader(ds,ids,cfg,batch_size,0,20260806):
        batch = move(cpu)
        names.extend(cpu['file_name'])
        structured = builder.build(cpu['file_name'],device=torch.device('cuda'))
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            field = model.encode_images(batch['image'])
        a,x = collect(model,field,cfg,batch,structured,grammar,entmax15_bisect)
        b,y = collect(model,field,cfg,batch,structured,grammar,exact_spatial)
        if not all(torch.equal(a[k],b[k]) and torch.isfinite(b[k]).all() for k in a):
            raise ValueError('The derivative-only intervention changed forward outputs')
        n = b['predicate_attention'].size(1)
        diffs = dict(trunk_qk=compare(x['trunk'],y['trunk']),predicate_qk=compare(x['predicate'],y['predicate']),
                     predicate=compare(x[n],y[n],b['predicate_attention']))
        for k,sl in [('action',slice(4)),('reason',slice(4,25))]:
            diffs[k] = compare(x[25][:,sl],y[25][:,sl],b['label_attention'][:,sl])
        for k,v in diffs.items():
            total[k] = total.get(k,0)+v
        del a,b,x,y,field
        if len(names)%12 == 0 or len(names)==count:
            print('VJP',len(names),count,torch.cuda.max_memory_reserved()//2**20,flush=True)
    if names != [ds.samples[j].file_name for j in ids]:
        raise ValueError('Source order changed')
    stats = {k:report(z) for k,z in total.items()}
    if any(r.get('implicit_off_support_energy',0.) for r in stats.values()):
        raise AssertionError('Off-support gradient in implicit derivative')
    atomic(dest,dict(source=digest,rows=count,split='train',image_names=names,forward_identical=True,
                     gradients=stats,model_updated=False,scope='Replay training loss without CF or rank memory; '
                     'sum of batch gradient energies, not an F1 improvement.'))
    print('VJP_DONE',stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--count',type=int,default=96)
    parser.add_argument('--batch-size',type=int,default=3)
    run(**vars(parser.parse_args()))

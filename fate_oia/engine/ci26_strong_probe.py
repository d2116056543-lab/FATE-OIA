"""Stage C transfer test: conditional reason nodes and matched two-site action reads."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from fate_oia.engine.ci26_anchor import source_folds
from fate_oia.engine.ci26_base import atomic, file_sha256, loader, object_sha256, prefix, truth
from fate_oia.engine.ci26_deploy import metrics,NAMES
from fate_oia.engine.ci26_eval import paired,save_table
from fate_oia.engine.ci26_node_fit import learn,normalize
from fate_oia.engine.ci26_node_replay import detail
from fate_oia.engine.ci26_polar_probe import statistics,fit
from fate_oia.engine.ci26_prefix import groups,summarize
from fate_oia.engine.ci26_strong import init,rgb,check,WEIGHT,DECODER,ARCHIVE,SCORES
from fate_oia.engine.ci26_strong_route import fit_rule,select
from fate_oia.models.ci26_scene import coarse


def discard_maps(module,inputs,output):
    # The historical extractor uses block outputs, never the visualization side buffers.
    module.attention_map = module.input = module.v = None


def split(names):
    sources = sorted({prefix(n) for n in names},key=lambda s:object_sha256(['ci26-strong-v1',s]))
    keys = np.split(np.asarray(sources),[len(sources)//2,3*len(sources)//4])
    owners = {s:r for r,g in zip(('direction','scale','route'),keys) for s in g}
    roles = {r:[] for r in ('direction','scale','route')}
    for i,name in enumerate(names):
        roles[owners[prefix(name)]].append(i)
    if len(names)!=len(set(names)) or not all(roles.values()):
        raise ValueError('Duplicate names or empty training role')
    return roles


def sites(original,flip):
    # Agreement is cheap; the second site is a non-overlapping disagreement.
    x,y = [coarse(z)*25 for z in (original,flip)]
    common = (x*y).clamp_min(0).sqrt()
    anchor = torch.where(common.sum(-1,keepdim=True)>0,common,x+y).argmax(-1)
    diff = (x-y).abs()
    choice = torch.where(diff.sum(-1,keepdim=True)>0,diff,x+y)
    second = choice.scatter(-1,anchor[...,None],-1.).argmax(-1)
    cells = torch.stack((anchor,second),-1)
    # A paired translation preserves row, separation and the number of patches.
    def shift(k):
        return cells//16*16+(cells+k)%16
    moved = shift(8)
    clash = (moved[...,None]==cells[...,None,:]).any((-1,-2))
    moved = torch.where(clash[...,None],shift(4),moved)
    return cells,moved,common.sum(-1),diff.sum(-1)


def read(raw,cells):
    # One action request: two crosses of five locations in each of three layers.
    center = (cells//16*5+2)*80+cells%16*5+2
    ix = center[...,None]+cells.new_tensor([0,-80,80,-1,1])
    batch = torch.arange(len(raw),device=raw.device)[:,None,None,None,None]
    layer = torch.arange(3,device=raw.device)[None,None,None,:,None]
    z = raw[batch,layer,ix[:,:,:,None,:]].float().mean(-2)
    return F.layer_norm(z,(z.shape[-1],)).flatten(2)


def signals(out,p,a,r,f,tau,controls):
    m = torch.cat((torch.logit(p[:,:4].clamp(1.e-12,1-1.e-12)),r.cpu().double()),1)-torch.logit(tau)
    m = m.to(a.device,dtype=torch.float32)
    at = out['label_attention'][:,:4].float()
    cells,moved,agreement,difference = sites(at,out['flip_map'])
    core = m.clamp(-5,5)[:,None,:]
    local = torch.stack((a,f,out['action_visual_logits_primary'].float(),
                         out['action_reason_logits_primary'].float(),agreement,difference),-1)
    context = dict(action=torch.cat((core.expand(-1,4,-1),local),-1),
                   reason=torch.cat((core.expand(-1,21,-1),out['reason_logits_visual_primary'].float()[...,None],
                                     out['reason_delta'].float()[...,None]),-1))
    raw = out['patch_tokens_by_layer_raw']
    v = dict(action=read(raw,cells),reason=out['label_nodes'][:,4:].float())
    if controls:
        v['moved'] = read(raw,moved)
    return context,v,m


def shifted(c,v,w):
    aug = np.concatenate([np.ones_like(c[...,:1]),c],-1).astype(float)
    z = normalize(aug,v,w['context'],w['rms'])
    return np.clip(z*w['scale'],-1.5,1.5)*w['gate']


def apply(m,p,tau,da,dr,ask,moved):
    base = p>=tau
    if (ask.sum(1)>1).any() or ask.dtype!=np.bool_:
        raise ValueError('Only one action may purchase a read')
    def endpoint(x,z):
        d = np.concatenate((x,z),1)
        return np.where((d!=0)&(p>0)&(p<1),m+d>=0,base)
    off_a,off_r = np.zeros_like(da),np.zeros_like(dr)
    bits = dict(orig=base,reason=endpoint(off_a,dr),action=endpoint(da*ask,off_r),
                live=endpoint(da*ask,dr),moved=endpoint(moved*ask,dr),
                reverse_action=endpoint(-da*ask,dr),reverse_reason=endpoint(da*ask,-dr),
                all_actions=endpoint(da,dr),all_moved=endpoint(moved,dr))
    if (not np.array_equal(bits['reason'][:,:4],base[:,:4]) or
            not np.array_equal(bits['live'][:,4:],bits['reason'][:,4:]) or
            ((bits['live'][:,:4]!=base[:,:4])&~ask).any()):
        raise AssertionError('Wrong write authority')
    return bits


@torch.no_grad()
def run(root,config,dest,smoke=False):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Fresh output outside the historical run required')
    net,train,test,cfg,scale,dep,tau,ref = init(root,config)
    for block in net.foundation.dino.backbone.blocks:
        block.attn.register_forward_hook(discard_maps)
    names = [r.file_name for r in train.samples]
    roles = split(names)
    roles['test'] = list(range(len(test)))
    if smoke:
        roles = {k:v[:(32 if k=='test' else 128)] for k,v in roles.items()}
    ident = dict(reference=WEIGHT,decoder=DECODER,archive=ARCHIVE,config=file_sha256(config),smoke=smoke,batch=4,
                 discard_visualization_buffers=True,
                 roles={k:dict(n=len(v),sha=object_sha256([(test if k=='test' else train).samples[i].file_name
                                                           for i in v])) for k,v in roles.items()})
    atomic(dest/'manifest.json',ident)
    print('STRONG_START',ident,flush=True)
    stats = dict(action={},reason={})
    slices = dict(action=slice(4),reason=slice(4,25))
    heads,diagnostics = {},{}
    for role,ids in roles.items():
        final = role=='test'
        ds = test if final else train
        rows,seen = [],[]
        # Eager DINO retains large attention matrices; larger batches spill into WDDM shared memory.
        for cpu in loader(ds,ids,cfg,ident['batch'],0 if smoke else 2,20260806):
            p,a,r,f,out = rgb(net,cpu['image'].cuda(),scale,dep,retain_map=True)
            files = list(cpu['file_name'])
            y = truth(cpu)
            if final:
                errors = check(ref,len(seen),files,y,p,a,r,f,tau)
                if any(errors.values()):
                    raise ValueError('Historical RGB mismatch at '+str((len(seen),errors)))
            c,v,m = signals(out,p,a,r,f,tau,final)
            del out
            seen.extend(files)
            if role=='direction':
                for k,sl in slices.items():
                    t = statistics(c[k],y[:,sl].to(m.device),dict(signal=v[k]),.2+torch.exp(-m[:,sl].abs()))
                    for key,val in t.items():
                        if key in stats[k]:
                            stats[k][key].add_(val)
                        else:
                            stats[k][key] = val
            else:
                values = {k:(z*directions['action' if k=='moved' else k]).sum(-1) for k,z in v.items()}
                save = dict(y=y,p=p,m=m,ca=c['action'],cr=c['reason'],**values)
                rows.append({k:t.cpu().numpy() for k,t in save.items()})
            if len(seen)==4 or len(seen)%500==0 or len(seen)==len(ids):
                print('STRONG',role,len(seen),len(ids),'peak_MiB',torch.cuda.max_memory_reserved()//2**20,flush=True)
            del v,c
        if seen!=[ds.samples[i].file_name for i in ids]:
            raise ValueError('Unexpected input sequence')
        if role=='direction':
            directions = {k:fit(st)['signal'] for k,st in stats.items()}
            stats.clear()
            continue
        t = {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
        if any(not np.isfinite(z).all() for z in t.values()):
            raise ValueError('Non-finite probe')
        m,y,p = t['m'],t['y'].astype(bool),t['p']
        if role=='scale':
            for k,sl in slices.items():
                heads[k],diagnostics[k] = learn(t['c'+k[0]],t[k],m[:,sl],y[:,sl],source_folds(seen))
            atomic(dest/'fit.json',diagnostics)
            continue
        da = shifted(t['ca'],t['action'],heads['action'])
        dr = shifted(t['cr'],t['reason'],heads['reason'])
        if role=='route':
            rule = fit_rule(m[:,:4],y[:,:4],da,source_folds(seen))
            params = {k:{j:torch.from_numpy(z) for j,z in row.items()} for k,row in heads.items()}
            atomic(dest/'head.pth',dict(**ident,weights=params,rule=torch.from_numpy(rule['values']),
                                       directions={k:v.cpu() for k,v in directions.items()}))
            saved = torch.load(dest/'head.pth',map_location='cpu',weights_only=True)
            if saved['reference']!=WEIGHT or saved['roles']!=ident['roles']:
                raise ValueError('Export mismatch')
            heads = {k:{j:z.numpy() for j,z in row.items()} for k,row in saved['weights'].items()}
            directions = {k:z.cuda() for k,z in saved['directions'].items()}
            rule['values'] = saved['rule'].numpy()
            atomic(dest/'rule.json',{k:z.tolist() for k,z in rule.items()})
            continue
        if not smoke and len(seen)!=4572:
            raise ValueError('Incomplete reproduction')
        ask = select(m[:,:4],rule['values'])
        moved = shifted(t['ca'],t['moved'],heads['action'])
        bits = apply(m,p,tau.numpy(),da,dr,ask,moved)
        scores = {k:metrics(y,z) for k,z in bits.items()}
        if not smoke and not np.allclose([scores['orig'][k] for k in NAMES],SCORES,atol=1.e-10,rtol=0):
            raise AssertionError('Reproduction failed')
        src,overlap = groups(seen,names)
        ci = paired(y,bits,src,100 if smoke else 5000,24251)
        sub = {k:summarize(y[idx],bits['orig'][idx],bits['live'][idx])
               for k,idx in [('same',overlap),('new',~overlap)] if idx.any()}
        changes = {k:detail(y,bits['orig'],b) for k,b in bits.items()}
        save_table(dest/'endpoints.npz',dict(**bits,names=seen,ask=ask,y=y))
        report = dict(**ident,full_match=not smoke,exact_rows=len(y),metrics=scores,paired=ci,
                      head=file_sha256(dest/'head.pth'),reads=ask.sum(0).tolist(),subgroups=sub,changes=changes,
                      scope='Frozen historical Stage C saw all training images. Train-only head roles. '
                            'Test-selected internal audit enumerates all actions and paired controls; '
                            'logical purchases do not imply wall-clock savings. No sequence or feedback claim.')
        atomic(dest/'test.json',report)
        print('STRONG_DONE',report['reads'],{k:[round(row[s],6) for s in NAMES] for k,row in scores.items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('root','config','dest'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):
        run(**vars(parser.parse_args()))

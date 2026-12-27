"""Locked full-head 2x2 dissection of input-dependent predicate queries, without retraining."""
import argparse
from pathlib import Path
import numpy as np
import torch
from ci33_jec_reference import (image, model, check_inputs, RUN, read, check, audit, dataset, batches,
                                 atomic, digest_state, log, atomic_npz, file_sha256)
from ci33_mid_probe import prepare
from ci33_ground_verify import digest


PLAN = dict(n=4572, reference=1312, batch=5, views=['native','reflected'], mirror=.25,
            condition='Replace selected tanh inputs to rq by training-set view means only',
            arms=['live','actions','reasons','constant','without_self','without_peers'],
            primary='live versus actions: incremental reason conditioning at original action conditioning',
            scope='frozen mechanism audit only; development previously selected; no candidate selection')


def substitute(x, mean, mode):
    if mode=='constant':
        return mean
    if mode=='actions':
        return torch.cat((x[:,:4],mean[:,4:]),1)
    if mode=='reasons':
        return torch.cat((mean[:,:4],x[:,4:]),1)
    raise ValueError(mode)


def intervention(d, mean, mode):
    if mode in ('actions','reasons','constant'):
        return d.rq.register_forward_pre_hook(lambda module,args:(substitute(args[0],mean,mode),))
    # Preserve the native GEMM shape and rounding: one counterfactual input per reason query.
    def diagonal(module,args,out):
        check(mode in ('without_self', 'without_peers'), 'Unknown path')
        x = args[0]
        base, replacement = (x,mean) if mode=='without_self' else (substitute(x,mean,'actions'),x)
        rows=[]
        for j in range(21):
            t = base.clone()
            t[:,4+j] = replacement[:,4+j]
            rows.append(torch.nn.functional.linear(t,module.weight,module.bias)[:,128*j:128*(j+1)])
        return torch.cat(rows,1)
    return d.rq.register_forward_hook(diagonal)


def pair(t):
    return torch.stack(t.chunk(2),1)


@torch.no_grad()
def run(data,root,smoke):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    ref = data/RUN
    prior = data/'ci33_jec_reference01'
    m,_,_,names,*_ = check_inputs(data,ref)
    head = ref/'epoch_12.pth'
    best = read(ref/'COMPLETE.json')['best']
    check(best['epoch']==12 and best['checkpoint']==audit.sha(head), 'Checkpoint')
    p = image.load_model(head,data/'dinov2_vits14_reg4_pretrain.pth','cuda')
    p.backbone.eval()
    check(p.digest==best['weights'] and digest_state(p.backbone.state_dict())==m['public'],'Weights')
    train,_,cal,_,_,_ = prepare(data)
    ds = dataset(Path(read(data/'ci33_local_rgb.json')['images']),'test')
    scan = read(data/'ci27_scan01/data.json')
    np.testing.assert_array_equal(names,[s.file_name for s in ds.samples])
    check(not set(names)&{train.samples[i].file_name for i in cal},'Membership')
    check(read(prior/'COMPLETE.json')['sha']==audit.sha(prior/'outputs.npz'),'Local baseline')
    with np.load(prior/'outputs.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],names)
        previous = f['live']
    code = ['ci33_query_factor_rgb.py','ci33_query_probe.py','ci33_witness.py','ci33_image.py','ci33_mid_probe.py',
            'ci33_trial.py','ci28_regfull.py','ci28_trunk.py']
    meta = dict(plan=PLAN,parent=m['identity'],checkpoint=best['checkpoint'],weights=p.digest,
                train_indices=digest(list(cal)),reference=audit.sha(prior/'COMPLETE.json'),
                code={k:audit.sha(Path(__file__).with_name(k)) for k in code})
    meta['identity'] = digest(meta)
    if not smoke:
        root.mkdir(exist_ok=False)
        atomic(root/'manifest.json',meta)
        log(root,'init',identity=meta['identity'])
    acc = torch.zeros(2,25,device='cuda',dtype=torch.double)
    pos=0
    for batch,ix in batches(train,cal,5,0):
        check(all(file_sha256(train.samples[i].image_path)==scan['hashes'][i] for i in ix),'Train RGB')
        field = p.net['field'](image.encode(p,batch['image'].cuda()))
        acc += pair(field['z'].tanh()).double().sum(0)
        pos += len(ix)
        if smoke:
            break
        if pos==5 or pos%400==0 or pos==len(cal):
            log(root,'train',n=pos)
    check(smoke or pos==1312,'Training reference')
    mean = (acc/pos).float()
    rows={}
    pos=0
    for batch,ix in batches(ds,list(range(len(ds))),5,0):
        check(all(file_sha256(ds.samples[i].image_path)==scan['test_hashes'][i] for i in ix),'RGB')
        raw = image.encode(p,batch['image'].cuda())
        field,live,aux,_,_ = model.predict(p.mod,p.net,raw,'live')
        sl = slice(pos,pos+len(ix))
        pos += len(ix)
        np.testing.assert_array_equal(pair(live['z']).cpu().numpy(),previous[sl])
        a = mean.repeat_interleave(len(ix),dim=0)
        def add(k,v):
            rows.setdefault(k,[]).append(pair(v).cpu().numpy())
        add('live',live['z'])
        for k in PLAN['arms'][1:]:
            hook = intervention(p.net['detail'],a,k)
            try:
                f,q,ctx,_,_ = model.predict(p.mod,p.net,raw,'live')
            finally:
                hook.remove()
            check(torch.equal(f['z'],field['z']) and (ctx['ar'].gt(0).sum(-1)==48).all() and
                  (ctx['aa'].gt(0).sum(-1)==96).all(), 'Unintended path')
            add(k,q['z'])
            for key in ('aa','ar'):
                add(k+'_'+key,(aux[key].gt(0)&ctx[key].eq(0)).sum(-1).byte())
        if smoke:
            print('FACTOR_OK',meta['identity'],pos,len(rows))
            return
        if pos==5 or pos%500==0 or pos==4572:
            log(root,'rgb',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
    check(pos==4572 and digest_state(p.net.state_dict())==p.digest and digest_state(p.backbone.state_dict())==m['public'],'Drift')
    sha = atomic_npz(root/'outputs.npz',names=names,reference=mean.cpu().numpy(),**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(n=pos,sha=sha,identity=meta['identity']))
    log(root,'complete',identity=meta['identity'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    run(**vars(ap.parse_args()))

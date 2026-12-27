"""Read original RGB once. Archive scalar diagnostics only, never a visual feature map."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
import ci33_claim as core
import ci33_arbitrate_rgb as rgb
from ci33_mid_probe import prepare, batches, audit, check, atomic, log, read, digest_state, atomic_npz, object_sha256
from ci33_jec_reference import file_sha256


def shape(n):
    return dict(views=(n,2,25), energy=(n,2,16), moments=(n,2,25,4),
                act=(n,2,3,4,4), exp=(n,2,3,21,6))


def validate(rows, n):
    check(set(rows) == set(shape(n)), 'Unexpected diagnostics')
    for k, dims in shape(n).items():
        a = rows[k]
        check(a.shape == dims and np.isfinite(a).all(), 'Bad rows: ' + k)
        if k in ('act', 'exp'):
            mass = a[..., :dims[-1]//2]
            check(mass.min() >= -1e-12 and mass.max() <= 1+1e-12 and
                  mass[..., :2].sum(-1).max() <= 1+1e-12, 'Not a partition')
            np.testing.assert_array_equal(mass[:,:,0], mass[:,:,2])


def protocol(data, p, ids, names, part):
    files = ['claim', 'claim_rgb', 'witness', 'bpe', 'arbitrate_rgb', 'query_probe', 'trial']
    m = dict(plan=core.PLAN, part=part, n=len(ids), order=object_sha256(names),
             weights=rgb.WEIGHT, public=read(data/'ci29_ci33fine01/manifest.json')['frozen'],
             scan=audit.sha(data/'ci27_scan01/data.json'), device=torch.cuda.get_device_name(),
             torch=str(torch.__version__), scripts={k:audit.sha(Path(__file__).with_name('ci33_'+k+'.py')) for k in files})
    check(digest_state(p.net.state_dict())==m['weights'] and digest_state(p.backbone.state_dict())==m['public'], 'Weights')
    m['identity'] = object_sha256(m)
    return m


@torch.no_grad()
def run(data, root, part, smoke, resume):
    torch.set_num_threads(3); torch.set_float32_matmul_precision('high')
    ds, fit, cal, outer, _, g = prepare(data); ids = dict(fit=fit, outer=outer, cal=cal)[part]
    check(not set(g[fit]) & set(g[outer+cal]) and not set(g[outer]) & set(g[cal]), 'Leaking prefix')
    if part != 'fit':
        gate = read(root/'fit'/'screen.json')
        check(gate['pass'] and gate['source']==read(root/'fit'/'COMPLETE.json')['sha'], 'Failed gate')
    p = rgb.setup(data, data/'ci33_mid01'); scan=read(data/'ci27_scan01/data.json')
    names = [ds.samples[i].file_name for i in ids]; m = protocol(data, p, ids, names, part)
    root = root/part; ident = m['identity']; step=core.PLAN['batch']; block=20*step
    if not smoke:
        if resume:
            check(read(root/'manifest.json') == m and not (root/'COMPLETE.json').exists(), 'Run mismatch')
        else:
            root.mkdir(parents=True, exist_ok=False); atomic(root/'manifest.json',m);log(root,'init',identity=ident)
    result = {}; hashes = []
    for j in range(math.ceil(len(ids)/block)):
        i = j*block; subset = ids[i:i+block]; path=root/f'block_{j:02d}.npz'; rec=path.with_suffix('.json')
        if resume and rec.exists():
            h=read(rec); check(h['id']==ident and h['sha']==audit.sha(path) and h['offset']==i,'Resume integrity')
            with np.load(path, allow_pickle=False) as d: data_rows = dict(d)
            sha=h['sha']; validate(data_rows,len(subset))
        else:
            rows = {}; count = 0
            for batch, ix in batches(ds, subset, step, 0):
                np.testing.assert_array_equal(ix, subset[count:count+len(ix)])
                check(all(file_sha256(ds.samples[t].image_path)==scan['hashes'][t] for t in ix), 'RGB drift')
                seed = core.PLAN['seed'] + i + count + 20000*['fit','outer','cal'].index(part)
                gen = torch.Generator(device='cuda').manual_seed(seed)
                raw = rgb.image.encode(p, batch['image'].cuda()); vals = core.observe(p,raw,gen); del raw
                validate(vals,len(ix)); count += len(ix)
                if smoke:
                    print('CLAIM_SMOKE', ident, shape(count), torch.cuda.max_memory_reserved()//2**20, flush=True);return
                if i==0 and count==step: log(root,'first',n=count,peak=torch.cuda.max_memory_reserved()//2**20)
                for k,a in vals.items(): rows.setdefault(k,[]).append(a)
            check(count==len(subset), 'Dropped input')
            data_rows = {k:np.concatenate(v) for k,v in rows.items()}; validate(data_rows,count)
            sha = atomic_npz(path,**data_rows);atomic(rec,dict(id=ident,offset=i,sha=sha))
            log(root,'read',n=i+count,sha=sha,peak=torch.cuda.max_memory_reserved()//2**20)
        hashes.append(sha)
        for k,a in data_rows.items():result.setdefault(k,[]).append(a)
    out = {k:np.concatenate(v) for k,v in result.items()};validate(out,len(names))
    check(len(set(names))==len(ids) and protocol(data,p,ids,names,part)==m, 'Incomplete or altered inputs')
    sha = atomic_npz(root/'scores.npz', names=np.asarray(names), **out)
    atomic(root/'COMPLETE.json',dict(identity=ident, sha=sha, n=len(names), blocks=hashes, manifest=audit.sha(root/'manifest.json')))
    log(root,'complete',sha=sha,n=len(names))


if __name__=='__main__':
    import msvcrt
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--part',choices=('fit','outer','cal'),default='fit');ap.add_argument('--resume',action='store_true')
    ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    if a.smoke:run(**vars(a));raise SystemExit
    a.root.mkdir(exist_ok=True)
    with (a.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(a))
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

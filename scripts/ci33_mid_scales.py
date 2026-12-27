"""One frozen RGB pass. Save low-dimensional predicate statistics, never trunk features."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_mid_probe as src
from ci33_mid_verify import predictions
from ci33_full_verify import audit, check, read, dec, digest
from fate_oia.engine.ci26_base import atomic, log, digest_state
from fate_oia.engine.ci27_replay import atomic_npz


STATS = ['mean', 'sd', 'outer_x', 'down', 'spread_x', 'spread_y', 'adjacency', 'view_iou', 'tail_gap']
PLAN = dict(layer=7, channels=list(range(15,21)), arms=list(src.ARMS[:3]), features=STATS,
            n=3124, topk=48, mirror=.25, uses_development=False, feature_cache=False)


def measures(maps, original):
    # Always use the exact same affine readout for mean, top and geometry.
    m=maps[:3,:,15:]; peak,loc=m.topk(48,-1,sorted=False)
    torch.testing.assert_close(peak.mean(-1),original[:3,:,15:],rtol=0,atol=0)
    x=(loc%80).float().add(.5).div(40.).sub(1.)
    y=(loc//80).float().add(.5).div(22.5).sub(1.)
    side=x.new_tensor([-1,-1,-1,1,1,1]);mask=torch.zeros_like(m,dtype=torch.bool).scatter_(-1,loc,True)
    mask=mask.unflatten(-1,(45,80)); a,b=mask.chunk(2,dim=1)
    other=torch.cat((b,a),dim=1)[:,:,[3,4,5,0,1,2]].flip(-1)
    hit=(mask&other).sum((-1,-2)).float()
    links=(mask[...,1:,:]&mask[...,:-1,:]).sum((-1,-2))+(mask[...,:,1:]&mask[...,:,:-1]).sum((-1,-2))
    stat=torch.stack((m.mean(-1),m.std(-1,unbiased=False),x.mean(-1)*side,y.mean(-1),
                      x.std(-1,unbiased=False),y.std(-1,unbiased=False),links.float()/96,hit/(96-hit),
                      peak.topk(8,-1).values.mean(-1)-peak.mean(-1)),-1)
    return torch.stack(stat.chunk(2,dim=1),2).permute(1,0,2,3,4).cpu().numpy()


@torch.no_grad()
def run(data,mid,root,resume):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high'); device='cuda'
    parent,parts=predictions(data,mid);gate=read(mid/'gate.json');ds,_,_,ids,_,_=src.prepare(data)
    check(parent['micro']==10 and gate['source']==audit.sha(mid/'cal.npz') and gate['spatial_screen'] and
          all(j in gate['spatial'] and gate['rows'][j]['source']==0 for j in PLAN['channels']),'Not admitted')
    fit=torch.load(mid/'fit.pth',weights_only=True,map_location='cpu'); check(fit['identity']==parent['identity'],'Head identity')
    head=src.Probe(torch.tensor(parent['prior']));head.load_state_dict(fit['head']);head.to(device).eval()
    check(digest_state(head.state_dict())==read(mid/'COMPLETE.json')['trained'],'Wrong head')
    model=src.trunk.RegSmall(data/'dinov2_vits14_reg4_pretrain.pth').to(device).eval()
    names=np.asarray([ds.samples[i].file_name for i in ids]);path=root/'summary.npz'
    with np.load(mid/'outer.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],names);expected=f['logits']
    np.testing.assert_array_equal(names,parts['outer'][4])
    m=dict(plan=PLAN,parent=audit.sha(mid/'COMPLETE.json'),gate=audit.sha(mid/'gate.json'),order=digest(names.tolist()),
           micro=10,code=audit.sha(Path(__file__)))
    ident=m['identity']=digest(m);rows=[];pos=0
    if resume:
        check(m==read(root/'manifest.json'),'Resume mismatch')
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                check(str(f['identity'])==ident,'Journal');pos=len(f['names']);rows.append(f['stats'])
                np.testing.assert_array_equal(names[:pos],f['names']);np.testing.assert_array_equal(expected[:pos],f['replay'])
    else:atomic(root/'manifest.json',m)
    log(root,'init',identity=ident,start=pos)
    for j,(batch,ix) in enumerate(src.batches(ds,ids[pos:],10,0),1):
        im=batch['image'].cuda();maps=head(src.features(model,torch.cat((im,im.flip(-1)))))
        reference=src.pool(maps,head.linear.bias);actual=torch.stack(reference.chunk(2,dim=1),2).permute(1,0,2,3).cpu().numpy()
        np.testing.assert_array_equal(actual,expected[pos:pos+len(ix)])
        rows.append(measures(maps,reference));pos+=len(ix)
        if j==1 or j%40==0 or pos==len(ids):
            atomic_npz(path,names=names[:pos],identity=np.asarray(ident),stats=np.concatenate(rows),replay=expected[:pos])
            log(root,'exact',n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
    with np.load(path,allow_pickle=False) as f:
        x=f['stats'];check(x.shape==(3124,3,2,6,len(STATS)) and np.isfinite(x).all(),'Incomplete')
        np.testing.assert_array_equal(x[:,:,0,:,7],x[:,:,1,[3,4,5,0,1,2],7]);np.testing.assert_array_equal(f['replay'],expected)
        check((expected[:,:3,:,15:]>=x[...,0]-1.e-5).all(),'Top below global')
    atomic(root/'COMPLETE.json',dict(identity=ident,n=pos,sha=audit.sha(path),exact=int(expected.size)))
    log(root,'complete',n=pos,identity=ident)


if __name__=='__main__':
    import msvcrt
    ap=argparse.ArgumentParser()
    for key in ('data','mid','root'):ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--resume',action='store_true');args=ap.parse_args();args.root.mkdir(exist_ok=args.resume)
    check(not (args.root/'COMPLETE.json').exists(),'Already completed')
    with (args.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(args))
        except Exception as exc:log(args.root,'failed',error=str(exc)[:400]);raise
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

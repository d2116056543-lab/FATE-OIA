"""Forward-only transfer of the locked lateral reason statistic to the full CI33 checkpoint."""
import argparse
from pathlib import Path
import numpy as np
import torch

from ci33_jec_reference import (image,model,check_inputs,RUN,read,check,audit,dataset,batches,
                                 atomic,digest_state,log,atomic_npz,file_sha256)
from ci33_bpe_replication import source,RECEIPT
from ci33_bpe import gather,patch_stats,PI
from ci33_ground_verify import digest


PLAN=dict(primary='side_reason',n=4572,batch=5,seed=334095,weight_epoch=12,fit=0,cache=False,
          independent_test=False,mirror=.25,controls=['variance','outside','wrong_side','mean'],
          gate='reason macro and equal-volume reason TP improve, no action macro decrease; report '
               'paired intervals and controls separately. Not a full-training or blind result.')


def lateral(stats,params):
    # No mean term, no action calibration, and no dependence on other test images.
    p=params['bipolar'];w=np.asarray(p['coef'])[13:];u=np.asarray(p['mean'])[13:]
    check(w.shape==u.shape==(12,4) and not w[:,::2].any() and not u[:,::2].any(),'Unexpected channels')
    return ((stats[:,:,[1,2]]-u[:,1::2])*w[:,1::2]).sum(-1)


def extract(head,raw,aux,gen):
    v=torch.nn.functional.layer_norm(head.kv(raw.flatten(1,2)).chunk(2,-1)[1],(128,))
    w,inside,outside=gather(v,aux['ar'][:,9:],48,gen)
    torch.testing.assert_close((w.double()[...,None]*inside.double()).sum(2),aux['hr'][:,9:].double(),rtol=.002,atol=.003)
    def stats(patches):
        z=(patches*head.rout[9:,None]).sum(-1);a,f=patch_stats(z,w).chunk(2)
        return (.75*a+.25*f[:,(PI[13:]-13).tolist()]).cpu().numpy()
    return stats(inside),stats(outside)


@torch.no_grad()
def collect(data,root):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    ref=data/RUN;m,y,_,names,*_=check_inputs(data,ref);head=ref/'epoch_12.pth'
    pilot,params=source(data);best=read(ref/'COMPLETE.json')['best']
    check(best['epoch']==12 and best['checkpoint']==audit.sha(head) and pilot['spec']['tau']==m['tau'],'Transfer protocol')
    old=data/'ci33_jec_reference01';target=old/'outputs.npz'
    check(audit.sha(target)==read(old/'COMPLETE.json')['sha'],'Reference hash')
    ds=dataset(Path(read(data/'ci33_local_rgb.json')['images']),'test')
    p=image.load_model(head,data/'dinov2_vits14_reg4_pretrain.pth','cuda');p.backbone.eval()
    check(p.digest==best['weights'] and digest_state(p.backbone.state_dict())==m['public'],'Weights')
    hashes=read(data/'ci27_scan01/data.json')['test_hashes']
    np.testing.assert_array_equal(names,[s.file_name for s in ds.samples]);np.testing.assert_array_equal(y,[s.action+s.reason for s in ds.samples])
    with np.load(target,allow_pickle=False) as d:
        np.testing.assert_array_equal(names,d['names']);expected=d['live']
    meta=dict(plan=PLAN,ref=audit.sha(target),weights=p.digest,backbone=m['public'],spec=p.spec,fit_receipt=RECEIPT,
              code={k:audit.sha(Path(__file__).with_name(k)) for k in ['ci33_bpe_transfer.py','ci33_bpe_replication.py',
                    'ci33_bpe.py','ci33_image.py','ci33_query_probe.py','ci33_jec_reference.py']})
    ident=meta['identity']=digest(meta);root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta);log(root,'init',identity=ident)
    gen=torch.Generator(device='cuda').manual_seed(PLAN['seed']);rows={};pos=0
    for batch,ix in batches(ds,list(range(len(ds))),PLAN['batch'],0):
        np.testing.assert_array_equal(ix,np.arange(pos,pos+len(ix)))
        check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'Image mismatch')
        raw=image.encode(p,batch['image'].cuda());_,live,aux,_,_=model.predict(p.mod,p.net,raw,'live')
        views=torch.stack(live['z'].chunk(2),1).cpu().numpy();np.testing.assert_array_equal(views,expected[pos:pos+len(ix)])
        a,c=extract(p.net['detail'],raw,aux,gen);delta=lateral(a,params)
        check(np.isfinite(delta).all(),'Nonfinite readout')
        for k,v in dict(views=views,inside=a,outside=c,delta=delta).items():rows.setdefault(k,[]).append(v)
        pos+=len(ix)
        if pos==5 or pos%500==0 or pos==len(ds):log(root,'rgb',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
    check(pos==PLAN['n'] and digest_state(p.net.state_dict())==p.digest and digest_state(p.backbone.state_dict())==m['public'],'Coverage')
    sha=atomic_npz(root/'pred.npz',names=names,**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(n=pos,sha=sha,identity=ident));log(root,'complete',identity=ident)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    collect(**vars(ap.parse_args()))

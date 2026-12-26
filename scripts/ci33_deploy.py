"""RGB replay of the frozen CI33 decoder. Activation inputs are just the two image views."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import ci29_parent as parent
import ci30_audit as audit
from ci33_predict import infer,load_spec
from ci33_axis import export


def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()


def replay(root):
    from fate_oia.engine.ci26_base import OrderedImages,log,truth,atomic,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    root.mkdir(exist_ok=False);p=parent.prepare('full')
    m=parent.read(Path('../ci29_single_full01/manifest.json'))
    labels=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in p.fit],bool)
    audit.save(root/'decoder.json',export(labels,m));del labels
    spec=load_spec(root/'decoder.json')
    audit.require(p.ck==spec['parent'] and np.array_equal(spec['tau'],p.tau),'Frozen model mismatch')
    meta=dict(parent=p.ck,public=p.public,decoder=audit.sha(root/'decoder.json'),models=1,views=2,
              feature_cache=False,fit=16082,development=4572,independent_test=False,
              source={f.name:audit.sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    meta['identity']=object_sha256(meta);atomic(root/'manifest.json',meta)
    mod=vars(p.mod);ck={'tau':p.tau};pos=0;out=[];batches=[]
    loader=OrderedImages(p.eval_ds,p.cfg,30,3,parent.SEED+1)
    for b in loader.order(p.outer):
        n=check_batch_names([b],p.names,pos)
        prob,bits=infer(mod,p.net,p.backbone,ck,b['image'].cuda(non_blocking=True),spec)
        audit.require(np.array_equal(truth(b).numpy(),p.y[pos:pos+n]),'Label drift')
        out.append(bits);batches.append(prob);pos+=n
        if pos==n or pos%900==0 or pos==len(p.outer):log(root,'checked',n=pos)
    pred=np.concatenate(out);all_p=np.concatenate(batches);y=p.y.astype(bool)
    audit.require(pos==4572 and pred.size==114300 and np.isfinite(all_p).all() and
        digest(np.array(p.names))=='f3b4795e3a4c205fcd3f4e994f11b0d51d53dd43c218ae0656081c7417f4b5a2' and
        digest(y)=='58c81e04f48128c2b23cab29c131412d6039f2f3caa2e533c891815d73f2876a' and
        digest(pred)=='d53afbe069c99966a44865a88c9f7b25ce2501c331de38267abf1e2d7b52a400','RGB decision mismatch')
    audit.require(digest_state(p.net.state_dict())==m['head_state'] and digest_state(p.backbone.state_dict())==p.public,'Weights changed')
    h=atomic_npz(root/'proof.npz',bits=np.packbits(pred,axis=1),names_sha=np.array(digest(np.array(p.names))))
    score=audit.evaluate(y,pred,all_p,pred)['f1']
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],exact=True,n=pos,bits=pred.size,bit_sha=digest(pred),
           scores=score,files={'decoder.json':meta['decoder'],'proof.npz':h}))
    log(root,'complete',n=pos,score=score)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);replay(p.parse_args().root)

"""One RGB pass over the original fitting images; keep only tiny sufficient statistics."""
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ci33_tangent as method
import ci33_risk_trial as tr
from ci29_parent import check,prepare,read,sha
from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,load,log,object_sha256,truth
from fate_oia.engine.train_ci26 import check_batch_names


@torch.no_grad()
def run(root,smoke):
    parent=root.parent/'ci29_ci33risk01';m=read(parent/'manifest.json');e=read(parent/'COMPLETE.json')
    check(m['identity']==e['identity']==method.PARENT and sha(parent/'last.pth')==e['checkpoint']==method.CHECKPOINT
          and sha(parent/'pred.npz')==e['files']['pred.npz']==method.PRED,'Parent provenance')
    p=prepare('pilot');groups=np.asarray(p.groups);parts=[p.fit,p.cal,p.outer]
    check(p.public==m['public'] and [object_sha256(q) for q in parts]==m['split'] and
          not set(groups[p.fit])&set(groups[np.r_[p.cal,p.outer]]),
          'Split or frozen backbone')
    ck=load(parent/'last.pth');check(ck['identity']==method.PARENT and ck['step']==1556,'Bad step')
    init=tr.study.old.fresh(p)['paired'];nets=nn.ModuleDict({k:copy.deepcopy(init) for k in method.ARMS}).eval()
    for k,h in nets.items():
        h.load_state_dict({name[len(k)+1:]:v for name,v in ck['nets'].items() if name.startswith(k+'.')})
        check(digest_state(h.state_dict())==e['trained'][k],'Head drift')
    del ck,init
    edges={k:(h['field'].signs*F.softplus(h['field'].factor)).cpu().numpy() for k,h in nets.items()}
    meta=dict(plan=method.PLAN,split=m['split'],public=m['public'],trained={k:e['trained'][k] for k in nets},
              checkpoint=e['checkpoint'],source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    ident=meta['identity']=object_sha256(meta)
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta);log(root,'init',identity=ident)
    ids=p.fit[:30] if smoke else p.fit;names=[p.ds.samples[i].file_name for i in ids]
    targets=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
    loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 3,334092);pos=0
    total={k:np.zeros((2,18,19)) for k in nets}
    for batch in loader.order(ids):
        n=check_batch_names([batch],names,pos);y=targets[pos:pos+n];np.testing.assert_array_equal(truth(batch).numpy(),y)
        raw=tr.run4.encode(p,batch['image'].cuda(non_blocking=True))
        for k,h in nets.items():
            if not pos:tr.run4.exact_path(p,h,raw)
            state=tr.run4.diag.extract(p.mod,h,raw,False);head=h['detail']
            loc,_,_,_=tr.run4.diag.read(p.mod,h,state,state['live'])
            views=torch.stack(loc['z'].chunk(2),1).cpu().numpy()
            val=F.layer_norm(head.kv(raw.flatten(1,2)).chunk(2,-1)[1],(128,))
            weights,i=state['ar'][:,9:].topk(48,-1)
            x=val[torch.arange(len(val),device=val.device)[:,None,None],i]
            a,b=tr.patch.patch_stats((x*head.rout[9:,None]).sum(-1),weights).chunk(2)
            obs=(.75*a+.25*b[:,(method.dec.PI[13:]-13).tolist()])[:,:,[1,2]].cpu().numpy()
            total[k]+=method.stats(views,obs,edges[k],m['prior'],y)
        pos+=n
        if not smoke and (pos==30 or pos%1500==0 or pos==len(ids)):log(root,'fit',n=pos)
    check(pos==len(ids) and len(set(names))==pos and digest_state(p.backbone.state_dict())==p.public and
          all(digest_state(h.state_dict())==e['trained'][k] for k,h in nets.items()),'State or coverage')
    for u in total.values():
        for flag in (0,1):check(np.isfinite(method.solve(u,flag)).all(),'Nonfinite coefficients')
    if smoke:print('TRAIN_OK',ident,flush=True);return
    check(pos==11646,'Partial fit')
    out=dict(identity=ident,n=pos,order=object_sha256(names),stats={k:t.tolist() for k,t in total.items()})
    atomic(root/'COMPLETE.json',out);log(root,'complete',n=pos,digest=sha(root/'COMPLETE.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true');a=parser.parse_args();check(not a.root.exists(),'Occupied path')
    try:run(**vars(a))
    except Exception as exc:
        if a.root.is_dir():log(a.root,'failed',message=str(exc)[:350])
        raise

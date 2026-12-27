"""Frozen RGB replay: separate evidence address from multiplicative scoring."""
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ci29_parent import prepare, check, sha, read, SEED
from ci33_trial import encode
import ci33_align as train
import ci33_quartets as square
from ci33_increment import norm, extract, PI

SOURCE='e3bccff397c3267829cbb5653f9161a8193041b5f8428f3ac55f5d25c7ecb4a7'
ARMS=('original','write','split','strata','sham','shared')


def intervention(h,s,query,c):
    # Keep the recipient's direct semantic input. Only query and product vary.
    m=h['detail'];f=h['field']
    feat,att=train.old.read(query,s['k'],s['v'],96)
    direct=m.path[0](feat);prod=m.path[2](feat*m.path[3](c).tanh())
    def delta(v,w):return (F.gelu(norm(v))*w).sum(-1)
    if hasattr(m,'aout_c'):
        v=delta(direct+prod,m.aout); correction=v+delta(m.path[1](s['c']),m.aout_c)
    else:
        correction=delta(direct+m.path[1](s['c'])+prod,m.aout);v=delta(direct+prod,m.aout)
    return v,correction,att


def gather(field,ix):
    return field.gather(0,ix[...,None].expand_as(field))


def restored(x):
    a,b=x.chunk(2);return .75*a+.25*b[:,PI]


def load_heads(p,base):
    from fate_oia.engine.ci26_base import load,digest_state
    m,e=[read(base/k) for k in ('manifest.json','COMPLETE.json')]
    check(m['identity']==e['identity']==SOURCE and e['steps']==1556 and e['exact'] and m['public']==p.public,'Parent')
    check(sha(base/'last.pth')==e['checkpoint'] and sha(base/'pred.npz')==e['files']['pred.npz'],'Corrupt parent')
    check(all(sha(Path(__file__).parent/k)==v for k,v in m['source'].items()),'Source drift')
    ref=train.old.fresh(p)['paired'];nets=torch.nn.ModuleDict({k:copy.deepcopy(ref) for k in ARMS})
    for k in ARMS[2:]:train.attach(nets[k])
    ck=load(base/'last.pth');check(ck['step']==1556 and ck['identity']==SOURCE,'Checkpoint')
    nets.load_state_dict(ck['nets']);nets.eval()
    check(all(digest_state(h.state_dict())==e['trained'][k] for k,h in nets.items()),'Head drift')
    return nets,e


@torch.no_grad()
def evaluate(root,p,nets,base,rows,smoke):
    from fate_oia.engine.ci26_base import OrderedImages,truth,log
    from fate_oia.engine.train_ci26 import check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    with np.load(base/'pred.npz',allow_pickle=False) as d:
        check(d['names'].tolist()==p.names and np.array_equal(d['y'],p.y),'Label drift')
        reference={k:d[k+'_views'] for k in ARMS};donor=d['donor']
    loader=OrderedImages(p.eval_ds,p.cfg,30,1 if smoke else 3,SEED+1)
    import ci33_ordered as ordered
    result={};device='cuda';bank={}
    def store(key,x):result.setdefault(key,[]).append(x.cpu().numpy())
    for section in ('ordered',):
        ids=np.arange(len(p.names))
        if smoke:ids=ids[:30]
        names=[p.names[i] for i in ids];pos=0
        for batch in loader.order([p.outer[i] for i in ids]):
            n=check_batch_names([batch],names,pos);index=ids[pos:pos+n]
            check(np.array_equal(truth(batch).numpy(),p.y[index]),'Labels')
            raw=encode(p,batch['image'].cuda(non_blocking=True))
            j=torch.as_tensor(donor[index]-pos,device=device).long();other=torch.cat((j,j[:,PI]+n))
            for arm,h in nets.items():
                s=extract(p.mod,h,raw,False);z=train.read(p.mod,h,s,s['live'],arm)[0]['z']
                actual=torch.stack(z.chunk(2),1).cpu().numpy();expected=reference[arm][index]
                np.testing.assert_array_equal(actual,expected);ordered.append(bank,arm,s)
                for label,query,c in [('query',gather(s['live'],other),s['c']),
                                      ('product',s['live'],gather(s['c'],other)),
                                      ('both',gather(s['live'],other),gather(s['c'],other))]:
                    _,delta,_=intervention(h,s,query,c)
                    new=p.mod.addon.marginal(s['energy']+delta@h['field'].states.T,h['field'].states)
                    store(arm+'_'+label,torch.stack(new.chunk(2),1))
            pos+=n;del raw
            if not smoke and (pos==n or pos%900==0 or pos==len(ids)):log(root,section,n=pos)
        check(pos==len(ids),'Coverage')
    del loader
    values=ordered.crossover(root,p,nets,rows,bank,reference,smoke,ARMS[2:])
    if smoke:return
    return atomic_npz(root/'pred.npz',rows=rows,**values,**{k:np.concatenate(v) for k,v in result.items()})


def run(root,smoke):
    from fate_oia.engine.ci26_base import log,digest_state,atomic,object_sha256
    base=root.parent/'ci29_ci33align01';p=prepare('pilot');nets,e=load_heads(p,base)
    groups=np.asarray([Path(n).stem.split('_')[0] for n in p.names]);rows=square.plan(p.y,groups)
    square.validate(rows,p.y,groups)
    check(np.bincount(rows[:,0]).tolist()==[196,246,281,280],'Cohort')
    m=dict(parent=SOURCE,checkpoint=e['checkpoint'],parent_pred=e['files']['pred.npz'],uses_test=False,
           train=False,feature_cache=False,arms=list(nets),n=len(p.names),counts=np.bincount(rows[:,0]).tolist(),
           source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    m['identity']=object_sha256(m)
    if not smoke:atomic(root/'manifest.json',m);log(root,'init',identity=m['identity'])
    pred=evaluate(root,p,nets,base,rows,smoke)
    check(all(digest_state(h.state_dict())==e['trained'][k] for k,h in nets.items()) and
          digest_state(p.backbone.state_dict())==p.public,'Modified weights')
    if smoke:print('SQUARE_OK',m['identity'],flush=True);return
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],checkpoint=sha(base/'last.pth'),files={'pred.npz':pred},
                                    n=len(p.names),exact=True,quartets=len(rows)))
    log(root,'complete',digest=pred)


if __name__=='__main__':
    from fate_oia.engine.ci26_base import log
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    if args.smoke:run(**vars(args))
    else:
        args.root.mkdir(exist_ok=False)
        try:run(**vars(args))
        except Exception as exc:log(args.root,'failed',message=str(exc)[:500]);raise

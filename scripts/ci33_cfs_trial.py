"""Frozen RGB diagnostic: one action intervention at a time, preserving the direct predicate paths."""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import ci33_risk_trial as tr
import ci33_tangent as parent
from ci29_parent import check,prepare,read,sha,SEED
from fate_oia.engine.ci26_base import OrderedImages,atomic,digest_state,load,log,object_sha256,truth
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.engine.train_ci26 import check_batch_names


def single(marginal,states,energy,shift):
    # Changing a binary coordinate multiplies every state with that bit on by exp(shift).
    return torch.stack([marginal(energy+shift[:,j:j+1]*states[:,j],states)[:,j] for j in range(4)],1)


@torch.no_grad()
def probe(p,h,raw):
    diag=tr.run4.diag;old=tr.study.old;m=h['detail'];f=h['field']
    s=diag.extract(p.mod,h,raw,False);loc,aux,_,_=diag.read(p.mod,h,s,s['live'])
    def pair(x):return torch.stack(x.chunk(2),1).cpu().numpy()
    out={'views':pair(loc['z'])};err=0.
    for key,q in [('static',s['static']),('bare',F.layer_norm(m.aq,(128,)).expand_as(s['live'])),('swap',s['swap'])]:
        alt,ctl,_,_=diag.read(p.mod,h,s,q)
        check(torch.equal(alt['z'][:,4:],loc['z'][:,4:]) and (ctl['aa'].gt(0).sum(-1)==96).all(),'Intervention drift')
        def direct(x):
            u=m.path[0](x)+m.path[1](s['c'])+m.path[2](x*m.path[3](s['c']).tanh())
            return (F.gelu(F.layer_norm(u,(128,)))*m.aout).sum(-1)
        shift=direct(ctl['h'])-direct(aux['h'])
        z=single(p.mod.addon.marginal,f.states,loc['energy'],shift)
        err=max(err,float((z-(loc['z'][:,:4]+shift)).abs().max()))
        out[key]=pair(alt['z'][:,:4]);out[key+'_single']=pair(z);out[key+'_shift']=pair(shift)
        out[key+'_changed']=pair((aux['aa'].gt(0)&ctl['aa'].eq(0)).sum(-1).byte())
    out['pooled']=pair(old.predict(p.mod,h,raw,'paired','pooled')[1]['z'])
    check(err<1.e-5,'Single-action marginal identity')
    return out,err


@torch.no_grad()
def run(root,smoke):
    src=root.parent/'ci29_ci33risk01';m=read(src/'manifest.json');e=read(src/'COMPLETE.json')
    check(m['identity']==e['identity']==parent.PARENT and sha(src/'last.pth')==e['checkpoint']==parent.CHECKPOINT
          and sha(src/'pred.npz')==e['files']['pred.npz']==parent.PRED,'Frozen parent')
    p=prepare('pilot');ck=load(src/'last.pth');h=tr.study.old.fresh(p)['paired'].eval()
    h.load_state_dict({k[9:]:v for k,v in ck['nets'].items() if k.startswith('original.')})
    check(ck['identity']==parent.PARENT and ck['step']==1556 and digest_state(h.state_dict())==e['trained']['original']
          and p.public==m['public'] and [object_sha256(q) for q in (p.fit,p.cal,p.outer)]==m['split'],'Weights/split')
    del ck
    meta=dict(parent=parent.PARENT,checkpoint=parent.CHECKPOINT,split=m['split'],trained=e['trained']['original'],
              public=p.public,cache=False,uses_test=False,primary='static_single',mirror=.25,
              source={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    ident=meta['identity']=object_sha256(meta)
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta);log(root,'init',identity=ident)
    out={};error=0.;loader=OrderedImages(p.ds,p.cfg,30,0 if smoke else 3,SEED+1)
    with np.load(src/'pred.npz',allow_pickle=False) as ref:
        for part,ids in [('outer',p.outer),('cal',p.cal)]:
            key=part+'_';names=[p.ds.samples[i].file_name for i in ids];pos=0;rows={}
            np.testing.assert_array_equal(names,ref[key+'names']);y=ref[key+'y']
            for b in loader.order(ids[:30] if smoke else ids):
                n=check_batch_names([b],names,pos);np.testing.assert_array_equal(truth(b).numpy(),y[pos:pos+n])
                raw=tr.run4.encode(p,b['image'].cuda(non_blocking=True));v,err=probe(p,h,raw);error=max(error,err)
                if not pos:tr.run4.exact_path(p,h,raw)
                for k in ('views','static','changed'):
                    np.testing.assert_array_equal(v['static_changed' if k=='changed' else k],ref[key+'original_'+k][pos:pos+n])
                if smoke:print('TRAIN_OK',ident,err,flush=True);return
                for k,t in v.items():rows.setdefault(key+k,[]).append(t)
                pos+=n
                if pos==30 or pos%900==0 or pos==len(ids):log(root,part,n=pos)
            check(pos==len(ids),'Missing rows');out[key+'names']=np.asarray(names);out.update({k:np.concatenate(v) for k,v in rows.items()})
    check(digest_state(h.state_dict())==meta['trained'] and digest_state(p.backbone.state_dict())==p.public,'State changed')
    digest=atomic_npz(root/'pred.npz',**out)
    atomic(root/'COMPLETE.json',dict(identity=ident,checkpoint=parent.CHECKPOINT,n=3124,cal=1312,max_error=error,files={'pred.npz':digest}))
    log(root,'complete',digest=digest)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args();check(not a.root.exists(),'Occupied');run(**vars(a))

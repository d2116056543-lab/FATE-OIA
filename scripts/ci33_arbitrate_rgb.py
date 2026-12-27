"""Single paired pilot head; score its reliability features without caching RGB embeddings."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import ci33_mid_probe as probe
import ci33_image as image
import ci33_query_probe as model
from ci33_arbitrate import assess, empirical, geometry, oriented, PLAN
from ci33_mid_did import load, dec, audit, check, read, digest, count
from ci33_null_trial import IDENTITY, WEIGHT, PARENT
from fate_oia.engine.ci26_base import digest_state, atomic, log


def setup(data,mid):
    source=read(data/PARENT/'COMPLETE.json');state=torch.load(mid/'pilot_head.pth',map_location='cpu',weights_only=True)
    check(source['identity']==IDENTITY and source['trained']['paired']==WEIGHT==digest_state(state),'Wrong pilot state')
    mod=SimpleNamespace(exchange=image.exchange,addon=image.addon,driver=image.driver,source=image.source)
    net=model.build(mod,dict(model=state)).cuda();b=probe.trunk.RegSmall(data/'dinov2_vits14_reg4_pretrain.pth').cuda().eval()
    check(digest_state(net.state_dict())==WEIGHT and digest_state(b.state_dict())==read(data/PARENT/'manifest.json')['frozen'],'Weight mismatch')
    return SimpleNamespace(mod=mod,net=net,backbone=b)


@torch.no_grad()
def collect(p,im):
    raw=image.encode(p,im);field,local,aux,_,_=model.predict(p.mod,p.net,raw,'live')
    # Reconstruct the exact centered value stream consumed by Witness.read, not raw DINO coordinates.
    kv=p.net['detail'].kv(raw.flatten(1,2));v=torch.nn.functional.layer_norm(kv.chunk(2,-1)[1],(128,))
    weights=aux['aa'][:,2:4];h=aux['h'][:,2:4];check((weights.gt(0).sum(-1)==96).all(),'Changed read budget')
    mu=v.mean(1,keepdim=True);centered=v-mu;torch.testing.assert_close(weights@centered,h,atol=1.e-5,rtol=1.e-5)
    variance=((weights@centered.square().sum(-1,keepdim=True)).squeeze(-1)-h.square().sum(-1)).clamp_min(0.)
    # The same scalar linear head on the same global mean would be left/right blind.
    # Keep the scene mean, and add the side-oriented first moment in the existing value basis.
    gx=p.net['field'].geo[:,0];lateral=(gx[None,None,:]@v)/gx.abs().sum()
    scene=torch.cat((mu.expand(-1,2,-1),torch.cat((-lateral,lateral),1)),2)
    def align(t):
        a,b=t.chunk(2);return (.75*a+.25*b[:,[1,0]]).cpu().numpy().astype(float)
    return dict(h=align(h),scene=align(scene),scatter=align(variance),
                field=torch.stack(field['z'].chunk(2),1).cpu().numpy(),
                views=torch.stack(local['z'].chunk(2),1).cpu().numpy())


def run(data,mid,source,root,smoke):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high');p=setup(data,mid)
    t,m,s,z,q,u,y,g,folds,tau,dis=load(data,mid,source);ds,_,_,ids,_,_=probe.prepare(data)
    with np.load(data/PARENT/'pred.npz',allow_pickle=False) as a:
        names=a['names'];np.testing.assert_array_equal(names,[ds.samples[i].file_name for i in ids]);np.testing.assert_array_equal(y,a['y'])
        ref=np.stack((a['paired_native'],a['paired_flip']),1)
    spec=read(data/PARENT/'joint_replay.json')['spec'];rows={};pos=0
    manifest=dict(plan=PLAN,weight=WEIGHT,parent=IDENTITY,order=digest(names.tolist()),mid=audit.sha(mid/'pilot_head.pth'),
                  source=audit.sha(source/'COMPLETE.json'),code=audit.sha(Path(__file__)),engine=audit.sha(Path(__file__).with_name('ci33_arbitrate.py')),
                  views=[.75,.25],micro=5,uses_development=False,geometry='128-d centered Witness value, mean and signed horizontal first moment')
    ident=manifest['identity']=digest(manifest)
    if not smoke:atomic(root/'manifest.json',manifest);log(root,'init',identity=ident)
    for batch,ix in probe.batches(ds,ids,5,0):
        out=collect(p,batch['image'].cuda());n=len(ix)
        if smoke:
            print('SMOKE',WEIGHT,float(abs(out['views']-ref[:n]).max()),out['scene'].shape,flush=True);return
        for k,v in out.items():rows.setdefault(k,[]).append(v)
        pos+=n
        if pos==5 or pos%300==0 or pos==len(ids):log(root,'rgb',n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
    check(pos==3124 and digest_state(p.net.state_dict())==WEIGHT,'Missing images or changed state')
    values={k:np.concatenate(v) for k,v in rows.items()};views=values['views'];cut=dec.logit(tau)
    orig=model.axis.read(views[:,0],views[:,1],spec);field=values['field'];alt=model.axis.read(field[:,0],field[:,1],spec)
    alignment=dict(n=pos,exact=bool(np.array_equal(views,ref)),different_raw=int((views!=ref).sum()),
                   max_logit=float(abs(views-ref).max()),different_bits=int(((orig>=cut)!=(z>=cut)).sum()),
                   reference=count(y,z>=cut),local=count(y,orig>=cut))
    print('ALIGNMENT',alignment,flush=True);atomic(root/'alignment.json',alignment)
    # Recompute the comparison on this machine; do not replace its base with remote scores.
    x=values['scene'];h=values['h'];scatter=values['scatter'];report={}
    del rows,values,p
    glob=oriented(m[:,0].reshape(-1,2,3))
    for label,design in [('scene',x),('scene_predicate',np.concatenate([x,glob],2))]:
        print('ARM',label,flush=True);report[label]=assess(design,h,scatter,orig,y,g,folds,tau)
        log(root,'pretest',arm=label,step0=report[label]['step0'])
    geom=[geometry(h,scatter,folds!=f,PLAN['rank'])[0] for f in range(5)]
    report['field']=empirical(orig[:,2:4],[alt[:,2:4]]*5,geom,y[:,2:4],g,folds,cut[2:4])
    print('FIELD',report['field'],flush=True)
    report.update(identity=ident,n=pos,alignment=alignment,eligible=bool(alignment['exact'] and report['scene_predicate']['step0']),
                  note='Source-held-out pilot only. No full training, no new checkpoint. No model fusion.')
    atomic(root/'COMPLETE.json',report);log(root,'complete',eligible=report['eligible'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for a in ('data','mid','source','root'):ap.add_argument('--'+a,required=True,type=Path)
    ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    if args.smoke:run(**vars(args));raise SystemExit
    args.root.mkdir(exist_ok=False)
    try:run(**vars(args))
    except Exception as exc:log(args.root,'failed',error=str(exc)[:500]);raise

"""Label-free, same-frame novelty and coverage controls on a frozen SplitRead."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import ci29_parent as parent
import ci30_predicate as dec
from ci29_parent import check,sha,read,SEED
from ci30_views import reflect,smooth,FLIP

RIDGE=.05/64
TAGS=('live','roll','opposite','inverted','constant','no_xt','no_ref','gate_only','address_only')
SIDE=dec.SIDE.tolist()
OWNER=[0]*3+[1]*6+[2]*3+[3]*3+[2]*3+[3]*3


def shift(x):return x.unflatten(2,(9,16)).roll(8,3).flatten(2)


def pool_sides(x):
    a,b=x.chunk(2)
    return .75*a+.25*b[:,SIDE]


def subspace(raw,pa,pr,verify):
    """Calculate ridge residuals with one factorization per action, not one per predicate."""
    def gather(s,p):
        wt,ix=p.topk(16,dim=-1)
        b=torch.arange(len(p),device=p.device)[:,None,None]
        x=s[b,ix]*((wt/wt.sum(-1,keepdim=True))*.25).sqrt()[...,None,None]
        return x.flatten(2,3)
    results={k:[] for k in ('live','roll','opposite')}
    eye=torch.eye(64,device=raw.device)
    for layer in raw.split(384,-1):
        f=F.normalize(layer,dim=-1);mean=F.normalize(f.mean(2,keepdim=True),dim=-1)
        extreme=(f*mean).sum(-1).topk(3,largest=False).indices
        s=torch.cat([mean,f.gather(2,extreme[...,None].expand(-1,-1,-1,384))],2)
        xa=gather(s,pa);k=xa@xa.transpose(-1,-2)
        l=torch.linalg.cholesky(k+RIDGE*eye)
        xr=gather(s,pr)
        for tag,r in [('live',xr),('roll',gather(s,shift(pr))),('opposite',xr[:,SIDE])]:
            kg=k[:,OWNER];xg=xa[:,OWNER];c=xg@r.transpose(-1,-2)
            z=torch.cholesky_solve(c,l[:,OWNER])
            norm=r.square().sum((-2,-1))
            residual=1.+((z*(kg@z-2.*c)).sum((-1,-2))/norm.clamp_min(1.e-12))
            if verify:
                expected=(r-z.transpose(-1,-2)@xg).square().sum((-1,-2))/norm
                check((expected-residual).abs().max()<5.e-5 and (norm-1.).abs().max()<1.e-4,'Ridge residual')
            results[tag].append(pool_sides(residual.clamp(0.,1.)))
    return {k:torch.stack(v,2) for k,v in results.items()}


@torch.no_grad()
def collect(p,rgb,verify=False):
    # No labels, filenames, sample groups or stored representations enter this function.
    h=p.net['local'];n=len(rgb)
    def forward(im):
        raw=p.mod.driver.encode(p.backbone,im,p.mod.source)
        x=p.net['field'](raw);g,v=p.mod.reader.propose(h,raw,x['z'])
        out=p.mod.reader.update(p.mod.addon,h,x,g,v)
        return raw,g,v,out['z'],x['energy']
    old=torch.get_float32_matmul_precision()
    raw,g,v,z,e=[torch.cat(a) for a in zip(forward(rgb),forward(rgb.flip(-1)))]
    torch.set_float32_matmul_precision('highest')
    try:
        prob=g/g.sum(2,keepdim=True);pa,pr=prob[:,:4],prob[:,4:]
        other=reflect(g.roll(n,0));u=smooth(g);w=smooth(other)
        m=pool_sides(((u*w).sqrt()-(u*shift(w)).sqrt()).sum(2)[:,4:])
        nu=subspace(raw,pa,pr,verify);del raw
        amp=F.softplus(h.a.amplitude).mean(0)
        val=v[:,:4]*amp[:,None]
        item={'z':z,'m':m,'energy':e,'nat':(val*g[:,:4]).sum(2),'ref':(val*other[:,:4]).sum(2),
              'rollref':(val*shift(other[:,:4])).sum(2)}
        for tag in ('live','roll','opposite','inverted'):
            q={'opposite':pr[:,SIDE],'roll':shift(pr)}.get(tag,pr)
            a=pa[:,OWNER];diff=torch.minimum(q,a) if tag=='inverted' else (q-a).relu()
            item[tag+'_mass']=diff.sum(2)
            item[tag+'_read']=(val[:,OWNER]*diff).sum(2)
            if tag!='inverted':item[tag+'_layers']=nu[tag]
        return {k:v.cpu().numpy().astype(float) for k,v in item.items()}
    finally:torch.set_float32_matmul_precision(old)


def unpaired(x):
    return {k:(v if k=='m' or k.endswith('_layers') else np.stack(np.split(v,2),1)) for k,v in x.items()}


def state(obs,meta,mode,stats=None):
    tag=mode if mode in ('roll','opposite','inverted') else 'live'
    v=obs[('live' if tag=='inverted' else tag)+'_layers'].mean(2)
    if tag=='inverted':v=1.-v
    m=obs['m'];z,f=obs['z'].transpose(1,0,2)
    un=dec.signed_readout(z,f,meta['edges'],meta['prior'],mode='mirror_only')
    r=np.logaddexp(0.,un[:,4:]);owner=np.eye(4)[OWNER]
    def factors(x,c):return 1.+.5*np.tanh((x-c[0])/np.maximum(c[1],1.e-5))
    if stats is None:
        scale=lambda x:[x.mean(0).tolist(),x.std(0).tolist()]
        s=dict(nu=scale(v),match=scale(m))
    else:s=stats[tag]
    num=factors(v,s['nu'])*factors(m,s['match'])
    if stats is None:s['normalizer']=num.mean(0).tolist()
    psi=num/s['normalizer']
    if mode in ('constant','address_only'):psi=np.ones_like(psi)
    ev=psi*r;two=np.stack((ev,ev[:,SIDE]),1)
    mass=(two*obs[tag+'_mass'])@owner
    if stats is None:
        s['median']=np.median(mass,axis=0).tolist()
        s['weighted_drift']=(ev-r).mean(0).tolist()
        s['layer_avg']=obs[('live' if tag=='inverted' else tag)+'_layers'].mean((0,1)).tolist()
        return s
    ratio=mass/(mass+np.maximum(s['median'],1.e-12))
    if mode=='constant':ratio=np.full_like(mass,.5)
    extra=16.*((two*obs[tag+'_read'])@owner)/np.maximum(mass,1.e-12)
    extra=np.where(mass>1.e-12,extra,obs['nat'])
    ref=obs['rollref' if tag=='roll' else 'ref']
    w1=0. if mode in ('no_ref','gate_only') else .20
    w2=0. if mode in ('no_xt','gate_only') else .15*ratio
    change=w1*(ref-obs['nat'])+w2*(extra-obs['nat'])
    E=obs['energy']+obs['nat']@np.asarray(meta['states']).T
    def view(i):
        energy=E[:,i];states=np.asarray(meta['states'])
        return dec.marginal(energy+change[:,i]@states.T,states)-dec.marginal(energy,states)
    return un[:,:4]+.75*view(0)+.25*view(1)[:,[0,1,3,2]]+ev@np.array(meta['edges']).T


@torch.no_grad()
def run(root,mode):
    from fate_oia.engine.ci26_base import OrderedImages,atomic,log,truth,digest_state,object_sha256
    from fate_oia.engine.train_ci26 import check_batch_names,verify_space
    from fate_oia.engine.ci27_replay import atomic_npz
    p=parent.prepare(mode);root.mkdir(exist_ok=False)
    ref=Path('../ci29_single_full01' if mode=='full' else '../ci29_single_pilot02')
    meta=read(ref/'manifest.json');check(meta['parent']==p.ck and np.array_equal(meta['tau'],p.tau),'Wrong setup')
    cfg=dict(fit=len(p.fit),eval=len(p.outer),parent=p.ck,prior=meta['prior'],edges=meta['edges'],public=p.public,
             mode=mode,feature_cache=False,training=False,mirror=.25,tau=p.tau.tolist(),ridge=RIDGE,
             arms=list(TAGS),primary='live',interpolate=[.20,.15],independent_test=False,
             scripts={a.name:sha(a) for a in sorted(Path(__file__).parent.glob('*.py'))},fit_sha=object_sha256(p.fit))
    cfg['identity']=object_sha256(cfg);atomic(root/'manifest.json',cfg);log(root,'start',free=verify_space(root,p.opt))
    banks={};pos=0;names=[p.ds.samples[i].file_name for i in p.fit]
    check(not set(names)&set(p.names),'Overlap')
    for b in OrderedImages(p.ds,p.cfg,30,4,SEED).order(p.fit):
        n=check_batch_names([b],names,pos);obs=unpaired(collect(p,b['image'].cuda(non_blocking=True),pos==0))
        for k,v in obs.items():
            if k in ('z','m') or k.endswith(('_mass','_layers')):banks.setdefault(k,[]).append(v)
        pos+=n
        if pos==n or pos%1500==0 or pos==len(p.fit):log(root,'reference',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
    check(pos==len(p.fit),'Incomplete reference');train={k:np.concatenate(a) for k,a in banks.items()};del banks
    stats={tag:state(train,meta,tag) for tag in ('live','roll','opposite','inverted')};del train
    atomic(root/'statistics.json',stats)
    src=ref/('development.npz' if mode=='full' else 'outer.npz')
    check(sha(src)==read(ref/'COMPLETE.json')['files'][src.name],'Original output hash')
    with np.load(src,allow_pickle=False) as a:
        check(p.names==a['names'].tolist() and np.array_equal(p.y,a['y']),'Prediction order')
        base=np.stack((a['z'],a['flip']),1)
    pos=0;rows=[]
    for b in OrderedImages(p.eval_ds,p.cfg,30,3,SEED+1).order(p.outer):
        n=check_batch_names([b],p.names,pos);sl=slice(pos,pos+n)
        obs=unpaired(collect(p,b['image'].cuda(non_blocking=True)))
        check(np.array_equal(obs['z'],base[sl]) and np.array_equal(p.y[sl],truth(b).numpy()),'Native drift')
        out=np.stack([state(obs,meta,k,stats) for k in TAGS],1)
        if pos==0:
            small={k:v[:1] for k,v in obs.items()}
            np.testing.assert_allclose(out[:1],np.stack([state(small,meta,k,stats) for k in TAGS],1),rtol=0,atol=1.e-11)
        rows.append(out);pos+=n
        if pos%900==0 or pos==len(p.outer):log(root,'eval',n=pos)
    z=np.concatenate(rows);check(np.isfinite(z).all() and len(z)==len(p.names),'Missing output')
    check(digest_state(p.net.state_dict())==meta['head_state'] and digest_state(p.backbone.state_dict())==p.public,'Frozen drift')
    digest=atomic_npz(root/'actions.npz',names=np.asarray(p.names),a=z,tau=p.tau)
    y=p.y[:,:4].astype(bool);b=dec.sigmoid(z)>=p.tau[:4]
    act=(2*(b&y[:,None]).sum(0)/np.maximum(b.sum(0)+y.sum(0),1)).mean(1).tolist()
    atomic(root/'COMPLETE.json',dict(identity=cfg['identity'],n=pos,exact=True,act=act,
           files={'actions.npz':digest,'statistics.json':sha(root/'statistics.json')}))
    log(root,'complete',n=pos,action=act)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--mode',choices=['pilot','full'],required=True);run(**vars(ap.parse_args()))

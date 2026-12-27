"""Training-side pre-address signed fields. Save scalar probes only; never cache RGB embeddings."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from ci33_arbitrate_rgb import setup, probe, model, image, WEIGHT, PARENT, digest_state, log, atomic
from ci33_ground_verify import load, digest, read, audit, check, dec
from ci33_lift_verify import archive
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.utils.aie_hashes import file_sha256


SETS=(((0,3),(3,9)),((3,9),(0,3)),((9,12),(15,18)),((12,15),(18,21)))
FIELDS=['signed','unsigned','subshuffle','location','noprod','centered']
PLAN=dict(checkpoint='pilot',cal=1312,outer=3124,cache=False,development=False,batch=5,mirror=.25,
          groups=SETS,targets=FIELDS,primary='signed',ridge=32.,seed=332601,rank_bins=5,
          admission='>=5 extra action TP at baseline quotas vs live and positive over score-only, '
                    '>=3 over each unsigned/subshuffle/binperm with prefix p<.05; report location separately',
          visual_ridge=.1,visual_probe='spatial means; unit population trace; calibration residual only',
          query=['train_prior','bias_only'],query_pass='action and reason both positive and >=5/2 equal TP')


def summarize(psi,aa,mode):
    fields=[]
    for l,r in SETS:
        a,b=psi[:,slice(*l)],psi[:,slice(*r)]
        if mode=='unsigned':
            all_scores=torch.cat([a,b],1).abs()
            u=all_scores.logsumexp(1);v=all_scores.amax(1)
        else:
            u,v=a.logsumexp(1),b.logsumexp(1)
            if mode=='centered':u=u-math.log(a.size(1));v=v-math.log(b.size(1))
        def center(x):
            cells=x.unflatten(-1,(144,25));return (cells-cells.mean(-1,keepdim=True)).flatten(-2)
        du,dv=center(u),center(v);collision=F.softplus(u)*F.softplus(v)
        if mode=='noprod':collision=torch.zeros_like(u)
        if mode=='centered':collision=F.relu(du)*F.relu(dv)
        fields.append(torch.stack((u,v,du,dv,collision),-1))
    t=torch.stack(fields,1)
    return torch.cat(((aa.unsqueeze(-1)*t).sum(-2),t.unflatten(2,(144,25)).amax(3).mean(2)),2)


def shuffle(x,gen):
    cells=x.unflatten(-1,(144,25));ids=torch.arange(25,device=x.device)
    # Independent cyclic derangements of each predicate in each cell preserve its marginal distribution.
    offsets=torch.randint(1,25,(*cells.shape[:-1],1),device=x.device,generator=gen)
    return cells.gather(-1,(offsets+ids)%25).flatten(-2)


@torch.no_grad()
def observe(p,rgb,gen):
    raw=image.encode(p,rgb);field,local,aux,_,_=model.predict(p.mod,p.net,raw,'live')
    d=p.net['detail'];f=p.net['field'];x=raw.flatten(1,2);k,v=d.kv(x).chunk(2,-1)
    k=F.layer_norm(k+d.pos(f.geo),(128,));v=F.layer_norm(v,(128,))
    qr=F.layer_norm(d.rq(field['z'].tanh()).reshape(len(x),21,128),(128,))
    scores=qr@k.transpose(1,2)/math.sqrt(128)
    hr=aux['ar']@v
    check(torch.equal(hr,aux['hr']) and torch.equal(field['z'][:,4:]+(hr*d.rout).sum(-1),local['z'][:,4:]),'Native reduction')
    # Keep the parent TF32 path bit-exact. Only the independent distributive-law check uses doubles.
    vv=v.double();w=d.rout.detach().double();ar=aux['ar'].double();projection=(vv@w.T).transpose(1,2)
    torch.testing.assert_close((ar*projection).sum(-1),((ar@vv)*w).sum(-1),atol=2.e-12,rtol=0.)
    content=projection.float()
    gate=scores.sigmoid();psi=gate*content;aa=aux['aa']
    rows=dict(live=local['z']);check((aa.gt(0).sum(-1)==96).all() and (aux['ar'].gt(0).sum(-1)==48).all(),'Budget')
    for tag in FIELDS:
        z=shuffle(gate,gen)*content if tag=='subshuffle' else shuffle(psi,gen) if tag=='location' else psi
        if tag=='location':
            torch.testing.assert_close(z.unflatten(-1,(144,25)).mean(-1),psi.unflatten(-1,(144,25)).mean(-1),atol=1.e-6,rtol=1.e-5)
        rows[tag]=summarize(z,aa,tag)
    for name,prior in [('train_prior',f.prior.logit().tanh()),('bias_only',torch.zeros_like(f.prior))]:
        hook=d.rq.register_forward_pre_hook(lambda module,args:(prior.expand_as(args[0]),))
        try:other,alt,ctx,_,_=model.predict(p.mod,p.net,raw,'live')
        finally:hook.remove()
        check(torch.equal(other['z'],field['z']) and (ctx['ar'].gt(0).sum(-1)==48).all(),'Prior control')
        rows[name]=alt['z'];rows[name+'_overlap']=(ctx['ar'].gt(0)&aux['ar'].gt(0)).sum(-1).byte()
    features={'raw':x.mean(1),'kv':torch.cat((k.mean(1),v.mean(1)),1)}
    return {k:torch.stack(t.chunk(2),1).cpu().numpy() for k,t in rows.items()},features


class Stream:
    """Sufficient statistics of the training partition only, not per-frame feature storage."""
    def __init__(self):self.n=0;self.xx={};self.xy={};self.weights={}

    def add(self,features,target):
        self.n+=len(target)
        for k,x in features.items():
            x=F.pad(x.double(),(1,0),value=1.);y=target.double()
            self.xx[k]=self.xx.get(k,0)+x.T@x;self.xy[k]=self.xy.get(k,0)+x.T@y

    def fit(self):
        for k,s in self.xx.items():
            check(int(s[0,0])==self.n,'Stream size')
            trace=s[1:,1:].trace()-s[0,1:].square().sum()/self.n
            reg=torch.eye(len(s),device=s.device,dtype=s.dtype)*trace*PLAN['visual_ridge'];reg[0,0]=0.
            self.weights[k]=torch.linalg.solve(s+reg,self.xy[k]);check(self.weights[k].isfinite().all(),'Stream')
        self.xx.clear();self.xy.clear()

    def apply(self,features):
        out={}
        for k,w in self.weights.items():
            v=F.pad(features[k].double(),(1,0),value=1.)@w;a,b=v.chunk(2)
            out['probe_'+k]=(.75*a+.25*b[:,[0,1,3,2]]).cpu().numpy()
        return out


def run(data,root,smoke):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high');gen=torch.Generator(device='cuda').manual_seed(PLAN['seed'])
    ds,_,cal,outer,y,groups=probe.prepare(data);ref=data/'ci33_lift01'
    check(not set(groups[cal])&set(groups[outer]),'Source leak')
    p=setup(data,data/'ci33_mid01');p.net.requires_grad_(True);backbone=digest_state(p.backbone.state_dict())
    m=dict(plan=PLAN,parent=audit.sha(ref/'COMPLETE.json'),weight=WEIGHT,backbone=backbone,
           code={k:audit.sha(Path(__file__).with_name(k)) for k in ['ci33_sbef_rgb.py','ci33_witness.py',
                 'ci33_arbitrate_rgb.py','ci33_query_probe.py','ci33_image.py','ci33_lift_verify.py']})
    m['identity']=digest(m); results={};stream=Stream();hashes=read(data/'ci27_scan01/data.json')['hashes']
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',m);log(root,'init',identity=m['identity'])
    for part,ids in [('cal',cal),('outer',outer)]:
        old=archive(data,ref,part);names=[ds.samples[i].file_name for i in ids];rows={};pos=0
        np.testing.assert_array_equal(names,old['names']);np.testing.assert_array_equal(y[ids],old['y'])
        for batch,ix in probe.batches(ds,ids,5,0):
            check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'RGB hash mismatch')
            obs,features=observe(p,batch['image'].cuda(),gen);sl=slice(pos,pos+len(ix));pos+=len(ix)
            np.testing.assert_array_equal(obs.pop('live'),old['views']['live'][sl])
            if part=='cal':
                residual=old['y'][sl,:4].astype(float)-dec.sigmoid(old['live'][sl,:4])
                target=torch.as_tensor(np.concatenate([residual,residual[:,[0,1,3,2]]]),device='cuda')
                stream.add(features,target)
            else:obs.update(stream.apply(features))
            if smoke:
                stream.fit();print('SBEF_OK',pos,obs['signed'].shape,stream.apply(features)['probe_raw'].shape);return
            for k,v in obs.items():rows.setdefault(k,[]).append(v)
            if pos==5 or pos%400==0 or pos==len(ids):log(root,part,n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
        if part=='cal':
            check(stream.n==2*len(cal),'Calibration');stream.fit()
        check(pos==len(ids)==PLAN[part] and digest_state(p.net.state_dict())==WEIGHT and
              digest_state(p.backbone.state_dict())==backbone and all(t.grad is None for t in p.net.parameters()),'Drift')
        h=atomic_npz(root/(part+'.npz'),names=np.asarray(names),**{k:np.concatenate(v) for k,v in rows.items()})
        results[part]=dict(n=pos,sha=h,exact=True);print(part,results[part],flush=True)
    atomic(root/'COMPLETE.json',dict(identity=m['identity'],results=results));log(root,'complete',identity=m['identity'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');run(**vars(p.parse_args()))

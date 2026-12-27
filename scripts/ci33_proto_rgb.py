"""Read predicate patches against prefix-held-out spherical prototypes. No feature cache."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import ci33_protobank as bank
import ci33_gate_intervene as paths
import ci33_claim_screen as old
from ci33_mid_probe import prepare, audit, atomic, atomic_npz, read, log, check, batches, object_sha256, digest_state
from ci33_jec_reference import file_sha256
from ci33_orbit_verify import ANCHOR


def verify_bank(data, parent, partial=False):
    _, fit, _, _, y, g = prepare(data); meta=read(parent/'manifest.json')
    st=torch.load(parent/'fit.pth',map_location='cpu',weights_only=True);n=st['n'];s=st['bank']
    check(meta['identity']==st['id']==ANCHOR==object_sha256({k:v for k,v in meta.items() if k!='identity'}) and
          meta['bank']==bank.PLAN and n<=len(fit) and (n%600==0 or n in (30,11646)), 'Training record')
    from ci33_mid_probe import shuffled
    sel=shuffled(fit,meta['plan']['seed'])[:n];pos=np.searchsorted(fit,sel);np.testing.assert_array_equal(np.array(fit)[pos],sel)
    rng, _=old.folds(g[fit]);fake=bank.random_groups(g[fit],rng)
    check(np.all(g[fit]!=g[fit][fake]) and meta['sham']==object_sha256(fake.tolist()) and
          meta['folds']==object_sha256(rng.tolist()) and not np.any(rng!=rng[fake]),'Prefix or fold identity')
    # Independently count exposures in original and reflected coordinates.
    def labeled(a):return np.concatenate([a,a[:,old.PI]],axis=0).astype(bool)
    yy=labeled(y[sel]);uu=labeled(y[fit][fake[pos]])
    def proxy(t):
        a=t[:,:4][:,bank.OWNER];a[:,15:]=~a[:,15:];return ~a&~t[:,4:]
    indicator=np.stack((yy[:,4:],proxy(yy),~yy[:,4:],uu[:,4:],proxy(uu)),1)
    valid=np.tile(rng[pos],2);sizes=[]
    for j in range(6):
        count=indicator[valid!=j].sum(0);count[:,9:]+=count[:,bank.SIDE[9:]]
        np.testing.assert_array_equal(count,s['rn'][j].sum(-1).numpy());sizes.append(int((valid!=j).sum()))
        np.testing.assert_array_equal(s['an'][j,0].sum(-1).numpy(),sizes[-1]*np.array([1,1,2,2]))
    for k,rev in [('a',[0,1,3,2]),('r',bank.SIDE)]:
        check(torch.isfinite(s[k]).all() and torch.equal(s[k],s[k][:,:,rev]) and torch.equal(s[k].norm(dim=-1)>0,s[k+'n']>0),'Bank counts')
    if not partial:
        done=read(parent/'COMPLETE.json')
        check(n==11646 and done['checkpoint']==audit.sha(parent/'fit.pth') and done['bank']==audit.sha(parent/'bank.pth') and
              done['identity']==ANCHOR and done['fit']==n,'Bank artifact')
        frozen=torch.load(parent/'bank.pth',map_location='cpu',weights_only=True)
        check(all(torch.equal(s[k],v) for k,v in frozen.items()) and set(s)==set(frozen),'Saved model differs')
    return s,dict(n=n,sizes=sizes,limit=s['limit'].tolist(),weights=digest_state(s),permutation=int((fake!=np.arange(len(fake))).sum()))


def read_prototypes(s, h, hr, patches, outside, w):
    # For each probe fold, train AND test rows are scored against the same bank.
    # There is no alignment assumption about k-means cluster IDs across folds.
    centers=F.normalize(s['r'],dim=-1); action=F.normalize(s['a'][:,0],dim=-1)
    allowed=s['rn']>0
    x=torch.cat([F.normalize(patches,dim=-1),F.normalize(outside,dim=-1),F.normalize(hr,dim=-1)[:,:,None]],2)
    w=w.double()/w.double().sum(-1,keepdim=True);K=w.size(2);beta=bank.PLAN['beta']
    # Cosines at all selected patches, using only center buffers for the matching class.
    rows=[]; regimes=[]
    for c,a,valid in zip(centers,action,allowed):
        dot=torch.einsum('bqnd,gqkd->bqgnk',x,c)
        score=(dot*beta).masked_fill(~valid.permute(1,0,2)[None,:,:,None,:],-torch.inf).logsumexp(-1)/beta
        def weighted(d):return (d.double()*w).sum(-1)
        real=score[:,:,0]-score[:,:,1]
        main=weighted(real[:,:,:K]);rand=weighted((score[:,:,3]-score[:,:,4])[:,:,:K]);naive=weighted((score[:,:,0]-score[:,:,2])[:,:,:K])
        result=torch.stack((main,rand,naive,weighted(real[:,:,K:2*K]),real[:,:,-1].double()),1)
        alpha=(bank.PLAN['alpha']*torch.einsum('bad,akd->bak',F.normalize(h,dim=-1),a)).double().softmax(-1)
        rows.append(result);regimes.append(alpha)
    return torch.stack(rows,1),torch.stack(regimes,1)


@torch.no_grad()
def observe(p,raw,s,seed):
    field,local,aux,_,_=old.rgb.model.predict(p.mod,p.net,raw,'live')
    m=p.net['detail'];v=F.layer_norm(m.kv(raw.flatten(1,2)).chunk(2,-1)[1],(128,))
    w,ix=aux['ar'].topk(48,dim=-1);g=torch.Generator(device=v.device).manual_seed(seed)
    off=torch.rand(aux['ar'].shape,generator=g,device=v.device).masked_fill(aux['ar']>0,-1.).topk(48,2).indices
    check((w>0).all() and not aux['ar'].gather(2,off).any(),'Patch control leak')
    b=torch.arange(len(v),device=v.device)[:,None,None];x=v[b,ix]
    torch.testing.assert_close((x.double()*w.double()[...,None]).sum(2),aux['hr'].double(),atol=.003,rtol=.002)
    psi,alpha=read_prototypes(s,aux['h'],aux['hr'],x,v[b,off],w)
    def merge(x,perm):
        a,b=x.chunk(2);return (.75*a+.25*b[...,perm]).float().cpu().numpy()
    def views(x):return torch.stack(x.chunk(2),1).cpu().numpy()
    h=aux['hr'];roles=torch.cat((m.role[0](h[:,:15]),m.role[1](h[:,15:])),1)
    signal=(roles.norm(dim=-1)*local['z'][:,4:].sigmoid())
    return dict(**paths.probe(p,raw,field,local,aux,roles),psi=merge(psi,bank.SIDE),alpha=merge(alpha.transpose(-1,-2),[0,1,3,2]).transpose(0,1,3,2),
                field=views(field['z']),views=views(local['z']),weighted=views(signal),norm=views(roles.norm(dim=-1)))


def validate(t,n):
    size=dict(psi=(n,6,5,21),alpha=(n,6,4,4),field=(n,2,25),views=(n,2,25),weighted=(n,2,21),norm=(n,2,21))
    size.update(gate_actions=(n,2,5,4),gate_cells=(n,2,5,2),gate_mass=(n,2,2),gate_change=(n,2,2))
    check(set(t)==set(size) and all(t[k].shape==v and np.isfinite(t[k]).all() for k,v in size.items()),'Shapes')
    check(abs(t['psi']).max()<2.005 and t['alpha'].min()>0 and t['norm'].min()>0,'Bounds')
    np.testing.assert_allclose(t['alpha'].sum(-1),1.,atol=2e-7,rtol=0)
    np.testing.assert_allclose(t['weighted']/t['norm'],old.sigmoid(t['views'][:,:,4:].astype(float)),rtol=3e-6,atol=1e-7)
    np.testing.assert_allclose(t['gate_mass'],old.sigmoid(t['views'][:,:,13:19].astype(float)).reshape(n,2,2,3).sum(-1),atol=5e-7,rtol=0)
    np.testing.assert_array_equal(t['gate_cells'][:,:,0],t['gate_cells'][:,:,1]);check(not t['gate_cells'][:,:,2].any(),'Gate score drift')


def run(data,root,smoke,resume):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high');base=data/'ci33_orbit02'
    s,report=verify_bank(data,base);s={k:v.cuda() for k,v in s.items()}
    p=old.rgb.setup(data,data/'ci33_mid01');ds,ids,_,_,y,g=prepare(data);scan=read(data/'ci27_scan01/data.json')
    names=[ds.samples[i].file_name for i in ids];src=data/'ci33_claim01/fit/scores.npz';sha=audit.sha(src)
    check(sha=='966c2c5faa82f79489c6cddbc36c523648c77ad13690b1212f37f45eeb7810af','Original read')
    with np.load(src,allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref['names'],names);views=ref['views']
    m=dict(bank=report,order=object_sha256(names),source=sha,plan=bank.PLAN,code=audit.sha(Path(__file__)),
           parent=ANCHOR,cache=False,test=False,seed=bank.PLAN['seed'],weights=old.rgb.WEIGHT,
           paths=paths.ARMS,intervention=audit.sha(Path(paths.__file__)))
    ident=m['identity']=object_sha256(m);rows={};hashes=[]
    if not smoke:
        if resume:check(read(root/'manifest.json')==m and not (root/'COMPLETE.json').exists(),'Resume mismatch')
        else:root.mkdir(exist_ok=False);atomic(root/'manifest.json',m);log(root,'init',identity=ident)
    for start in range(0,len(ids),600):
        ix=ids[start:start+600];q=root/f'probe_{start:05d}.npz';rec=q.with_suffix('.json')
        if resume and rec.exists():
            info=read(rec);d=audit.sha(q);check(info==dict(id=ident,offset=start,sha=d),'Corrupt block')
            with np.load(q,allow_pickle=False) as f:r=dict(f)
        else:
            r={};pos=start
            for batch,j in batches(ds,ix,30,0):
                np.testing.assert_array_equal(j,ids[pos:pos+len(j)])
                check(all(file_sha256(ds.samples[t].image_path)==scan['hashes'][t] for t in j),'Changed input')
                raw=old.rgb.image.encode(p,batch['image'].cuda());v=observe(p,raw,s,m['seed']+pos);del raw
                validate(v,len(j));np.testing.assert_array_equal(v['views'],views[pos:pos+len(j)])
                if smoke:print('PROTO_SMOKE',ident,report['sizes'],v['psi'].shape,torch.cuda.max_memory_reserved()//2**20,flush=True);return
                for k,x in v.items():r.setdefault(k,[]).append(x)
                pos+=len(j)
                if pos==30:log(root,'first',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
            r={k:np.concatenate(v) for k,v in r.items()};validate(r,len(ix));d=atomic_npz(q,**r)
            atomic(rec,dict(id=ident,offset=start,sha=d));log(root,'read',n=pos,sha=d)
        validate(r,len(ix));hashes.append(d);np.testing.assert_array_equal(r['views'],views[start:start+len(ix)])
        for k,x in r.items():rows.setdefault(k,[]).append(x)
    check(digest_state(p.net.state_dict())==m['weights'] and digest_state(p.backbone.state_dict())==read(base/'manifest.json')['public'] and
          digest_state(s)==report['weights'],'Model changed')
    out={k:np.concatenate(v) for k,v in rows.items()};validate(out,len(ids));d=atomic_npz(root/'scores.npz',names=np.asarray(names),**out)
    atomic(root/'COMPLETE.json',dict(identity=ident,sha=d,n=len(ids),manifest=audit.sha(root/'manifest.json'),blocks=hashes))
    log(root,'complete',sha=d,n=len(ids))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--root',type=Path,required=True)
    a.add_argument('--smoke',action='store_true');a.add_argument('--resume',action='store_true');a.add_argument('--partial',action='store_true')
    args=a.parse_args()
    if args.partial:print(verify_bank(args.data,args.data/'ci33_orbit02',True)[1]);raise SystemExit
    run(args.data,args.root,args.smoke,args.resume)

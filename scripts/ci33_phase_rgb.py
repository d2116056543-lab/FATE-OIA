"""Phase-specific parameter averaging in a single CI33 training trajectory, never output fusion."""
import argparse
import copy
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
import ci33_mass_image as deploy
import ci33_bpe as patch
from ci33_full_verify import RUN, ID, check, read, audit
from ci33_jec_reference import dataset,batches,atomic,log,atomic_npz,file_sha256,digest_state

PRIMARY='query'
ARMS=('original','query','scorer','both','all')
PACK='6db412e565ef5e71a05e72f29041ae7eadae61c84f544e74b380b2b817444e15'
PLAN=dict(arms=list(ARMS),primary=PRIMARY,early=[2,4],total=[2,12],late=[5,12],cache=False,
          split='development',n=4572,mirror=.25,batch=5,independent_test=False,
          reason_floor=.4849884497108696,reason_preferred=.5004191053925782,action=.76,
          decision='Fixed query-only contrast, no search over endpoints. Other rows diagnose localization of change.')


def block(name):
    if name.startswith(('detail.cond.','detail.aq')):return 'query'
    if name.startswith(('detail.path.','detail.aout')):return 'scorer'
    return 'rest'


def late_average(whole,early):
    # Each archive is already a running uniform mean, NOT an individual epoch.
    return ((11*whole.double()-3*early.double())/8).to(whole.dtype)


def prepare(data):
    src=data/RUN;archive=read(src/'COMPLETE.json');packed=data/'ci33_mass_replay01/ci33_mass.pth'
    check(archive['identity']==ID and archive['best']['epoch']==12 and audit.sha(packed)==PACK,'Different run')
    p=deploy.load(packed,'cuda');hist={u['epoch']:u for u in archive['history']}
    def snapshot(i):
        file=src/('epoch_%02d.pth'%i)
        check(audit.sha(file)==hist[i]['checkpoint'],'Snapshot SHA')
        ck=torch.load(file,map_location='cpu',weights_only=True)
        check(ck['identity']==ID and ck['epoch']==i and digest_state(ck['model'])==hist[i]['weights'],'Wrong average')
        return ck['model']
    early,whole=snapshot(4),snapshot(12)
    check(digest_state(whole)==digest_state(p.net.state_dict())==deploy.HEAD,'Baseline mismatch')
    keys={k for k,_ in p.net.named_parameters()};changed={};nets={};specs={}
    for arm in ARMS:
        h=copy.deepcopy(p.net);chosen=[]
        for name,param in h.named_parameters():
            kind=block(name)
            if arm=='all' or kind==arm or (arm=='both' and kind!='rest'):
                param.copy_(late_average(whole[name],early[name]));chosen.append(name)
        for name in set(whole)-keys:check(torch.equal(whole[name],early[name]),'Buffer drift: '+name)
        nets[arm]=h;changed[arm]=chosen;f=h['field']
        edges=(f.signs*F.softplus(f.factor)).cpu().numpy()
        specs[arm]=dict(p.spec,edges=edges.tolist())
        if arm!='all':np.testing.assert_array_equal(edges,p.spec['edges'])
    check(set(changed['query']).isdisjoint(changed['scorer']) and
          set(changed['both'])==set(changed['query'])|set(changed['scorer']) and set(changed['all'])==keys,'Factorial')
    meta=dict(plan=PLAN,source=ID,packing=PACK,checkpoint={str(i):hist[i]['checkpoint'] for i in (4,12)},
              weights={k:digest_state(h.state_dict()) for k,h in nets.items()},keys=changed,
              code=audit.sha(Path(__file__)),specs=specs)
    check(len(set(meta['weights'].values()))==len(ARMS),'Inactive intervention')
    return p,nets,meta


@torch.no_grad()
def run(data,root,smoke):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    p,nets,m=prepare(data);scan=read(data/'ci27_scan01/data.json')
    ds=dataset(Path(read(data/'ci33_local_rgb.json')['images']),'test');names=np.asarray([s.file_name for s in ds.samples])
    check(len(ds)==len(set(names))==4572,'Dataset size')
    if not smoke:
        root.mkdir(exist_ok=False);atomic(root/'manifest.json',m);log(root,'init',weights=m['weights'])
    pos=0;rows={}
    for batch,ix in batches(ds,list(range(len(ds))),5,0):
        np.testing.assert_array_equal(ix,np.arange(pos,pos+len(ix)))
        check(all(file_sha256(ds.samples[i].image_path)==scan['test_hashes'][i] for i in ix),'Image mismatch')
        raw=deploy.image.encode(p,batch['image'].cuda());before=None
        for k,h in nets.items():
            _,loc,aux,_,_=deploy.image.predict(p.mod,h,raw,'live');v=loc['z'];a=aux['aa']
            check((a.gt(0).sum(-1)==96).all() and (aux['ar'].gt(0).sum(-1)==48).all(),'Budget')
            if k=='original':before=(v,a,aux['ar'])
            if k!='all':check(torch.equal(before[0][:,4:],v[:,4:]) and torch.equal(aux['ar'],before[2]),'Reason leak')
            if k=='scorer':check(torch.equal(before[1],a),'Scoring changed addresses')
            if k=='query':query=a
            if k=='both':check(torch.equal(query,a),'Inconsistent factorial')
            def append(key,value):
                rows.setdefault(key,[]).append(torch.stack(value.chunk(2),1).cpu().numpy())
            append(k+'_views',v);append(k+'_changed',(a.gt(0)&before[1].eq(0)).sum(-1).byte())
            if k in ('original','all'):
                head=h['detail'];u=F.layer_norm(head.kv(raw.flatten(1,2)).chunk(2,-1)[1],(128,))
                weight,i=aux['ar'][:,9:].topk(48,-1)
                x=u[torch.arange(len(v),device=u.device)[:,None,None],i]
                moments=patch.patch_stats((x*head.rout[9:,None]).sum(-1),weight)
                append(k+'_moments',moments[:,:,[1,2]])
        pos+=len(ix)
        if smoke:print('PHASE_OK',pos,m['weights']);return
        if pos==5 or pos%500==0 or pos==len(ds):log(root,'rgb',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
    check(pos==len(ds) and m['weights']=={k:digest_state(h.state_dict()) for k,h in nets.items()},'Weights or coverage')
    sha=atomic_npz(root/'pred.npz',names=names,**{k:np.concatenate(v) for k,v in rows.items()})
    atomic(root/'COMPLETE.json',dict(sha=sha,n=pos,manifest=audit.sha(root/'manifest.json')));log(root,'complete',sha=sha)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true');run(**vars(ap.parse_args()))

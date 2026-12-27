"""Fixed 12th epoch RGB replay: local terminal evidence crossed with conditional addressing."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_image as image
import ci33_query_probe as model
from ci33_boundary_pairs import paired
from ci33_local_rgb import dataset
from ci33_tail_trial import batches
from ci33_full_verify import check_inputs, RUN, read, audit, dec, check, count, score
from ci33_ground_verify import OWNER
from ci33_jec_verify import explain
from fate_oia.engine.ci26_base import atomic, digest_state, log
from fate_oia.engine.ci27_replay import atomic_npz
from fate_oia.utils.aie_hashes import file_sha256


@torch.no_grad()
def collect(data,root,smoke):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    ref=data/RUN;m,y,g,names,*_=check_inputs(data,ref);head=ref/'epoch_12.pth'
    best=read(ref/'COMPLETE.json')['best']; weights=data/'dinov2_vits14_reg4_pretrain.pth'
    check(best['epoch']==12 and best['checkpoint']==audit.sha(head),'Wrong checkpoint')
    ds=dataset(Path(read(data/'ci33_local_rgb.json')['images']),'test')
    p=image.load_model(head,weights,'cuda');p.backbone.eval()
    check(p.digest==best['weights'] and digest_state(p.backbone.state_dict())==m['public'],'Weights')
    hashes=read(data/'ci27_scan01/data.json')['test_hashes']
    np.testing.assert_array_equal(names,[s.file_name for s in ds.samples]);np.testing.assert_array_equal(y,[s.action+s.reason for s in ds.samples])
    with np.load(ref/'epoch_12.npz',allow_pickle=False) as archive:
        old=np.stack([archive['z'],archive['flip']],1)
    if not smoke:
        root.mkdir(exist_ok=False)
        atomic(root/'manifest.json',dict(head=best['checkpoint'],parent=m['identity'],cache=False,fit=False,labels_in_forward=False,
               n=len(y),code=audit.sha(Path(__file__)),weights=p.digest,spec=p.spec))
    rows={};pos=0
    for batch,ix in batches(ds,list(range(len(ds))),5,0):
        check(all(file_sha256(ds.samples[i].image_path)==hashes[i] for i in ix),'Image mismatch')
        raw=image.encode(p,batch['image'].cuda());field,live,aux,_,_=model.predict(p.mod,p.net,raw,'live')
        _,fixed,ctx,_,_=model.predict(p.mod,p.net,raw,'static')
        check(torch.equal(live['z'][:,4:],fixed['z'][:,4:]) and torch.equal(aux['c'],ctx['c']),'Unintended intervention')
        trace=(aux['aa'].gt(0)&ctx['aa'].eq(0)).sum(-1).byte()
        check((aux['aa'].gt(0).sum(-1)==96).all() and (ctx['aa'].gt(0).sum(-1)==96).all(),'Budget')
        for k,u in [('global',field['z']),('live',live['z']),('static',fixed['z']),('changed',trace)]:
            rows.setdefault(k,[]).append(torch.stack(u.chunk(2),1).cpu().numpy())
        pos+=len(ix)
        if smoke:
            print('CHECK',pos,float(abs(rows['live'][0]-old[:pos]).max()),flush=True);return
        if pos==5 or pos%500==0 or pos==len(y):log(root,'rgb',n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
    check(pos==4572,'Image count'); arrays={k:np.concatenate(v) for k,v in rows.items()}
    sha=atomic_npz(root/'outputs.npz',names=names,**arrays)
    atomic(root/'COMPLETE.json',dict(n=pos,sha=sha,manifest=audit.sha(root/'manifest.json'),
                                    view_error=float(abs(old-arrays['live']).max())))


def verify(data,root):
    ref=data/RUN;m,y,g,names,*_=check_inputs(data,ref); e=read(root/'COMPLETE.json');meta=read(root/'manifest.json')
    check(e['n']==meta['n']==4572 and e['manifest']==audit.sha(root/'manifest.json') and e['sha']==audit.sha(root/'outputs.npz')
          and meta['head']==audit.sha(ref/'epoch_12.pth') and not meta['fit'] and not meta['cache'] and
          meta['parent']==m['identity'] and meta['code']==audit.sha(Path(__file__)),'Identity')
    spec=meta['spec'];w=np.array(spec['edges']);tau=np.asarray(m['tau']);cut=dec.logit(tau)
    with np.load(root/'outputs.npz',allow_pickle=False) as f,np.load(ref/'epoch_12.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['names'],f['names']);np.testing.assert_array_equal(names,f['names'])
        glob,live,static=f['global'],f['live'],f['static']; bits=a['pred'];changes=f['changed']
        check(np.array_equal(live[:,:,4:],static[:,:,4:]) and changes.max()<=96,'Address-only control')
        expected=dict(prior=m['prior'],tau=m['tau'],groups=m['groups'],reflect=dec.PI.tolist(),mirror=.25,edges=a['edges'].tolist())
        check(expected==spec and e['view_error']==float(abs(live-np.stack([a['z'],a['flip']],1)).max()),'Reference')
    def decode(v):return model.axis.read(v[:,0],v[:,1],spec)
    def raw(v):return dec.signed_readout(v[:,0],v[:,1],w,spec['prior'],mode='mirror_only')
    z=decode(live);mismatch=int(np.sum((z>=cut)!=bits)); controls={}
    for name,v in [('live',live),('static',static)]:
        normal=decode(v);temp=v.copy();temp[:,:,13:]=glob[:,:,13:]
        altered=normal.copy();altered[:,2:4]=decode(temp)[:,2:4]
        controls[name]=normal;controls[name+'_global']=altered
    np.testing.assert_allclose(z-controls['live_global'],controls['static']-controls['static_global'],atol=2.e-12,rtol=0)
    result=score(z,controls,y,g,tau,2000)
    v=raw(live);b=raw(glob);delta=np.logaddexp(0,v[:,4:])-np.logaddexp(0,b[:,4:]);local=delta@w.T
    strata={};rng=np.random.default_rng(314159)
    for k in [2,3]:
        ctrl=controls['live_global'][:,k];quiet=~y[:,4:][:,OWNER==k].any(1)
        np.testing.assert_allclose(z[:,k]-ctrl,local[:,k],atol=2.e-12,rtol=0)
        features=dict(local=local[:,k],support=delta@w[k].clip(min=0),restriction=delta@w[k].clip(max=0),
                      wrong=local[:,5-k],total=z[:,k],control=ctrl,global_vote=ctrl-v[:,k])
        rows=strata[str(k)]={key:paired(c,y[:,k],g,quiet,features,cut[k],rng) for key,c in [('with_global',ctrl),('raw',v[:,k])]}
        for group,mask in [('silent',quiet),('marked',~quiet)]:
            correct=(z[:,k]>=cut[k])==y[:,k]; was=(ctrl>=cut[k])==y[:,k]
            rows[group]=dict(n=int(mask.sum()),fix=int((mask&~was&correct).sum()),harm=int((mask&was&~correct).sum()))
    result.update(source=e['sha'],n=len(y),groups=len(set(g)),bit_mismatch=mismatch,view_error=e['view_error'],
                  reference=count(y,bits),strata=strata,conditional={k:explain(v,y,z,cut) for k,v in [('global',glob),('live',live)]},
                  addresses=(.75*changes[:,0]+.25*changes[:,1,[0,1,3,2]]).mean(0).tolist(),
                  scope='Already selected development checkpoint. Local GPU replay, not blind testing. No fitting.')
    audit.save(root/'verified.json',result);print('VERIFIED',mismatch,result['baseline']['f1'],result['conditional'])
    for k,t in strata.items():
        print(k,t['silent'],t['marked'],[t[j][i]['concordance']['local'] for j in ['with_global','raw'] for i in ['silent','marked']])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--verify',action='store_true');args=ap.parse_args()
    if not args.verify:collect(args.data,args.root,args.smoke)
    if not args.smoke:verify(args.data,args.root)

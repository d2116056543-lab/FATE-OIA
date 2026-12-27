"""Finite-step, fixed-threshold calibration stress test with same-image counterfactuals."""
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_mod_trial as trial
from ci33_mod_trial import mod,old
from ci33_tail_trial import setup,batches,model,decode,atomic_npz,log,atomic,object_sha256,digest_state
from ci33_full_verify import audit,check,read,dec,score,axis,count
from ci33_reflection import views,ledger


PLAN=dict(n=1312,scale=1.,cap=.05,step='one normalized descent step, not iterative training',
          position='raw residual before block 8',max_logit_shift=.01,max_rate_shift=.005,
          primary='true',uses_development=False,models=1,feature_cache=False,mirror=.25,
          note='Adaptation on the training side. Prior task weights saw these images. No test selection here.')


def load(data,mid,root,device):
    m=read(root/'manifest.json');e=read(root/'COMPLETE.json');p=setup(data,device)
    check(e['identity']==m['identity']==object_sha256({k:v for k,v in m.items() if k!='identity'}) and
          m['gate']==audit.sha(mid/'gate.json') and m['weight']==p.digest and m['plan']==trial.PLAN and
          e['n']==1920 and m['order']==object_sha256(old.partition(data)),'Direction identity')
    check(not list(root.glob('*.part')) and all(audit.sha(root/k)==h for k,h in e['files'].items()) and
          all(audit.sha(Path(__file__).with_name(k))==h for k,h in m['sources'].items()),'Direction source')
    probes=[mod.evidence(mid,sham).to(device) for sham in (False,True)]
    check([digest_state(r.state_dict()) for r in probes]==m['probes'][:2],'Probe drift')
    ck=torch.load(root/'sketch.pth',map_location='cpu',weights_only=True)
    out=torch.load(root/'directions.pth',map_location='cpu',weights_only=True)
    check(ck['step']==64 and ck['identity']==out['identity']==m['identity'],'Wrong sketch')
    stats,rebuilt=trial.summarize(ck['arrays'],ck['spatial'])
    check(stats=={k:e[k] for k in stats} and digest_state(rebuilt)==digest_state({k:out[k] for k in rebuilt}),'Reconstruction drift')
    return p,probes,dict(basis=out['basis'].to(device),random=out['random'].to(device),local=out['local'].to(device),
                         direction={k:v.to(device) for k,v in out['direction'].items()}),e


def matched(mid,h,terms,params):
    # Only the negative controls use the primary arm's energy; the primary is autonomous.
    u=params['basis'];w=params['direction'];patch=h[:,5:];orig=patch.norm(dim=(1,2),keepdim=True)
    def make(k):
        q=params['random'] if k=='random' else u
        if k.startswith('local_'):q=params['local']
        source={'local_sham':'sham','local_shuffled':'shuffled'}.get(k,k)
        evidence=terms[source] if source in ('sham','shuffled') else terms['true']
        d=mod.delta(mid,evidence,q,w[k]*PLAN['scale'],k=='add')
        return d,q
    d,q=make('true');goal=torch.minimum(d.norm(dim=(1,2),keepdim=True),PLAN['cap']*orig)
    for k in ['true']+[name for name in w if name!='true']:
        if k!='true':d,q=make(k)
        d=d*(goal/d.norm(dim=(1,2),keepdim=True).clamp_min(1.e-12));change=d@q.T
        torch.testing.assert_close(change.norm(dim=(1,2),keepdim=True),goal,rtol=3.e-4,atol=1.e-6)
        if k!='add':check(change.mean(1).abs().max()<5.e-6,'Drift before nonlinear suffix')
        yield k,torch.cat((h[:,:5],patch+change),1),(goal/orig).flatten()


@torch.no_grad()
def infer(p,probes,params,rgb,ids,verify=False):
    x=torch.cat((rgb,rgb.flip(-1)));ctx=old.bridge.prefix(p,x);_,mid,h=ctx
    def logits(z):
        raw=old.bridge.suffix(p,ctx,z)
        return torch.stack(model.compact(p,raw)[2].chunk(2),1).cpu().numpy()
    terms=mod.conditions(mid,probes,ids);table={'original':logits(h)}
    if verify:
        w=params['direction']['true'];zero=mod.write(h,mid,terms['true'],params['basis'],torch.zeros_like(w))
        check(torch.equal(h,zero),'Zero adapter drift')
        np.testing.assert_array_equal(logits(zero),table['original'])
    for k,z,relative in matched(mid,h,terms,params):
        if k=='true' and verify:
            actual=mod.write(h,mid,terms['true'],params['basis'],params['direction']['true']*PLAN['scale'],cap=PLAN['cap'])
            check(torch.equal(z,actual),'Standalone candidate changed')
        table[k]=logits(z)
    table['relative']=torch.stack(relative.chunk(2),1).cpu().numpy()
    return table


def evaluate(table,y,names,spec):
    ref=table['original'];a,b,z,_=views(ref[:,0],ref[:,1],spec);tau=np.array(spec['tau']);cut=dec.logit(tau)
    outputs={k:axis.read(x[:,0],x[:,1],spec) for k,x in table.items() if k!='relative'}
    g=np.array([Path(t).stem.split('_')[0] for t in names]);out=score(z,outputs,y,g,tau,4000)
    def risk(v):
        q=np.logaddexp(0.,np.where(y,-v,v));return np.array([q[:,:4].mean(),q[:,4:].mean()])
    for k,v in outputs.items():
        st=out['scores'][k];check(st['f1']==count(y,v>=cut),'Wrong units')
        st.update(strata=ledger(v,z,y,cut,(a>=cut)!=(b>=cut)),bce_delta=(risk(v)-risk(z)).tolist(),
                  max_abs_mean=float(abs((v-z).mean(0)).max()),max_abs_rate=float(abs((v>=cut).mean(0)-(z>=cut).mean(0)).max()))
        print(k,st['f1'][::2],st['equal_tp'],st['corrected'],st['harmed'],st['bce_delta'],st['max_abs_mean'],st['max_abs_rate'],flush=True)
    s=out['scores']['true'];base=out['baseline']['f1']
    gates=dict(drift=s['max_abs_mean']<PLAN['max_logit_shift'] and s['max_abs_rate']<PLAN['max_rate_shift'],
               improves=s['f1'][0]>base[0] and s['f1'][2]>=base[2],ordering=s['equal_tp'][0]>0 and s['equal_tp'][1]>=0,
               conditional=all(s['equal_tp'][0]>row['equal_tp'][0] for k,row in out['scores'].items() if k in ['sham','random','add','shuffled']))
    out.update(gates=gates,median_energy=float(np.median(table['relative'])),max_energy=float(np.max(table['relative'])))
    return out


def run(data,mid,source,root,micro,resume,smoke):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    p,probes,params,screen=load(data,mid,source,'cuda');ids=p.cal
    m=dict(plan=PLAN,weight=p.digest,source=audit.sha(source/'COMPLETE.json'),order=object_sha256(ids),
           channels=read(source/'manifest.json')['channels'],params=digest_state(params),micro=micro,
           script=audit.sha(Path(__file__)),spec=p.spec,screen=screen['screen'])
    ident=m['identity']=object_sha256(m);path=root/'pred.npz';start=0
    names=np.array([p.ds.samples[i].file_name for i in ids]);check(len(ids)==len(set(names))==1312 and micro==5,'Protocol')
    parts={k:[] for k in ['original',*params['direction'],'relative']}
    if not smoke:
        if resume:
            check(read(root/'manifest.json')==m,'Changed configuration')
            if path.exists():
                with np.load(path,allow_pickle=False) as f:
                    start=len(f['names']);check(str(f['identity'])==ident,'Wrong predictions')
                    np.testing.assert_array_equal(f['names'],names[:start])
                    for k in parts:parts[k].append(f[k])
        else:atomic(root/'manifest.json',m)
        log(root,'init',identity=ident,start=start)
    pos=start
    with np.load(data/'ci33_tail01'/'select_partial.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],names);original=f['original']
    for j,(batch,ix) in enumerate(batches(p.ds,ids[start:],micro,0),1):
        row=infer(p,probes,params,batch['image'].cuda(),ix,j==1)
        np.testing.assert_array_equal(row['original'],original[pos:pos+len(ix)])
        if smoke:print('MOD_FINITE_SMOKE_OK',list(row),row['relative'].mean());return
        for k in parts:parts[k].append(row[k])
        pos+=len(ix)
        if j==1 or j%60==0 or pos==len(ids):log(root,'inference',n=pos,peak_mib=torch.cuda.max_memory_reserved()//2**20)
        if j%60==0 or pos==len(ids):atomic_npz(path,identity=np.array(ident),names=names[:pos],**{k:np.concatenate(v) for k,v in parts.items()})
    check(pos==len(ids) and digest_state(p.net.state_dict())==p.digest,'Rows or frozen parent')
    y=np.asarray([p.ds.samples[i].action+p.ds.samples[i].reason for i in ids],bool)
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],names);np.testing.assert_array_equal(f['original'],original)
        table={k:f[k] for k in parts};check(all(np.isfinite(v).all() for v in table.values()),'Nonfinite')
    out=evaluate(table,y,names,p.spec);passed=screen['screen'] and all(out['gates'].values())
    out.update(identity=ident,n=len(y),direction_pass=screen['screen'],admit=passed,sha=audit.sha(path),scope=PLAN['note'])
    atomic(root/'COMPLETE.json',out);log(root,'complete',admit=passed,gates=out['gates'])


if __name__=='__main__':
    import msvcrt
    parser=argparse.ArgumentParser()
    for key in ['data','mid','source','root']:parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--micro',type=int,default=5);parser.add_argument('--smoke',action='store_true');parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    if a.smoke:run(**vars(a));raise SystemExit
    a.root.mkdir(exist_ok=a.resume);check(not (a.root/'COMPLETE.json').exists(),'Already completed')
    with (a.root/'lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:run(**vars(a))
        except Exception as exc:log(a.root,'failed',message=str(exc)[:420]);raise
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

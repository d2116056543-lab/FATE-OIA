"""Check sign reversals and predeclare a label-free, one-witness query intervention."""
import argparse
from pathlib import Path
import numpy as np
from ci33_ground_verify import load, audit, read, check, dec, count, OWNER, SIGN
from ci33_verify import score
from ci33_mir_cond import test_delta


def side(x):
    return np.stack([x[:,OWNER==j] for j in (2,3)],1)


def index(x,ix):
    return np.take_along_axis(x,ix[...,None],axis=2)[...,0]


def diagnose(a,spec,visual=None):
    z=a['live'];y=a['y'];tau=a['tau'];p=side(a['prob']);t=side(a['stats'])
    cut=dec.logit(tau);bits=z>=cut;true_r=side(y[:,4:]);reported=side(bits[:,4:]);real=true_r[:,:,3:].any(2)&~true_r[:,:,:3].any(2)
    marked=real&~y[:,2:4];prediction=bits[:,2:4];d=t[...,9];q=t[...,10]
    w=np.asarray(spec['edges'])[OWNER,np.arange(21)]
    msg=side(-np.log1p(-a['prob'])*w);out={}
    for tag,r in [('reported',reported),('triggered',p>.30)]:
        selected=(true_r&r);selected[:,:,:3]=False
        ix=np.where(selected,p,-1.).argmax(-1)
        for k,b in [('fp',prediction),('tn',~prediction)]:
            m=marked&selected.any(2)&b
            row=dict(n=int(m.sum()),groups=len(set(a['group'][np.nonzero(m)[0]])))
            for key,v in dict(direct=d,query=q,condition=d+q,complete=d+q+msg).items():
                x=index(v,ix)[m];row[key]=dict(wrong_sign=int((x>0).sum()),mean=float(x.mean()) if x.size else None)
            row['any_reverse']=int((m&((d+q>0)&selected).any(-1)).sum())
            row['all_reverse']=int((m&((d+q>0)|~selected).all(-1)).sum())
            row['correct_if_removed']=int((m&(z[:,2:4]-index(d+q+msg,ix)<cut[2:4])).sum()) if k=='fp' else None
            if visual is not None:
                row['positive_disc']=int((m&(visual>0)).sum())
                row['positive_disc_negative_direct']=int((m&(visual>0)&(index(d,ix)<0)).sum())
            out[tag+'_'+k]=row
    out['silent_mass']=float((p.sum(-1)[~true_r.any(-1)]).mean())
    out['prior_silent_zero_rate']=float((p<=side(np.array(spec['prior'])[None,4:])).all(-1)[~true_r.any(-1)].mean())
    return out


def decisions(p,d,q):
    # Each side independently keeps the direct score and all signed messages. Only one
    # adverse address effect is removed, selected by raw reporting probability, not GT.
    sign=SIGN[OWNER==2];adverse=(sign*q<0)&(sign*d>0)
    rank=np.where(adverse,p,-1.);best=rank.argmax(-1);present=adverse.any(-1)
    return dict(conflict=np.where(present,index(q,best),0.),all_top=index(q,p.argmax(-1)),
                opposite_rank=np.where(present,index(q,np.where(adverse,p[:,::-1],-1.).argmax(-1)),0.),
                remove_both=np.where(present,index(q+d,best),0.),
                no_direct_test=np.where((sign*q<0).any(-1),index(q,np.where(sign*q<0,p,-1.).argmax(-1)),0.))


def pretest(a,query=None):
    p=side(a['prob']);t=side(a['stats']);d=t[...,9];q=t[...,10] if query is None else query
    z=a['live'];y=a['y'];g=a['group'];tau=a['tau'];b=z>=dec.logit(tau);alts={}
    for k,v in decisions(p,d,q).items():
        out=z.copy();out[:,2:4]-=v;alts[k]=out
    r=score(z,alts,y,g,tau,2000);res={}
    for k,x in r['scores'].items():
        res[k]=dict(macro=x['f1'][::2],fixed=x['corrected'][0],harm=x['harmed'][0],equal=x['per_label']['equal_tp'][2:4],
                    delta_ci=x['delta_ci'][0],tp_test=test_delta(y,alts[k],b,z,g),rank=x['decomposition']['rank'][0])
    return res


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--data',type=Path,required=True);data=arg.parse_args().data
    root=data/'ci33_ground01';spec=read(root/'manifest.json')['spec'];result={}
    for part in ('cal','outer'):
        a=load(data,root,part);details=diagnose(a,spec);test=pretest(a)
        result[part]=dict(details=details,test=test)
        print(part,details['reported_fp'],details['reported_tn'],details['prior_silent_zero_rate'])
        for k,x in test.items():print(k,x['macro'],x['equal'],x['fixed'],x['harm'])
    result.update(code=audit.sha(Path(__file__)),source=audit.sha(root/'COMPLETE.json'),
                  note='Query at removed condition; subtracting this decomposition is NOT rerouting with the live condition intact. Labels used only in diagnosis and scoring.')
    audit.save(root/'path_audit.json',result)

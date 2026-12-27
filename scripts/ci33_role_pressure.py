"""Post-hoc action BCE derivatives at a fixed head; no optimizer step or deployment changes."""
import argparse
from pathlib import Path
import numpy as np
from ci33_lift_verify import archive, dec, check, audit, OWNER


def breakdown(v,y,spec):
    raw=dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'],mode='mirror_only')
    live=dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'])
    w=np.asarray(spec['edges']);p=np.logaddexp(0.,raw[:,4:]);truth=y[:,:4].astype(bool)
    plus=p@w.clip(min=0).T;minus=p@w.clip(max=0).T;msg=plus+minus
    a=raw[:,:4];np.testing.assert_allclose(a+msg,live[:,:4],rtol=0,atol=2.e-12)
    # The worst vertex for monotone binary cross-entropy retains only adverse votes.
    signed=np.where(truth,1.,-1.);worst=np.where(truth,minus,plus)
    cut=dec.logit(spec['tau'])[:4];zero=np.zeros_like(a)
    shifts=dict(original=zero,write=msg,net=np.where(signed*msg<0,msg,zero),role=worst)
    grad={k:dec.sigmoid(-signed*(a+d)) for k,d in shifts.items()}
    np.testing.assert_allclose(grad['net'],np.maximum(grad['write'],grad['original']))
    np.testing.assert_allclose(grad['role'],np.maximum.reduce([dec.sigmoid(-signed*(a+d)) for d in (zero,msg,plus,minus)]))
    check(((grad['role']-grad['net'])>=-1.e-12).all(),'Incorrect worst endpoint')
    before=a>=cut;after=(a+msg)>=cut;flip=before!=after
    report=y[:,4:]@np.eye(4)[OWNER]>0;out={}
    for axis,select in [('front',np.arange(4)<2),('side',np.arange(4)>=2)]:
        for tag,mask in [('silent',~report),('reported',report)]:
            for bit in (0,1):
                keep=select&mask&(truth==bit);key=f'{axis}_{tag}_{bit}'
                if not keep.any():continue
                mass={k:float(u[keep].sum()) for k,u in grad.items()}
                out[key]=dict(positions=int(keep.sum()),before_errors=int((keep&(before!=truth)).sum()),
                              corrected=int((keep&flip&(after==truth)).sum()),harmed=int((keep&flip&(after!=truth)).sum()),
                              mass=mass,relative_to_raw={k:t/mass['original'] for k,t in mass.items()},
                              mean_vote=float(msg[keep].mean()))
    check(sum(v['positions'] for v in out.values())==truth.size,'Coverage')
    return out


def run(data):
    parts={}
    for part in ('outer','cal'):
        a=archive(data,data/'ci33_lift01',part);s=breakdown(a['views']['live'],a['y'],a['spec'])
        parts[part]=dict(rows=len(a['y']),source=a['source'],groups=s)
        for k,v in s.items():
            print(part,k,v['positions'],v['corrected'],v['harmed'],[round(x,3) for x in v['relative_to_raw'].values()])
    return dict(parts=parts,verifier=audit.sha(Path(__file__)),
                scope='Native-oriented 75:25 logit. Absolute derivative of the terminal action BCE with respect to '
                      'the mixed logit, not the full loss, earlier batches or a parameter gradient. Labels only for diagnosis.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);d=p.parse_args().data
    audit.save(d/'ci33_role_pressure.json',run(d))

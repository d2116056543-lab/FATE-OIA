"""Attribute individual switches to exact signed messages, never use the switches for prediction."""
import argparse
from pathlib import Path
import numpy as np
from ci33_bpe_transfer_verify import ID,b,check_inputs,RUN


def messages(v,d,spec):
    u=v.astype(float);u[:,0,13:]+=d.clip(-1.5,1.5);u[:,1,13:]+=d[:,b.dec.PI[13:]-13].clip(-1.5,1.5)
    def read(a):return b.axis.read(a[:,0],a[:,1],spec)
    def evidence(a):return b.dec.signed_readout(a[:,0],a[:,1],spec['edges'],spec['prior'],mode='mirror_only')[:,13:]
    base,new=read(v),read(u);w=np.asarray(spec['edges'])[:,9:]
    msg=(np.logaddexp(0.,evidence(u))-np.logaddexp(0.,evidence(v)))[:,None,:]*w[None]
    np.testing.assert_allclose(msg.sum(-1),new[:,:4]-base[:,:4],rtol=0,atol=2.e-12)
    return base,new,msg


def analyze(data,root):
    meta=b.read(root/'manifest.json');spec=meta['spec'];report=b.read(root/'verified.json')
    b.check(report['identity']==meta['identity']==ID and report['prediction_sha']==b.audit.sha(root/'pred.npz'),'Archive')
    _,y,g,names,*_=check_inputs(data,data/RUN);tau=np.asarray(spec['tau']);cut=b.dec.logit(tau)
    with np.load(root/'pred.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],names);old,z,msg=messages(f['views'],f['delta'],spec)
    a=old>=cut;c=z>=cut;changed=a!=c
    np.testing.assert_array_equal(b.count(y,c),report['scores']['side_reason']['f1'])
    flips=[]
    for i,j in zip(*np.where(changed[:,:4])):
        values=msg[i,j];active=np.flatnonzero(np.asarray(spec['edges'])[j,9:]!=0);big=int(np.argmax(abs(values)))
        decisive=[int(k+13) for k in active if ((z[i,j]-values[k]>=cut[j])!=c[i,j])]
        rec=dict(image=str(names[i]),action=int(j),truth=int(y[i,j]),corrected=bool(c[i,j]==y[i,j]),
                 before=float(old[i,j]-cut[j]),after=float(z[i,j]-cut[j]),
                 largest=big+13,necessary=decisive,true_reasons=[int(k+13) for k in active if y[i,k+13]],
                 changed_reasons=[int(k+13) for k in active if changed[i,k+13]],
                 terms={str(k+13):float(values[k]) for k in active})
        print(j,rec['corrected'],rec['largest'],rec['necessary'],rec['changed_reasons'],rec['before'],rec['after']);flips.append(rec)
    classes={};rows=report['scores']['side_reason']['decomposition']['classes']
    for j in range(13,25):
        def metrics(x):
            positive=x[:,j];truth=y[:,j];tp=int((positive&truth).sum());n=int(positive.sum());m=int(truth.sum())
            return dict(tp=tp,fp=n-tp,fn=m-tp,f1=2.*tp/(n+m))
        pre,post=metrics(a),metrics(c);entry=rows[j];gain=(post['f1']-pre['f1'])/21
        np.testing.assert_allclose(gain,(entry['rank']+entry['rate'])/21,atol=1.e-12)
        classes[str(j)]=dict(before=pre,after=post,macro_share=gain,
                            mean_message=float(np.abs(msg[:,:,j-13]).sum(1).mean()),positives=int(y[:,j].sum()))
    print('class contribution',sorted([(k,round(v['macro_share'],7)) for k,v in classes.items()],key=lambda t:-abs(t[1])))
    np.testing.assert_allclose(sum(q['macro_share'] for q in classes.values()),b.count(y,c)[2]-b.count(y,a)[2],atol=1.e-12)
    return dict(source=b.audit.sha(root/'verified.json'),code=b.audit.sha(Path(__file__)),flips=flips,classes=classes,
                scope='Post hoc path diagnosis only, zero-based combined columns. Dropping one message is not an image intervention.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    a=ap.parse_args();b.audit.save(a.root/'path.json',analyze(a.data,a.root))

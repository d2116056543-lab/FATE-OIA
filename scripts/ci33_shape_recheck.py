"""Repeat inference-side controls with the learned readout and all old scores fixed."""
import argparse
from pathlib import Path
import numpy as np
from ci33_mid_shape import descriptor, matrix
from ci33_mid_did import read, load, audit, check, dec, fit, bins, fixed_volume, count, loss


def run(data,mid,root):
    t,m,s,z,q,u,y,g,folds,tau,dis=load(data,mid,root);report=read(root/'shape.json');out={}
    check(report['code']==audit.sha(Path(__file__).with_name('ci33_mid_shape.py')) and
          report['engine']==audit.sha(Path(__file__).with_name('ci33_mid_did.py')),'Changed method')
    a=z[:,2:4];cut=dec.logit(tau)[2:4];target=y[:,2:4];before=a>=cut
    def metrics(pred):
        top=fixed_volume(pred,before);hit=((top&target).astype(int)-(before&target)).sum(0)
        bits=z>=dec.logit(tau);bits[:,2:4]=pred>=cut
        return [int(hit.sum()),int(hit[0]),int(hit[1]),count(y,bits)[0],float((loss(pred,target)-loss(a,target)).mean())]
    for arm,name in enumerate(['shape','sham','permuted']):
        x=descriptor(t,m,s,z,q,arm);shift=np.zeros_like(a);runs=np.zeros((199,*shift.shape))
        for f,rec in enumerate(report['records'][name]):
            tr=folds!=f;h=matrix(x,u,tr,name);d,b=fit(h,a,target,tr,rec['reg'],rec['cap'])
            np.testing.assert_allclose(b['coef'],rec['coef'],atol=1.e-10,rtol=0);shift[~tr]=d[~tr]
        for f in range(5):
            tr=folds!=f
            for j in range(len(runs)):
                d,n=bins(shift,a,u,tr,g,81823+5*j+f);check(n>1.90*(~tr).sum(),'Low matching coverage')
                runs[j,~tr]=d[~tr]
        original=metrics(a+shift);row=report['scores'][name]
        check(original[0]==row['equal_tp'][0] and original[3]==row['f1'][0],'Replay mismatch')
        null=np.asarray([metrics(a+d) for d in runs]);sign=np.array([1,1,1,1,-1])
        out[name]=dict(actual=original,middle_95=np.percentile(null,[2.5,50,97.5],axis=0).tolist(),
                       exceed=((1+(null*sign>=np.asarray(original)*sign).sum(0))/200).tolist())
        print(name,out[name],flush=True)
    audit.save(root/'permutations.json',dict(code=audit.sha(Path(__file__)),source=audit.sha(root/'shape.json'),
          matched=['old lateral score','old restriction silence'],n=len(y),seed=81823,repeats=199,
          fields=['equal TP','left TP','right TP','Act_mF1','lateral BCE change'],results=out,
          limitation='Descriptive inference-side negative control; not a retraining seed test or exact conditional p-value.'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ('data','mid','root'):ap.add_argument('--'+arg,type=Path,required=True)
    run(**vars(ap.parse_args()))

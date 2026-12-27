"""Small exact checks for the streaming audit; the sample targets are synthetic."""
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
from torch import nn
import ci28_demand as addon
import ci28_exchange as exchange
import ci33_null as probe


def solve_test():
    x=torch.randn(40,4,19,dtype=torch.float64);base=torch.randn(40,4,dtype=torch.float64)
    y=torch.randint(0,2,(40,4)).double();stats=probe.StreamingFit()
    for t in [slice(0,9),slice(9,17),slice(17,40)]:stats.add({'arm':x[t]},base[t],y[t])
    params=stats.solve();a=probe.apply({'arm':x},params)['arm']
    for j in range(4):
        u=x[:,j]-x[:,j].mean(0);p=base[:,j].sigmoid()
        lam=u.square().sum()/len(u)/probe.PLAN['rms']**2
        h=u.T@torch.diag(p*(1-p))@u+lam*torch.eye(19,dtype=torch.float64)
        b=u.T@(y[:,j]-p)
        torch.testing.assert_close(a[:,j],u@torch.linalg.solve(h,b),atol=1.e-10,rtol=0)
    print('Direct versus streaming Newton solve OK',flush=True)


@torch.no_grad()
def test(head_path, encoder, photos):
    from ci33_image import load_model, encode
    from fate_oia.transforms import AspectRatioLetterboxTransform
    from PIL import Image
    if head_path:
        p=load_model(head_path,encoder,'cpu');model=p.net;mod=p.mod
        transform=AspectRatioLetterboxTransform(360,640,patch_size=8)
        images=[]
        for path in photos:
            with Image.open(path) as im:images.append(transform(im.convert('RGB')))
        raw=encode(p,torch.stack(images))
    else:
        mod=SimpleNamespace(addon=addon,exchange=exchange)
        signs=nn.functional.one_hot(torch.tensor(probe.old.OWNER),4).T.float();signs[:,15:]*=-1
        field=addon.Field(exchange.Field(torch.rand(25)*.7+.1,torch.ones(16)/16,signs))
        model=nn.ModuleDict({'field':field,'detail':probe.old.Witness()}).eval()
        raw=torch.randn(8,144,25,1152)
    n=len(raw)//2;groups=torch.arange(n)
    _,local,aux,_,both=probe.old.predict(mod,model,raw,'paired')
    qr=probe.basis(model)
    feat,stats=probe.measurements(raw,local,aux,qr,groups,423)
    assert set(feat)==set(probe.ARMS) and (groups[stats['donor']]!=groups[:,None]).all()
    assert stats['outside'].min()>=0 and stats['outside'].max()<=1.000001
    for k in ('selected','global','unread','predicate','wrong'):
        delta=feat[k]@model['detail'].kv.weight.T
        assert float(delta.abs().max())<1.e-4
    torch.testing.assert_close(feat['full'],feat['predicate']+feat['retained']@qr[0].T,atol=2.e-5,rtol=1.e-5)
    tiny=[0,1,n,n+1];_,l2,a2,_,_=probe.old.predict(mod,model,raw[tiny],'paired')
    small,_=probe.measurements(raw[tiny],l2,a2,qr,groups[:2],412)
    single=[0,n];_,ls,asingle,_,_=probe.old.predict(mod,model,raw[single],'paired')
    one,diag=probe.measurements(raw[single],ls,asingle,qr,groups[:1],412)
    assert not diag['valid'].any() and not one['mispaired'].any() and one['condition'].abs().max()>0
    for k in probe.ARMS:
        if k!='mispaired':
            torch.testing.assert_close(small[k],feat[k][:2],atol=5.e-5,rtol=1.e-4)
            torch.testing.assert_close(one[k],feat[k][:1],atol=5.e-5,rtol=1.e-4)
    fit=probe.StreamingFit();fit.add(feat,both[:n,:4],torch.randint(0,2,(n,4)))
    values=probe.apply(feat,fit.solve())
    assert all(t.shape==(n,4) and torch.isfinite(t).all() for t in values.values())
    print('PASS',n,'input pairs; KV projection, row conservation, prefix exclusion and batching',flush=True)


if __name__=='__main__':
    import argparse
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    a=argparse.ArgumentParser();a.add_argument('--head-path',type=Path);a.add_argument('--encoder',type=Path)
    a.add_argument('photos',type=Path,nargs='*');args=a.parse_args()
    torch.set_num_threads(4);torch.manual_seed(617);solve_test();test(**vars(args))

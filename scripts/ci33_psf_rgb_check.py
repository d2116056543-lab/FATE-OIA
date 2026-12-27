"""Full-resolution single-checkpoint path check on an unlabeled RGB, not a score run."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
from PIL import Image
import torch
from ci33_psf_trial import study,visual,pullback,exact_path,encode,dec,audit,axis
from ci33_image import load_model
from ci33_full_verify import RUN,read
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fate_oia.transforms import AspectRatioLetterboxTransform


def run(data,image):
    torch.set_num_threads(4);torch.manual_seed(4439);root=data/RUN;ck=root/'epoch_12.pth'
    assert audit.sha(ck)==read(root/'COMPLETE.json')['best']['checkpoint']
    p=load_model(ck,data/'dinov2_vits14_reg4_pretrain.pth','cpu');assert p.epoch==12
    with Image.open(image) as im:x=AspectRatioLetterboxTransform(360,640,patch_size=8)(im.convert('RGB')).unsqueeze(0)
    ctx=[study.prefix(p,v) for v in (x,x.flip(-1))];base=encode(p,x);exact_path(p,p.net,base)
    assert base.shape==(2,144,25,1152)
    b=torch.linalg.qr(torch.randn(5,1536,6))[0].transpose(1,2);a=study.Projection(b)
    update=a.delta().detach().requires_grad_(True);v=visual(p,ctx,update);assert torch.equal(v,base)
    v.requires_grad_(True);field,local,aux,z,both=study.old.predict(p.mod,p.net,v,'paired')
    print('RGB_ZERO_EXACT',p.digest,flush=True)
    seeds=[torch.autograd.grad(z[:,i:j].sum(),v,retain_graph=j!=25)[0] for i,j in ((0,4),(4,19),(19,25))]
    grads=pullback(p,ctx,update,v,seeds,True);norms=torch.stack([(w@b.transpose(1,2)).norm(dim=(1,2)) for w in grads])
    assert torch.isfinite(norms).all() and (norms>0).all()
    with torch.no_grad():
        a.B.normal_(std=.001);edited=visual(p,ctx,a.delta());merged=visual(p,ctx,merged=study.merge(p,a))
        assert torch.equal(merged,edited) and not torch.equal(v,edited) and torch.equal(v[...,:384],edited[...,:384])
        def predictions(raw):
            n,m=study.old.predict(p.mod,p.net,raw,'paired')[1]['z'].numpy().astype(float).reshape(2,1,25)
            return axis.read(n,m,p.spec)
        q=predictions(base);r=predictions(edited);s=predictions(merged);assert (r==s).all() and (q!=r).any()
        assert torch.equal(base,visual(p,ctx)) and not any(w.grad is not None for w in p.backbone.parameters())
    out=dict(test_only=True,metric_images=0,real_rgb=1,shape=list(base.shape),epoch=p.epoch,weight=p.digest,
        sha_image=audit.sha(image),role_order=['action','support','restriction'],vjp_norms=norms.tolist(),
        zero_exact=True,merged_max_error=float(abs(s-r).max()),nonzero_logit_changes=int((r!=q).sum()),
        code=audit.sha(Path(__file__)),source=audit.sha(Path(study.__file__)))
    audit.save(data/'ci33_psf_rgb_check.json',out);print('RGB_PASS',out,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--image',type=Path,required=True)
    run(**vars(ap.parse_args()))

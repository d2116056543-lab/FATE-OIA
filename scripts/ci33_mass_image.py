"""Single-file CI33 checkpoint: signed-mass conservation for lateral reason refinement."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ci33_image as image
import ci30_predicate as dec
from ci29_parent import check
from fate_oia.engine.ci26_base import atomic,digest_state


HEAD='ad1f687adc6e8cef37ed502f35388a2d39551bc8eb4129f30075d8a0acc61c23'
ENCODER='9c12c9e86893aa0fab8b2fc98f30316ddb2915c0bcf55c7427ae38be93034fe0'
VERSION='ci33-conditional-mass-v1'


class PackedEncoder(nn.Module):
    """Construct the exact frozen RegSmall architecture without another file or download."""
    prepare=image.trunk.RegSmall.prepare

    def __init__(self,state):
        super().__init__();self.patch_embed=nn.Module();self.patch_embed.proj=nn.Conv2d(3,384,14,stride=14)
        for key in ('cls_token','register_tokens','mask_token','pos_embed'):
            self.register_parameter(key,nn.Parameter(torch.empty_like(state[key])))
        self.blocks=nn.ModuleList(image.trunk.Block() for _ in range(12));self.norm=nn.LayerNorm(384,eps=1.e-6)
        self.load_state_dict(state,strict=True);self.eval().requires_grad_(False)


def export(data,path):
    from ci33_bpe_replication import source,RECEIPT,b
    from ci33_full_verify import RUN
    _,params=source(data);head=data/RUN/'epoch_12.pth';ref=b.read(data/RUN/'COMPLETE.json')['best']
    check(not path.exists() and b.audit.sha(head)==ref['checkpoint'] and ref['epoch']==12,'Head or destination')
    src=image.load_model(head,data/'dinov2_vits14_reg4_pretrain.pth','cpu')
    par=params['bipolar'];w=np.asarray(par['coef'])[13:,1::2];u=np.asarray(par['mean'])[13:,1::2]
    cal=dict(weights=torch.from_numpy(w.copy()),center=torch.from_numpy(u.copy()),receipt=RECEIPT,spec=src.spec)
    payload=dict(version=VERSION,model=src.net.state_dict(),encoder=src.backbone.state_dict(),calibration=cal,
                 calibration_hash=digest_state(cal),epoch=12)
    check(digest_state(payload['model'])==HEAD and digest_state(payload['encoder'])==ENCODER,'Model digest')
    atomic(path,payload)


def load(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True);c=ck['calibration'];s=c['spec']
    check(ck['version']==VERSION and ck['epoch']==12 and digest_state(ck['encoder'])==ENCODER and
          digest_state(ck['model'])==HEAD and digest_state(c)==ck['calibration_hash'],'Checkpoint integrity')
    mod=SimpleNamespace(exchange=image.exchange,addon=image.addon,driver=image.driver,source=image.source)
    h=image.build(mod,ck).to(device);f=h['field'];enc=PackedEncoder(ck['encoder']).to(device)
    np.testing.assert_array_equal(f.prior.cpu().numpy(),s['prior'])
    np.testing.assert_allclose((f.signs*torch.nn.functional.softplus(f.factor)).cpu().numpy(),s['edges'],rtol=1.e-6,atol=1.e-8)
    for k in ('weights','center'):
        a=c[k].numpy();check(a.shape==(12,2) and np.isfinite(a).all() and np.array_equal(a,a[dec.PI[13:]-13]),'Ties')
    return SimpleNamespace(mod=mod,net=h,backbone=enc,spec=s,w=c['weights'].numpy(),mu=c['center'].numpy())


def conserve(raw,proposed,spec):
    # Preserve support and restriction mass separately, rather than letting opposite signs cancel.
    w=np.abs(np.asarray(spec['edges'])[:,9:]).sum(0)
    def total(a):return (w*a).reshape(len(a),4,3).sum(-1)
    u=np.logaddexp(0.,raw);v=np.logaddexp(0.,proposed)
    corrected=v*np.repeat(total(u)/total(v),3,axis=1)
    np.testing.assert_allclose(total(corrected),total(u),atol=2.e-12,rtol=0)
    return corrected+np.log(-np.expm1(-corrected))


@torch.no_grad()
def logits(p,rgb):
    raw=image.encode(p,rgb);_,local,aux,_,_=image.predict(p.mod,p.net,raw,'live')
    a,f=[t.cpu().numpy().astype(float) for t in local['z'].chunk(2)]
    t=p.net['detail'];v=torch.nn.functional.layer_norm(t.kv(raw.flatten(1,2)).chunk(2,-1)[1],(128,))
    weights,ids=aux['ar'][:,9:].topk(48,dim=-1)
    patches=v[torch.arange(len(v),device=v.device)[:,None,None],ids]
    x=(patches*t.rout[9:,None]).sum(-1).double();w=weights.double();w=w/w.sum(-1,keepdim=True)
    x=x-(x*w).sum(-1,keepdim=True)
    native,flip=torch.stack([torch.logsumexp(w.log()+sign*x,-1) for sign in (1.,-1.)],-1).chunk(2)
    gaps=(.75*native+.25*flip[:,(dec.PI[13:]-13).tolist()]).cpu().numpy()
    dx=((gaps-p.mu)*p.w).sum(2).clip(-1.5,1.5)
    def raw_side(z,u):return dec.signed_readout(z,u,p.spec['edges'],p.spec['prior'],mode='mirror_only')[:,13:]
    z=image.read(a,f,p.spec);before=raw_side(a,f)
    a[:,13:]+=dx;f[:,13:]+=dx[:,dec.PI[13:]-13]
    after=conserve(before,raw_side(a,f),p.spec)
    # The original action message is exactly invariant; the reciprocal reason message also stays fixed.
    z[:,13:]+=after-before
    return z


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--device',choices=('cpu','cuda'),default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('images',type=Path,nargs='+');args=ap.parse_args()
    from PIL import Image
    from fate_oia.transforms import AspectRatioLetterboxTransform
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high');p=load(args.checkpoint,args.device)
    transform=AspectRatioLetterboxTransform(360,640,patch_size=8)
    for path in args.images:
        with Image.open(path) as im:rgb=transform(im.convert('RGB')).unsqueeze(0).to(args.device)
        prob=dec.sigmoid(logits(p,rgb))[0];bits=prob>=p.spec['tau']
        print(json.dumps(dict(image=path.name,probabilities=prob.tolist(),actions=bits[:4].tolist(),
                              reason_indices=np.flatnonzero(bits[4:]).tolist()),allow_nan=False))

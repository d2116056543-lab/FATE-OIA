"""Run a single CI33 Witness checkpoint on RGB stills without any experiment directories."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
import ci28_exchange as exchange
import ci28_demand as addon
import ci28_regfull as driver
import ci28_fcrd as source
import ci28_trunk as trunk
from ci33_query_probe import ID,build,check,predict
from ci33_trial import encode
from ci33_axis import read
from ci30_predicate import sigmoid


def load_model(head,encoder,device):
    ck=torch.load(head,weights_only=True,map_location='cpu')
    check(ck['identity']==ID and 2<=ck['epoch']<=12,'Not a CI33 witness head')
    h=hashlib.sha256()
    for k,v in sorted(ck['model'].items()):
        h.update(k.encode());h.update(str((v.shape,v.dtype)).encode())
        h.update(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    check(h.hexdigest()==ck['weights'],'Changed task weights')
    mod=SimpleNamespace(exchange=exchange,addon=addon,driver=driver,source=source)
    net=build(mod,ck).to(device);f=net['field'];spec=ck['spec']
    np.testing.assert_array_equal(f.prior.cpu().numpy(),spec['prior'])
    np.testing.assert_allclose((f.signs*torch.nn.functional.softplus(f.factor)).cpu().numpy(),spec['edges'],atol=1e-8,rtol=1e-6)
    return SimpleNamespace(mod=mod,net=net,backbone=trunk.RegSmall(encoder).to(device),spec=spec,
                           epoch=ck['epoch'],digest=ck['weights'])


@torch.no_grad()
def infer(p,rgb):
    raw=encode(p,rgb);z=predict(p.mod,p.net,raw,'live')[1]['z']
    original,mirror=z.cpu().numpy().astype(float).reshape(2,len(rgb),25)
    probs=sigmoid(read(original,mirror,p.spec));return probs,probs>=p.spec['tau']


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--head',type=Path,required=True);ap.add_argument('--encoder',type=Path,required=True)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('images',type=Path,nargs='+');args=ap.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from fate_oia.transforms import AspectRatioLetterboxTransform
    transform=AspectRatioLetterboxTransform(360,640,patch_size=8)
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    p=load_model(args.head,args.encoder,args.device)
    for path in args.images:
        with Image.open(path) as im:rgb=transform(im.convert('RGB')).unsqueeze(0).to(args.device)
        prob,bits=infer(p,rgb)
        print(json.dumps(dict(image=path.name,epoch=p.epoch,weights=p.digest,device=args.device,
                              order=['forward','stop','left','right'],actions=bits[0,:4].tolist(),
                              reason_indices=np.flatnonzero(bits[0,4:]).tolist(),probabilities=prob[0].tolist()),allow_nan=False))

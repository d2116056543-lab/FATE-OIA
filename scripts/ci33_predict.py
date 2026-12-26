"""CI33 longitudinal projection. One SplitRead checkpoint, no training data at inference."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from ci30_predicate import sigmoid
from ci33_axis import read
from ci30_audit import sha,require,FINAL

SPEC='82e36efa0559b171034b4a1ba5124ecd93a97825005907ffe0ba67b74e5926de'


def load_spec(path):
    require(sha(path)==SPEC,'Not the frozen 16082-image decoder')
    s=json.loads(path.read_bytes())
    require(s['parent']==FINAL and s['n']==16082,'Decoder identity')
    return s


def infer(mods,net,trunk,ck,rgb,spec):
    import torch
    from ci28_queryswap import view
    require(np.array_equal(ck['tau'],spec['tau']) and not trunk.training and not net.training,'Inference configuration')
    with torch.no_grad():
        native=view(mods,net,trunk,rgb)['z'].cpu().numpy()
        flip=view(mods,net,trunk,rgb.flip(-1))['z'].cpu().numpy()
    p=sigmoid(read(native,flip,spec));return p,p>=np.array(spec['tau'])


def main():
    import torch
    from PIL import Image
    from ci28_predict import load_model
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from fate_oia.transforms import AspectRatioLetterboxTransform
    ap=argparse.ArgumentParser()
    for name in ('head','encoder','decoder'):ap.add_argument('--'+name,required=True,type=Path)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('images',type=Path,nargs='+');a=ap.parse_args()
    torch.set_float32_matmul_precision('high')
    s=load_spec(a.decoder);model=load_model(a.head,a.encoder,a.device)
    transform=AspectRatioLetterboxTransform(360,640,patch_size=8)
    for path in a.images:
        with Image.open(path) as im:rgb=transform(im.convert('RGB')).unsqueeze(0).to(a.device)
        p,b=infer(*model,rgb,s)
        print(json.dumps(dict(image=path.name,order=['forward','stop','left','right'],action=p[0,:4].tolist(),
                  reasons=p[0,4:].tolist(),action_decision=b[0,:4].tolist(),reason_indices=np.flatnonzero(b[0,4:]).tolist())))


if __name__=='__main__':main()

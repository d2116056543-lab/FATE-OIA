"""Single-frame SplitRead inference, independent of labels and previous experiments."""
import argparse
import json
from pathlib import Path
import sys

import torch
from PIL import Image
from ci28_queryswap import build, infer


def load_model(head,encoder,device):
    folder=Path(__file__).resolve().parent
    names=dict(source='fcrd',addon='demand',exchange='exchange',reader='splitread',driver='regfull',
               full='full',trunk='trunk',bass='bass')
    return build({k:folder/('ci28_'+v+'.py') for k,v in names.items()},head,encoder,device)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--head',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('image',type=Path,nargs='+')
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from fate_oia.transforms import AspectRatioLetterboxTransform
    transform=AspectRatioLetterboxTransform(360,640,patch_size=8)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision('high')
    model=load_model(args.head,args.encoder,args.device)
    for path in args.image:
        with Image.open(path) as img:
            rgb=transform(img).unsqueeze(0).to(args.device)
        p,b=infer(*model,rgb)
        print(json.dumps(dict(image=path.name,epoch=12,order=['forward','stop','left','right'],
            action_probability=p[0,:4].tolist(),action=b[0,:4].tolist(),reason_probability=p[0,4:].tolist(),
            reason_indices=[i for i,on in enumerate(b[0,4:]) if on]),allow_nan=False))


if __name__=='__main__':
    main()

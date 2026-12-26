"""RGB-only inference using the original SplitRead head, backbone, edges and cuts."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from ci30_predicate import sigmoid, signed_readout


def infer(mods, model, backbone, ck, rgb, mode='signed'):
    import torch
    from ci28_queryswap import view
    with torch.no_grad():
        z = view(mods, model, backbone, rgb)['z'].cpu().numpy()
        flip = view(mods, model, backbone, rgb.flip(-1))['z'].cpu().numpy()
        field = model['field']
        w = (field.signs * torch.nn.functional.softplus(field.factor)).cpu().numpy()
        prior = field.prior.cpu().numpy()
    if mode == 'base':
        p = mods['full'].probabilities(z, flip[:, :4])
    else:
        p = sigmoid(signed_readout(z, flip, w, prior, mode=mode))
    return p, p >= np.asarray(ck['tau'])


def main():
    import torch
    from PIL import Image
    from ci28_predict import load_model
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fate_oia.transforms import AspectRatioLetterboxTransform
    parser = argparse.ArgumentParser()
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--mode', choices=['base','signed','mirror_only','no_a','no_r','native_reason'], default='signed')
    parser.add_argument('image', type=Path, nargs='+')
    a = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    model = load_model(a.head, a.encoder, a.device)
    transform = AspectRatioLetterboxTransform(360,640,patch_size=8)
    for path in a.image:
        with Image.open(path) as im:
            x = transform(im.convert('RGB')).unsqueeze(0).to(a.device)
        p, b = infer(*model, x, mode=a.mode)
        print(json.dumps(dict(image=path.name, mode=a.mode, epoch=12, action=p[0,:4].tolist(),
                              reason=p[0,4:].tolist(), action_decision=b[0,:4].tolist(),
                              reason_indices=np.flatnonzero(b[0,4:]).tolist()), allow_nan=False))


if __name__ == '__main__':
    main()

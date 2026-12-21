"""Use one decode for the official global view and physically aligned native/blur crops."""
from PIL import Image
import torch
import torch.nn.functional as F

from fate_oia.transforms import IMAGENET_MEAN, IMAGENET_STD, _to_tensor


def decode(ds,ids):
    # Keep original pixels only for this batch. The selector sees low, not native.
    low,images = [],[]
    for i in ids:
        with Image.open(ds.samples[i].image_path) as f:
            image = f.convert('RGB')
        if image.size!=(1280,720):
            raise ValueError('Expected 1280x720, refusing an unverified geometry')
        low.append(ds.transform(image))
        images.append(image)
    low = torch.stack(low)
    if low.shape[1:]!=(3,360,640):
        raise ValueError('Expected unpadded official 360x640 input')
    return low,images


def boxes(sites,height=144,width=160):
    if height%16 or width%16 or not 16<=height<=720 or not 16<=width<=1280:
        raise ValueError('Crops must align to the original patch grid')
    if sites.ndim!=2 or sites.dtype!=torch.int64 or ((sites<0)|(sites>=3600)).any():
        raise ValueError('Invalid 45x80 patch sites')
    x = ((sites%80)*16+8-width//2).clamp(0,1280-width)
    y = ((sites//80)*16+8-height//2).clamp(0,720-height)
    return torch.stack([x,y,x+width,y+height],-1)


def same_support(low,images,rect):
    if len(low)!=len(images) or len(images)!=len(rect) or rect.shape[-1]!=4 or rect.numel()==0:
        raise ValueError('Mismatched active requests')
    if rect.dtype!=torch.int64 or (rect%2).any():
        raise ValueError('Nonintegral match to low image')
    actual,blur = [],[]
    for tensor,image,requests in zip(low,images,rect.cpu().tolist()):
        for x,y,r,b in requests:
            if not 0<=x<r<=1280 or not 0<=y<b<=720:
                raise ValueError('Crop out of bounds')
            actual.append((_to_tensor(image.crop((x,y,r,b)))-IMAGENET_MEAN)/IMAGENET_STD)
            blur.append(tensor[:,y//2:b//2,x//2:r//2])
    fine = torch.stack(actual)
    coarse = F.interpolate(torch.stack(blur),size=fine.shape[-2:],mode='bilinear',align_corners=False)
    return fine,coarse


@torch.no_grad()
def local_field(dino,patches,chunk=12):
    # The official 360x640 wrapper has a fixed grid. Reuse exactly its 1-indexed blocks.
    if dino.training or dino.use_mock_dino or any(p.requires_grad for p in dino.parameters()):
        raise ValueError('Only the frozen primary DINO can encode crops')
    if patches.ndim!=4 or patches.size(1)!=3 or any(n%8 for n in patches.shape[-2:]):
        raise ValueError('Invalid native view')
    model = dino.backbone
    out = []
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for part in patches.split(chunk):
            x = model.prepare_tokens(part.cuda())
            layers = []
            for idx,block in enumerate(model.blocks,1):
                x = block(x)
                if idx in dino.selected_layers:
                    layers.append(model.norm(x)[:,1:].float())
                if idx==max(dino.selected_layers):
                    break
            out.append(torch.stack(layers,1))
    result = torch.cat(out)
    if result.shape[1:]!=(3,patches.size(2)*patches.size(3)//64,384) or not result.isfinite().all():
        raise RuntimeError('Bad local field')
    return result

"""Paired views of one frame, in the coordinate system of the 360x640 input."""
import torch
from torch.nn import functional as F


def boxes(device):
    i = torch.arange(12, device=device)
    x,y = 128*(i%4),108*(i//4)
    return torch.stack((x,y,x+256,y+144),1).float()


def grid(indices, height=184, width=320):
    rect = boxes(indices.device)[indices]
    x = (torch.arange(width,device=indices.device)+.5)/width
    y = (torch.arange(height,device=indices.device)+.5)/height
    uv = torch.stack(torch.meshgrid(y,x,indexing='ij')[::-1],-1)
    coords = rect[...,None,None,:2]+uv*rect.new_tensor([256.,144.])
    return coords/rect.new_tensor([320.,180.])-1.


def crop(images,indices):
    b,n = indices.shape
    g = grid(indices).reshape(b,n*184,320,2)
    return F.grid_sample(images,g,mode='bilinear',padding_mode='border',align_corners=False).view(
        b,3,n,184,320).transpose(1,2)


def check_geometry(h,w,device):
    def ramp(h,w):
        y,x = torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
        return torch.stack(((x+.5)/w,(y+.5)/h,x*0),0).float()[None]
    idx = torch.arange(12,device=device)[None]
    ref = (grid(idx)+1.)*.5
    err = []
    for a,b in [(h,w),(360,640)]:
        observed = crop(ramp(a,b),idx)[:,:,:2].permute(0,1,3,4,2)
        pixels = (observed-ref)*ref.new_tensor([b,a])
        err.append(float(pixels.abs().max()))
    if max(err)>=.5:
        raise ValueError(f'Pixel registration drift {err}')
    return err


def pixel_metrics(high,low):
    # Both tensors are unnormalized RGB, range 0..255. Count only per-view differences.
    idx = torch.arange(12,device=high.device)[None].expand(len(high),-1)
    a,b = crop(high,idx),crop(low,idx)
    def edge(x):
        return .5*(x.diff(dim=-1).abs().mean((2,3,4))+x.diff(dim=-2).abs().mean((2,3,4)))
    return torch.stack(((a-b).abs().mean((2,3,4)),edge(a-b),edge(a),edge(b)),2)

"""Complementary scene interventions. No label, reader update or test data in this module."""
import torch
import torch.nn.functional as F

from ci26_csr import gather_maps, pool
from ci26_factor_bank import GROUPS, TARGET
from ci26_native_read import local_field


def address(bias, margin):
    n = len(margin)
    if bias.shape != (n, 12, 9, 16) or margin.shape != (n, 25):
        raise ValueError('Expected six pairs of scene maps and 25 margins')
    directed = bias.reshape(n, 6, 2, 144)
    # Focus on the pole challenging the current decision without ignoring the other pole.
    a = margin[:, list(TARGET)]
    r = torch.stack([margin[:, 4+i:4+j].abs().amin(1) for i, j in GROUPS], 1)
    weights = torch.stack((-a, a), -1).clamp(-4, 4).softmax(-1)*.5 + .25
    saliency = (directed.softmax(-1)*weights[..., None]).sum(2)
    contrast = (saliency.amax(-1)-saliency.mean(-1)).clamp_min(0.)
    value = ((-a.abs()).exp()+(-r).exp())*(1+contrast)
    # A constant map can have max > mean after a floating-point reduction.
    valid = (saliency.amax(-1)-saliency.amin(-1)) > 1.e-7
    value = value.masked_fill(~valid, 0.)
    selected = value.argmax(1)
    # Equal area per group; smoothing inside the image, never resizing image pixels.
    top = saliency.topk(36, dim=-1).indices
    coarse = torch.zeros_like(saliency).scatter_(-1, top, 1.)
    masks = F.interpolate(coarse.view(n, 6, 9, 16), (45, 80), mode='bilinear', align_corners=False)
    masks = masks.masked_fill(~valid[:, :, None, None], 0.)
    flat = masks.flatten(2)
    overlap = flat @ flat.transpose(1, 2)
    norm = flat.square().sum(2).clamp_min(1.e-8)
    overlap = overlap / (norm[:, :, None]*norm[:, None, :]).sqrt()
    overlap.diagonal(dim1=1, dim2=2).fill_(2.)
    other = overlap.argmin(-1)
    return selected, masks, other, overlap.amin(-1), value


def intervention(full, local, background, blank):
    return (full-local)-(background-blank)


def query(raw, bias):
    n = len(raw)
    hints = F.interpolate(bias, (45, 80), mode='bilinear', align_corners=False).view(n, 6, 2, 3600)
    v = torch.einsum('bkpn,blnd->bkpld', hints.softmax(-1), raw)
    v = v-raw.mean(2)[:, None, None]
    q = F.normalize(v[:, :, 0]-v[:, :, 1]+.25*v.mean(2), dim=-1)
    return q, hints


def unpack(field, q, hints):
    poles = pool(field, q, hints)
    return poles[:, :, 0]-poles[:, :, 1]


@torch.no_grad()
def measure(s, images, reader, dino, blank_field, margin, src, projection, check=False):
    n = len(images)
    raw = s['raw'].float()
    bias = gather_maps(s, reader)
    selected, masks, other, overlap, value = address(bias, margin)
    q, hints = query(raw, bias)
    distance = torch.cdist(margin[:, :4].clamp(-5, 5), margin[:, :4].clamp(-5, 5))
    distance = distance.masked_fill(src[:, None] == src[None, :], torch.inf)
    if not torch.isfinite(distance.amin(1)).all():
        raise ValueError('No foreign source in this fold')
    donor = distance.argmin(1)
    full = unpack(raw, q, hints)
    blank = unpack(blank_field.expand(n, -1, -1, -1), q, hints)
    if check:
        torch.testing.assert_close(local_field(dino, images, 6), raw, atol=0, rtol=0)
    def read(x, subset=False, k=None):
        field = local_field(dino, x, 6)
        if subset:
            return unpack(field, q[:, k:k+1], hints[:, k:k+1])[:, 0]
        return unpack(field, q, hints)
    actual, shifted, isolated, outside, foreign = [], [], [], [], []
    for k in range(6):
        # The neutral image is the normalisation mean. A mismatched background
        # replaces only the outside and uses the recipient's support and query.
        mask = masks[:, k:k+1].repeat_interleave(8, 2).repeat_interleave(8, 3)
        loc, ctx = mask*images, (1-mask)*images
        alt = (1-mask)*images[donor]
        if check:
            torch.testing.assert_close(loc+ctx, images, atol=5.e-7, rtol=0.)
        vl, vc = read(loc), read(ctx)
        mixed, alt_ctx = read(loc+alt, True, k), read(alt, True, k)
        delta = intervention(full, vl, vc, blank)
        actual.append(delta[:, k])
        shifted.append(delta)
        isolated.append(vl[:, k]-blank[:, k])
        outside.append(vc[:, k]-blank[:, k])
        foreign.append(intervention(mixed, vl[:, k], alt_ctx, blank[:, k]))
    ix = torch.arange(n, device=raw.device)[:, None]
    j = torch.arange(6, device=raw.device)[None, :]
    diff = torch.stack(shifted, 1)
    arm = dict(live=torch.stack(actual, 1), wrong=diff[ix, other, j], donor=torch.stack(foreign, 1),
               local=torch.stack(isolated, 1), context=torch.stack(outside, 1), full=full-blank)
    torch.testing.assert_close(arm['live']+arm['local']+arm['context'], arm['full'], atol=2.e-5, rtol=1.e-5)
    torch.testing.assert_close(arm['live'], diff[ix, j, j], atol=0, rtol=0)
    # Only simultaneous, in-memory measurements enter the diagnostic; no field is saved.
    row = dict(chosen=selected, overlap=overlap, area=masks.mean((2, 3)), demand=value,
               m=margin, energy=arm['live'].square().mean((2, 3)).sqrt(), donor=donor)
    for k, data in arm.items():
        row['x_'+k] = (data @ projection).flatten(2)
    return row

import numpy as np
from PIL import Image
import torch
from ci26_native_read import boxes, same_support
from fate_oia.transforms import AspectRatioLetterboxTransform, IMAGENET_MEAN, IMAGENET_STD


def test_alignment():
    transform = AspectRatioLetterboxTransform(360,640)
    sites = torch.arange(3600).view(1,-1)
    rect = boxes(sites)
    cx,cy = sites%80*16+8,sites//80*16+8
    l,t,r,b = rect.unbind(-1)
    assert ((l<=cx)&(cx<r)&(t<=cy)&(cy<b)).all()
    assert ((r-l==160)&(b-t==144)).all() and (rect%2==0).all()
    selected = rect[:,[0,1792,3599]]
    img = Image.new('RGB',(1280,720),(51,68,91))
    x = transform(img)[None]
    hi,lo = same_support(x,[img],selected)
    torch.testing.assert_close(hi,lo,atol=1.e-6,rtol=0)
    pattern = (np.indices((720,1280)).sum(0)%2*255).astype('uint8')
    photo = Image.fromarray(pattern).convert('RGB')
    low = transform(photo)[None]
    hi,lo = same_support(low,[photo],selected)
    assert hi.shape==lo.shape==(3,3,144,160) and (hi-lo).abs().mean()>1
    for k,(l,t,r,b) in enumerate(selected[0].tolist()):
        expected = torch.from_numpy(pattern[t:b,l:r].copy()).float()/255.
        torch.testing.assert_close((hi[k]*IMAGENET_STD+IMAGENET_MEAN)[0],expected)
    try:
        same_support(low,[photo],selected+1)
        raise AssertionError('Odd boundaries accepted')
    except ValueError:
        pass
    print('PASS: all sites covered; border support; flat null and independent fine texture')


if __name__=='__main__':
    test_alignment()

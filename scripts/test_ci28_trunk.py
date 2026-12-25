"""CPU verification of official register weights, patch order and readout pairing."""
from pathlib import Path
import os
import torch
from torch.nn import functional as F

import ci28_trunk as t
import ci28_fcrd as ref
import ci28_demand as d
import ci28_exchange as ex


@torch.no_grad()
def explicit(x,layer):
    q,k,v=layer.attn.qkv(layer.norm1(x)).chunk(3,-1)
    q,k,v=[a.view(*x.shape[:2],6,64).transpose(1,2) for a in (q,k,v)]
    prob=(q@k.transpose(-2,-1)/8.).softmax(3)
    z=x+layer.attn.proj((prob@v).transpose(1,2).reshape_as(x))*layer.ls1.gamma
    return z+layer.mlp.fc2(F.gelu(layer.mlp.fc1(layer.norm2(z))))*layer.ls2.gamma


def main():
    path=Path(os.environ.get('DINO_REG_SMALL','../../neon27/dinov2_vits14_reg4_pretrain.pth'))
    torch.set_num_threads(4)
    torch.manual_seed(t.SEED)
    backbone=t.RegSmall(path)
    assert len(backbone.state_dict())==176 and all(not p.requires_grad for p in backbone.parameters())
    x=torch.randn(1,3,360,640)
    v=backbone.prepare(x,(9,16))
    assert torch.equal(v[:,1:5],backbone.register_tokens) and v.shape==(1,149,384)
    for i,b in enumerate(backbone.blocks):
        refv=explicit(v,b)
        v=b(v)
        torch.testing.assert_close(v,refv,atol=3.e-5,rtol=1.e-5)
    print('PASS: pinned public weights, 12 independent attention references; four nonspatial register tokens')
    outputs=[]
    def capture(module,inputs,res):
        outputs.append(backbone.norm(res)[:,5:].reshape(1,45,80,384))
    hooks=[backbone.blocks[i-1].register_forward_hook(capture) for i in (3,7,11,12)]
    views=backbone(x,ref)
    for hook in hooks:
        hook.remove()
    for name,ix in zip(t.ARMS,(2,3)):
        raw=views[name]
        assert raw.shape==(1,144,25,1152)
        expected=torch.cat([outputs[0],outputs[1],outputs[ix]],3)
        assert torch.equal(raw.reshape(1,9,16,5,5,1152).transpose(2,3).reshape_as(expected),expected)
    assert not torch.equal(*views.values())
    print('PASS: same RGB, exact 3,600-patch geometry and layer indices, final-depth contrast')
    spec=dict(priors=[.25]*25,counts=[1.]*16)
    heads,opt=t.build(d,ex,ref,None,spec,'cpu')
    assert all(torch.equal(a,b) for a,b in zip(heads['reg11'].parameters(),heads['reg12'].parameters()))
    fields={k:torch.cat([v,-v],0) for k,v in views.items()}
    y=torch.cat([torch.ones(1,25),torch.zeros(1,25)],0)
    _,diag=t.step(d,ex,heads,opt,fields,y,1)
    assert all((v>0).all() and torch.isfinite(v).all() for v in diag.values())
    assert all(p.grad is None for p in backbone.parameters())
    print('PASS: separate head optimization and frozen encoder')


if __name__=='__main__':
    main()

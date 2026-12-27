"""Single-epoch-12 checkpoint diagnostic: last FFN only, full population loss across microbatches."""
from types import SimpleNamespace
import torch
from torch.nn import functional as F
import ci33_psf as psf
from ci29_parent import check


@torch.no_grad()
def prefix(p, img):
    # Return only transient tensors needed to replay the final affine map. No disk cache.
    b = p.backbone
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=img.is_cuda):
        h = b.prepare(img); levels=[]
        for j,block in enumerate(b.blocks[:-1],1):
            h = block(h)
            if j in (3,7): levels.append(b.norm(h)[:,5:])
        last = b.blocks[-1]; n,t,_ = h.shape
        q,k,v = last.attn.qkv(last.norm1(h)).reshape(n,t,3,6,64).permute(2,0,3,1,4).unbind()
        a = F.scaled_dot_product_attention(q,k,v,dropout_p=0.).transpose(1,2).reshape_as(h)
        h = h+last.attn.proj(a)*last.ls1.gamma
        hidden = F.gelu(last.mlp.fc1(last.norm2(h)))
    return (*levels,h,hidden)


def tail(p, ctx, delta=None):
    low,mid,h,hidden=ctx; b=p.backbone; block=b.blocks[-1]; layer=block.mlp.fc2
    w=layer.weight if delta is None else layer.weight+delta
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=h.is_cuda,cache_enabled=False):
        x=h+F.linear(hidden,w,layer.bias)*block.ls2.gamma
        last=b.norm(x)[:,5:]
    return p.mod.source.reducer(torch.stack((low,mid,last),dim=1)).float()


def compact(p, raw):
    field,local,aux,z,_=psf.old.predict(p.mod,p.net,raw,'paired')
    return (field['z'],field['energy'],local['z'],local['energy'],aux['disc'],aux['h'],aux['c'],z)


def join(records):
    return tuple(torch.cat([v for side in zip(*(x.chunk(2) for x in ts)) for v in side]) for ts in zip(*records))


def parts(p,record,y,g):
    fz,fe,lz,le,disc,h,c,z=record
    field=dict(z=fz,energy=fe);local=dict(z=lz,energy=le);aux=dict(disc=disc,h=h,c=c)
    total,r,_,pair,rebuilt=psf.output_losses(p,p.net,field,local,aux,z,y,g)
    torch.testing.assert_close(pair,rebuilt,rtol=2.e-6,atol=1.e-6)
    return total,r


def adjoints(p, records, y, g, objective):
    # Differentiate once over the entire batch, including cross-view/cross-prefix pairs.
    leaves=[tuple(v.detach().requires_grad_() for v in row) for row in records]
    scores=join(leaves);total,r=parts(p,scores,y,g);targets=objective(total,r)
    flat=[v for row in leaves for v in row];by_block=[[] for _ in records]
    for j,t in enumerate(targets):
        grad=torch.autograd.grad(t,flat,retain_graph=j+1<len(targets),allow_unused=True)
        for b,chunk in enumerate(leaves):
            by_block[b].append(tuple(grad[b*len(chunk):(b+1)*len(chunk)]))
    return by_block,torch.stack(targets).detach()


def backward(p, contexts, records, y, g, objective, verify=False):
    weights,values=adjoints(p,records,y,g,objective)
    w=p.backbone.blocks[-1].mlp.fc2.weight;grad=w.new_zeros(len(values),*w.shape)
    delta=torch.zeros_like(w,requires_grad=True)
    for ctx,reference,seeds in zip(contexts,records,weights):
        out=compact(p,tail(p,ctx,delta))
        if verify:
            check(all(torch.equal(v,q) for v,q in zip(out,reference)),'Microbatch forward drift')
        for j,coeff in enumerate(seeds):
            links=[(v,d) for v,d in zip(out,coeff) if d is not None and v.requires_grad]
            a,d=zip(*links)
            grad[j].add_(torch.autograd.grad(a,delta,d,retain_graph=j+1<len(seeds))[0])
        del out,links,a,d
    check(torch.isfinite(grad).all() and (grad.flatten(1).norm(dim=-1)>0).all(),'Disconnected tail')
    return grad,values


def self_check():
    import ci28_trunk as backbone
    import ci28_demand as addon
    import ci28_exchange as exchange
    import ci28_fcrd as source
    from torch import nn
    torch.manual_seed(339132);torch.set_num_threads(2)
    b=nn.Module();b.blocks=nn.ModuleList(backbone.Block() for _ in range(12));b.norm=nn.LayerNorm(384)
    b.prepare=lambda x:x;b.eval().requires_grad_(False)
    f=addon.Field(exchange.Field(torch.full((25,),.25),torch.ones(16)/16,source.polarities()))
    net=nn.ModuleDict({'field':f,'detail':psf.old.Witness()}).eval().requires_grad_(False)
    noise=torch.randn(1,3,3600,384)*.008
    def reduce(x):return source.reducer(x.repeat(1,1,450,1)+noise)
    p=SimpleNamespace(net=net,backbone=b,mod=SimpleNamespace(addon=addon,exchange=exchange,source=SimpleNamespace(reducer=reduce)))
    x=torch.randn(8,13,384);y=(torch.rand(4,25)>.65).float();y=torch.cat((y,y[:,psf.dual.FLIP]));g=torch.arange(4).repeat(2)
    order=[[0,1,4,5],[2,3,6,7]];ctx=[prefix(p,x[ix]) for ix in order]
    with torch.no_grad():recs=[compact(p,tail(p,c)) for c in ctx]
    def targets(total,r):return total-r.sum(),r[:15].sum(),r[15:].sum(),psf.roles(r,True)[1]
    actual,values=backward(p,ctx,recs,y,g,targets,True)
    delta=torch.zeros_like(b.blocks[-1].mlp.fc2.weight,requires_grad=True)
    # Independent direct differentiation through unsplit loss; same microbatch GEMM kernels.
    raw=join([(tail(p,c,delta),) for c in ctx])[0]
    total,r,*_=psf.losses(p,net,raw,y,g);wanted=targets(total,r)
    truth=torch.stack([torch.autograd.grad(v,delta,retain_graph=i<3)[0] for i,v in enumerate(wanted)])
    torch.testing.assert_close(values,torch.stack(wanted),rtol=1.e-5,atol=2.e-6)
    torch.testing.assert_close(actual,truth,rtol=1.e-4,atol=5.e-6)
    print('BATCH_VJP_OK', float((values-torch.stack(wanted)).abs().max()),float((actual-truth).abs().max()))


if __name__=='__main__': self_check()

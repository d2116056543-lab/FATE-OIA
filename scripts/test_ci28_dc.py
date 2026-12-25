"""No accuracy claims: verify annotation routing and gradients before running RGB trials."""
from itertools import product
from pathlib import Path
import torch
import ci28_dc as dc
import ci28_fork as f
import ci28_fcrd as ref
import ci28_demand as d
import ci28_exchange as ex
import ci28_dhr as driver


def test():
    torch.set_num_threads(3)
    torch.manual_seed(282113)
    y = torch.zeros(8,25)
    for i,(dy,t,b) in enumerate(product([0,1],repeat=3)):
        y[i,2:4] = dy
        y[i,13] = y[i,18] = t
        y[i,21] = y[i,22] = b
        pos,neg = dc.labels(y[i:i+1])
        assert pos[0].int().tolist()==[[dy*t,dy*(1-t)*(1-b),(1-dy)*(1-t)*b]]*2
        assert neg[0].int().tolist()==[[(1-dy)*(1-t),(1-dy)*(1-t)*(1-b),dy*(1-t)*(1-b)]]*2
    y[::2,0] = y[1::2,1] = 1.
    for j in range(12):
        a = torch.zeros(1,25)
        a[0,13+j] = 1.
        a[0,2:4] = float(j<6)
        pos,neg = dc.labels(a)
        assert pos[0,(j//3)%2,0 if j<6 else 2]
        assert not pos[0,1-(j//3)%2,0 if j<6 else 2]
    q = (torch.randn(256,2,3,dtype=torch.double)*3).requires_grad_()
    t,g,h = q.unbind(-1)
    first = (t-torch.log(t.new_tensor(2.))).sigmoid()
    direct = 1.-(1.-first)*(1.-g.sigmoid()*(-h).sigmoid())
    assert torch.allclose(dc.combine(q,True).sigmoid(),direct,rtol=0,atol=1.e-14)
    grad, = torch.autograd.grad(dc.combine(q,True).sum(),q)
    assert (grad[:,:,:2]>0).all() and (grad[:,:,2]<0).all()
    assert dc.combine(torch.zeros_like(q),True).abs().max()<1.e-14
    ext = torch.tensor(list(product([-1000.,1000.],repeat=3)),requires_grad=True)
    z = dc.combine(ext,True)
    assert torch.isfinite(z).all() and torch.isfinite(torch.autograd.grad(z.sum(),ext)[0]).all()
    print('PASS: every label position, masks, exact noisy OR-AND, neutral offset, gradients and extreme logits')
    spec = dict(counts=[1.]*16,priors=[.25]*25)
    args = d,ex,ref,Path(ex.__file__),spec,'cpu'
    torch.manual_seed(f.SEED)
    head,nets,opt = dc.build(*args,y)
    torch.manual_seed(f.SEED)
    head0,nets0,opt0 = driver.build(*args)
    def same(left,right):
        return all(torch.equal(v,right.state_dict()[k]) for k,v in left.state_dict().items())
    assert all(same(v,nets['linear']) for v in nets.values())
    for i in [1,390,779]:
        raw = torch.randn(4,144,25,1152)
        batch = y[[0,2,4,6]]
        _,paths,_ = dc.step(f,d,ex,head,nets,opt,raw,batch,i,True)
        driver.step(f,d,ex,head0,nets0,opt0,raw,batch,i,False)
        assert same(head,head0)
        assert all(same(nets[k],nets[j])==(i<=389) for index,k in enumerate(dc.ARMS) for j in dc.ARMS[:index])
    out = dc.observe(f,d,head,nets,raw,None,True)
    assert all(torch.isfinite(v).all() for v in out.values())
    assert not nets['linear'].private.any() and nets['dc'].private.any()
    assert all((out[k+'_off']!=out[k]).any() for k in dc.ARMS)
    print('PASS: four distinct equal-size heads, paired historical baseline, detached reasons, live pathways',
          sum(p.numel() for p in nets['dc'].parameters()),paths['dc'])


if __name__=='__main__':
    test()

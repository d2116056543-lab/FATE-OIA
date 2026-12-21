import torch
from types import SimpleNamespace
from ci26_dmrf import Field, RidgeMap, detail_at, loss, shift, split_cells
from ci26_factor_bank import TARGET
from fate_oia.engine.ci26_deploy import deploy


def test_field():
    torch.manual_seed(858)
    n = 5
    ids = torch.arange(144)
    reader = SimpleNamespace(center=(ids//16*5+2)*80+ids%16*5+2,offset=torch.tensor([0,-1,1,-80,80]))
    dep = dict(mean=torch.randn(4),scale=torch.rand(4)+.5,coef=torch.randn(16,4),
               inter=torch.randn(16),bits=((torch.arange(16)[:,None]>>torch.arange(4))&1).double())
    raw = torch.randn(n,3,3600,12)
    s = dict(original=torch.randn(n,25),flip=torch.randn(n,4),raw=raw)
    s['p0'] = deploy(s['original'],s['flip'],dep)
    outer = split_cells(raw,reader.center,reader.offset)
    copy = raw.clone()
    copy[:,:,reader.center[:,None]+reader.offset] += 1.
    assert torch.equal(outer,split_cells(copy,reader.center,reader.offset))
    assert not torch.allclose(detail_at(copy,reader.center[None,:,None].expand(n,-1,-1),reader.offset),
                              detail_at(raw,reader.center[None,:,None].expand(n,-1,-1),reader.offset))
    mu = torch.randn_like(outer)*.2
    hint = torch.randn(n,6,2,144)
    att = torch.rand(n,144)
    salts = torch.arange(n)
    bank = Field(12,8)
    args = (s,dep,reader,outer,mu,att,hint,salts,(salts[:,None]+1).expand(n,6)%n)
    live,cells,pre = bank(*args)
    fixed,_,_ = bank(*args,ste=False)
    direct,eval_cells,_ = bank.eval()(*args)
    assert torch.equal(cells,eval_cells) and (cells[:,:,0]!=cells[:,:,1]).all()
    torch.testing.assert_close(live['live'],fixed['live'],rtol=0,atol=0)
    torch.testing.assert_close(direct['live'],live['live'],rtol=0,atol=0)
    assert not live['sham'].requires_grad and not live['donor'].requires_grad
    y = torch.randint(0,2,(n,25)).float()
    z = torch.logit(s['p0']).float()
    a,b = loss(live,y,z,z)
    for j in range(2):
        grad = torch.autograd.grad(a[j]+b[j],(bank.query,bank.proj,bank.mix),retain_graph=True)
        assert all(torch.isfinite(v).all() and v.norm()>0 for v in grad)
    assert torch.autograd.grad(fixed['live'].sum(),bank.query,allow_unused=True)[0] is None
    d = torch.randn(n,6)*.03
    result = shift(s,dep,d)
    for k,j in enumerate(TARGET):
        v = s['original'].clone()
        v[:,j] += d[:,k]
        p = deploy(v,s['flip'],dep)[:,j]
        torch.testing.assert_close(result[:,k],(torch.logit(p)-torch.logit(s['p0'][:,j])).float(),atol=2.e-6,rtol=0)
    torch.testing.assert_close(bank.heads(torch.zeros(n,6,8),s,dep),torch.zeros(n,27),rtol=0,atol=1.e-6)
    x = torch.randn(80,7)
    t = torch.randn(80,4,5)+x[:,0,None,None]
    r1,r2 = RidgeMap(),RidgeMap()
    r1.add(x,t)
    r2.add(x[:30],t[:30])
    r2.add(x[30:],t[30:])
    r1.solve()
    r2.solve()
    torch.testing.assert_close(r1.predict(x),r2.predict(x),atol=2.e-6,rtol=1.e-5)
    print('PASS: shell isolation, hard read equivalence, action/reason query gradients, deployment, ridge')


if __name__=='__main__':
    test_field()

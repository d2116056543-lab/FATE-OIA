"""Independent checks of spatial layout, fold isolation and numerical solver."""
import numpy as np
import torch
import ci28_confprobe as c


def test_probe():
    torch.set_num_threads(3)
    torch.manual_seed(401)
    pos=torch.arange(144).reshape(9,16).float()
    expected=torch.stack([pos[i:i+3,j:j+4].mean() for i in (0,3,6) for j in (0,4,8,12)])
    assert torch.equal(c.zones(pos.reshape(1,144,1))[0,:,0],expected)
    raw=torch.randn(120,12,48)
    moments=c.Moments(48,'cpu')
    for part in raw.split(17):
        moments.add(part)
    (mu,basis),rec=moments.solve()
    assert rec['n']==1440 and torch.allclose(mu,raw.double().mean((0,1)))
    u=(raw.double()-mu)@basis
    assert torch.allclose(u.flatten(0,1).T@u.flatten(0,1)/1440,torch.eye(8,dtype=torch.double),atol=1.e-9)
    table=c.address_tables('cpu')
    plain=torch.arange(12).expand(len(raw),-1)
    items=c.design(raw,(mu,basis),table,plain)
    assert [v.shape[1] for v in items]==c.DESIGN['dims']
    assert torch.equal(items[2],items[3]) and torch.equal(items[4],items[5])
    perm=torch.rand(len(raw),12).argsort(1)
    data=c.design(raw,(mu,basis),table,perm)
    assert all(torch.equal(t[:,:96],data[0]) for t in data)
    assert all(torch.equal(items[i],data[i])==(i not in (3,5)) for i in range(6))
    assert torch.equal(data[4][:,96:104],data[0][:,:8]*data[0][:,8:16])
    assert torch.equal(data[1][:,96],data[0][:,0].square())
    x=data[1]; y=torch.randint(0,2,(len(x),4)).double(); z=torch.randn(len(x),4).double()
    fold=torch.arange(len(x))%5==0
    solver=c.Normal(528,'cpu')
    for ix in torch.arange(len(x)).split(13):
        solver.add(x[ix],*c.masks(z[ix],y[ix],fold[ix]))
    beta,info=solver.finish()
    for j in range(4):
        p=z[:,j].sigmoid()
        for part,ids in enumerate((~fold,fold)):
            t=x[ids]; h=(p*(1-p))[ids]
            assert torch.allclose(t.T@(h[:,None]*t),solver.xx[part,j],atol=1.e-10)
            assert torch.allclose(t.T@(y[ids,j]-p[ids]),solver.xy[part,:,j],atol=1.e-10)
        mat=x.T@((p*(1-p))[:,None]*x)
        b=np.linalg.solve(mat.numpy()+np.eye(528)*info['ridge']*mat.diag().mean().item(),(x.T@(y[:,j]-p)).numpy())
        np.testing.assert_allclose(beta[:,j].numpy(),b,atol=1.e-9,rtol=1.e-9)
    print('PASS: 12 spatial pools, whitened fit PCA, matched/complete interactions, controlled permutation,',
          'disjoint-fold sufficient statistics and four direct Newton solutions')


if __name__=='__main__':
    test_probe()

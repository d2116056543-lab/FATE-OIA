"""Reference attention, kernel regression, and source-wise split isolation."""
import numpy as np
import torch
import ci28_scout as s
import ci28_demand as d
import ci28_exchange as ex
import ci28_fcrd as ref


def main():
    torch.set_num_threads(3)
    torch.manual_seed(282113)
    head=d.build(ex,None,torch.ones(25)*.25,torch.ones(16)/16,ref.polarities())['open']['field']
    with torch.no_grad():
        for batch in (1,3,5):
            raw=torch.randn(batch,144,25,1152)
            q,feats=s.measure(d,head,raw)
            assert torch.equal(q['z'],head(raw)['z']) and q['top'].shape==(batch,8)
            assert all(torch.isfinite(t).all() for t in (*q.values(),*feats))
    print('PASS: exact original energy and per-token attention, including incomplete batches')
    rng=np.random.default_rng(1)
    x=rng.normal(size=(50,19))
    g=np.arange(50)%25
    y=rng.integers(0,2,(50,4))
    f=(x,x[:,:11],x[:,2:])
    v=s.probes(f,g,y)
    i,j=np.flatnonzero(g%5!=2),np.flatnonzero(g%5==2)
    centered=x[i]-x[i].mean(0)
    gram=centered.T@centered
    primal=np.linalg.solve(gram+.1*np.eye(len(gram))*gram.trace()/len(i),centered.T@(y[i]-y[i].mean(0)))
    expected=(x[j]-x[i].mean(0))@primal+y[i].mean(0)
    np.testing.assert_allclose(expected,v['probe'][j,0],rtol=0,atol=2.e-13)
    y[j]=1-y[j]
    q=s.probes(f,g,y)
    assert np.array_equal(v['probe'][j],q['probe'][j])
    print('PASS: primal and dual ridge match, held-source labels cannot alter their predictions')


if __name__=='__main__':
    main()

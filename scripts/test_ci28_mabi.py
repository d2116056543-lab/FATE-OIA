"""CPU path and intervention tests; these are not estimates of task accuracy."""
from pathlib import Path
import torch
import ci28_mabi as m
import ci28_fork as f
import ci28_demand as d
import ci28_fcrd as ref
import ci28_exchange as ex


def test():
    torch.set_num_threads(4)
    torch.manual_seed(m.SEED)
    grid=torch.arange(3600).view(1,45,80,1)
    def cells(x):
        return x.view(1,9,5,16,5,1).transpose(2,3).reshape(1,144,25,1)
    assert torch.equal(m.register(cells(grid.flip(2))),cells(grid))
    ids=torch.arange(30).repeat_interleave(1)//3
    inputs=ids[:,None,None,None].expand(-1,144,1,1).clone()
    swapped,n=m.contaminate(inputs,ids,390)
    counts=(inputs!=swapped).sum((1,2,3))
    assert 0<n<30 and (counts==18).sum()==n and counts.sum()==18*n
    assert torch.equal(m.contaminate(inputs,ids,390)[0],swapped)
    print('PASS: pixel-index registration, two-level flip and 3x6 cross-source replacement')
    spec=dict(counts=[1.]*16,priors=[.25]*25)
    head,nets,opt=m.build(d,ex,ref,Path(ex.__file__),spec,'cpu')
    p=[sum(q.numel() for q in v.parameters()) for v in nets.values()]
    assert len(set(p))==1
    print('Arm parameters',p)
    b=3
    g=torch.arange(b)
    a=torch.randn(b,144,25,1152)
    z=torch.randn_like(a)
    y=torch.randint(2,(b,25)).float()
    y[0]=0.
    y[1]=1.
    for t in (1,390,391,779):
        diag,paths,lr,count=m.step(f,d,ex,head,nets,opt,a,z,g,y,t,True)
        assert all(v.isfinite().all() for v in diag.values())
        if t==1:
            assert all(v[1:6]==[0.]*5 for v in paths.values())
        if t==390:
            assert all(v[1]>0 and v[2:6]==[0.]*4 for v in paths.values())
        if t>=391:
            assert all(min(v)>0 for v in paths.values())
    print('PASS: same warmup; nonzero gain, then all gate, product, signed, alignment and query paths')
    static={k:torch.zeros(3,1,3600,1,dtype=torch.float64) for k in ('mabi','swap')}
    m.observe(d,head,nets,a,z,g,'seen',static)
    static={k:v/b for k,v in static.items()}
    rows=m.observe(d,head,nets,a,z,g,'outer',static)
    assert torch.equal(rows['base'],head(a)['z'])
    assert torch.equal(rows['tta'],.75*rows['base'][:,:4]+.25*rows['mirror'][:,[0,1,3,2]])
    for k in static:
        for mode in ('off','static','donor','misaligned','no_product','identity'):
            assert (rows[k]-rows[k+'_'+mode]).abs().max()>0,mode
            assert rows[k+'_'+mode+'_tv'].max()>0
    print('PASS: reason ownership, zero gate reverts exactly, six interventions change content/attentions')


if __name__=='__main__':
    test()

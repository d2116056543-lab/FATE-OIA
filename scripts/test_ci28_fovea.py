"""CPU tests for same-field controls, gradients and first-read semantics."""
import itertools
import torch
import ci28_fovea as f
import ci28_views as views
import ci28_exchange as ex
import ci28_demand as d
import ci28_fcrd as ref
import ci28_trace as trace


def test():
    torch.manual_seed(283009)
    torch.set_num_threads(2)
    err=views.check_geometry(720,1280,'cpu')
    geo,support=f.spatial(views,'cpu')
    assert geo.shape==(12,920,6) and support.shape==(12,144) and support.max()<1.0001
    low=torch.randn(2,3,360,640)
    assert not views.pixel_metrics(low,low)[:,:,:2].any()
    print('PASS: coordinate registration and 12 paired fields',err)
    prior=torch.linspace(.01,.75,25)
    arm=f.Twin(ref.polarities(),prior)
    arm.out.weight.data.normal_()
    b=4
    ids=torch.tensor([[0,1],[2,5],[6,10],[4,8]])
    inp=torch.randn(8,920,1152)
    ctx=torch.randn(b,12,1152)
    z=torch.randn(b,25)
    feat=f.read(arm,inp,torch.ones(8),ctx,geo,ids)
    out=arm(z,feat.mean(1))
    off=f.read(arm,inp,torch.zeros(8),ctx,geo,ids)
    flat=f.read(arm,inp[:,:1].expand(-1,920,-1),torch.ones(8),ctx,geo,ids)
    assert torch.equal(arm(z,off.mean(1)),z) and torch.equal(arm(z,flat.mean(1)),z)
    assert not torch.equal(feat,f.read(arm,inp,torch.ones(8),ctx.roll(1,0),geo,ids))
    ag,rg=torch.autograd.grad(out[:,:4].sum(),[arm.act.weight,arm.exp.weight],retain_graph=True)
    assert ag.norm()>0 and rg.norm()==0
    f.risk(out,torch.rand_like(out)).mean().backward()
    assert arm.exp.weight.grad.norm()>0 and arm.out.weight.grad.norm()>0
    print('PASS: context conditions content, no flat shortcut, action/reason gradient firewall')
    v=torch.randn(b,12,29)
    mass=torch.rand(b,25,12)
    full=f.shortlist(arm,z,mass,v)
    rows=torch.arange(b)
    i,j=full['first'],full['second']
    assert (i!=j).all() and (i!=full['pre']).all()
    unseen=torch.zeros_like(v)
    unseen[rows,i]=v[rows,i]
    assert torch.equal(j,f.shortlist(arm,z,mass,unseen)['second'])
    both=torch.tensor(list(itertools.combinations(range(12),2)))
    all_z=arm(z[:,None],v[:,both].mean(2))
    for t in range(66):
        torch.testing.assert_close(all_z[:,t],arm(z,v[:,both[t]].mean(1)),atol=2.e-6,rtol=1.e-5)
    assert torch.equal(arm(z,torch.zeros_like(v[:,0])),z)
    print('PASS: sequential addresses ignore future pixels; 66 paired logits reproduce separate calls')
    x=torch.randn(4,144,25,1152)
    g=torch.arange(4)
    net=d.build(ex,None,prior,torch.ones(16)/16,ref.polarities())
    orig=d.view(ex,net,x,g)
    record=trace.measure(d,ex,net['live'],x,g)
    shared=set(record)&set(orig)
    assert len(shared)==8 and all(torch.equal(orig[k],record[k]) for k in shared)
    assert all(q.isfinite().all() for q in record.values())
    huge=torch.tensor([[[1.e8],[1.],[2.],[1.]]])
    stable=d.Local.replaced_sum(huge,torch.ones_like(huge))
    assert stable[0,0,0]==5 and (huge.sum(1)-huge[:,0]+1).item()!=5
    print('PASS: eight trace outputs exact; cancellation regression')


if __name__=='__main__':
    test()

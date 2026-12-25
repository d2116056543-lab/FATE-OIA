"""Local unit tests: the activation, information and optimization controls are distinct."""
import torch
import ci28_anchor as a
import ci28_fcrd as ref
import ci28_exchange as ex
import ci28_demand as d


def identical(x,y):
    return all(torch.equal(v,y.state_dict()[k]) for k,v in x.state_dict().items())


def main():
    torch.set_num_threads(3)
    torch.manual_seed(a.SEED)
    spec=dict(priors=[.3]*25,counts=list(range(1,17)))
    nets,opt,weights=a.build(d,ex,ref,None,spec,'cpu')
    print('Parameter counts',{k:sum(p.numel() for p in m.parameters()) for k,m in nets.items()})
    raw=torch.randn(4,144,25,1152)
    y=torch.randint(0,2,(4,25)).float()
    y[0,:4],y[1,:4]=0.,1.
    g=torch.tensor([1,1,2,3])
    assert weights.min()==1. and weights.max()>1.
    for t in (1,389,390,779):
        rep=a.step(d,ex,nets,opt,weights,raw,y,t,True)
        assert (t<=389)==identical(nets['dynamic'],nets['static'])
        if t<=389:
            assert identical(nets['unary'],nets['balanced'])
        if t==779:
            assert not identical(nets['unary'],nets['balanced'])
        assert rep['static'][-2]==0 and (rep['dynamic'][-2]>0)==(t>389)
    print('PASS: first-epoch equality, arm divergence, independent task gradients, base unchanged by new losses')
    c,s=a.observe(d,ref,nets,raw,g,'cal',None,0)
    x,_=a.observe(d,ref,nets,raw,g,'outer',(s/4.).float()[None],0)
    assert all(torch.isfinite(v).all() for v in x.values())
    assert all(torch.equal(x[k],v) for k,v in c.items()) and (x['donor_group']!=g).all()
    for k in ('donor','mean','off','no_query','no_delta','scramble','no_link','no_veto','dynamic_solo'):
        assert not torch.equal(x[k],x['dynamic']),k
    assert (x['null']>0).all() and (x['null']<1).all() and (x['signed_abs']>=0).all()
    assert torch.allclose(x['basis_mass'].sum(1),torch.ones(4))
    print('PASS: same predictions before interventions, matched cross-source donor, null and signed scores')
    with torch.no_grad():
        net=nets['dynamic']
        parts=net.prepare(raw.flatten(1,2),nets['base'].geo)
        static=net.contrast(parts,0.)
        foreign=net.contrast(parts,0.,parts[3].roll(1,0))
        assert all(torch.equal(x,z) for x,z in zip(static,foreign))
        for k in ('static','dynamic'):
            assert sum(p.numel() for p in nets[k].parameters())==sum(p.numel() for p in net.parameters())
        live=net.contrast(parts,1.)
        head=nets['base']
        vis,pair,_,veto=live
        before=a.predict(d,head,net,vis,pair,x['base'][:,4:])
        after=a.predict(d,head,net,vis+veto,pair,x['base'][:,4:])
        torch.testing.assert_close(x['no_veto'],after['z'][:,:4])
        torch.testing.assert_close(x['dynamic'],before['z'][:,:4])
        torch.testing.assert_close(after['energy']-before['energy'],veto@head.states.T,
                                   atol=3.e-6,rtol=1.e-5)
        order=torch.randperm(3600)
        moved=net.prepare(raw.flatten(1,2)[:,order],nets['base'].geo[order])
        alt=net.contrast(moved,1.)
        torch.testing.assert_close(live[0],alt[0],atol=2.e-5,rtol=1.e-5)
        torch.testing.assert_close(live[1],alt[1],atol=2.e-5,rtol=1.e-5)
    print('PASS: donor-invariant static control, paired geometry permutation and equal capacity')


if __name__=='__main__':
    main()

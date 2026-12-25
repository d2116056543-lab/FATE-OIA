"""No disk features or GPU. Exercise geometry, pathway isolation and one paired update per phase."""
import copy
import torch

import ci28_field as f
import ci28_exchange as ex
import ci28_fcrd as ref
import ci28_demand as d


def test():
    torch.set_num_threads(3)
    torch.manual_seed(282113)
    sample=torch.randn(4,3,3600,384)
    raw=ref.reducer(sample)
    torch.testing.assert_close(f.grid(raw),sample.transpose(1,2).reshape(4,45,80,1152),atol=0,rtol=0)
    x=f.prepare(raw)
    del sample,raw
    seed=123
    group=torch.tensor([0,0,1,3])
    ids,alpha,perm=f.random_plan(x,group,seed)
    assert (group[ids]!=group).all()
    plain=f.perturb(x,None,None,torch.full((768,),.25))
    mix=f.perturb(x,ids,torch.ones(4)*.35,torch.full((768,),.25))
    assert (mix[...,:384]-plain[...,:384]).abs().mean()>1e-5
    assert torch.equal(mix[...,384:],plain[...,384:]) and torch.equal(mix[...,768:],x[...,768:])
    f0=x[...,:192].contiguous()
    torch.testing.assert_close(f.scramble(f.scramble(f0,perm),perm.argsort(1)),f0,rtol=0,atol=0)
    print('PASS: grid layout, reversible intervention, style survives only on layer 3')
    model=f.Field(torch.linspace(.01,.7,25),torch.ones(16)/16,ref.polarities())
    nets=torch.nn.ModuleDict({k:copy.deepcopy(model) for k in f.ARMS})
    opt=torch.optim.AdamW(nets.parameters(),lr=.00075,weight_decay=.03)
    y=torch.randint(2,(4,25)).float()
    y[:,1]=torch.tensor([1.,0.,1.,0.])
    y[:,10]=0.
    ctx=f.negatives(x,y,group)
    assert not ctx[0][0,1].any() and not ctx[-1][:,10].any()
    means=[]
    for step in (1,389,584):
        lr,scale,diag,valid=f.batch_step(ex,d,nets,opt,x,y,group,seed,step,389,True)
        same=all(torch.equal(a,b) for a,b in zip(nets['area'].parameters(),nets['transfer'].parameters()))
        assert same==(scale==0.) and (valid>=0).all() and valid[1]==2 and valid[10]==0
        assert not torch.equal(nets['area'].blocks[0].gamma,nets['flat'].blocks[0].gamma)
        means.append(diag['transfer'].tolist())
    assert all(v>0 for v in means[-1][1:4])
    print('PASS: same-start and warm-up, marginal probabilities, no action grad through reason classifier, real transfer',means[-1])
    net=nets['transfer']
    with torch.no_grad():
        h=net.encode(net.project(x,'transfer',1.),True)
        z=net.readout(ex,h)
        assert f.check_marginal(z,net.states)['explicit_error']<2.e-6
        broken=dict(z=z['z'].clone(),energy=z['energy'])
        broken['z'][0,0]+=.1
        try:
            f.check_marginal(broken,net.states)
        except ValueError as err:
            assert 'Bad action marginal' in str(err)
        else:
            raise AssertionError('Changed logit passed')
        assert z['z'].shape==(4,25) and (z['na']>0).all() and (z['na']<1).all()
        assert (z['z'][:,:4]-z['no_link']).abs().max()>0
        for heads in (net.a,net.r):
            m=heads.temp.sigmoid()*7.5+.5
            assert (m>=.5).all() and (m<=8.).all()
        assert all(b.kernel.grad.norm()>0 for b in net.blocks)
        assert net.style.grad.norm()>0
        print('PASS: geometry kernels, bounded unit-vector similarities, style and mediated effects; params',sum(p.numel() for p in net.parameters()))


if __name__=='__main__':
    test()

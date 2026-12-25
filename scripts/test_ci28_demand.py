"""CPU contracts for the calibrated reader, its gradient controls, and swap audit."""
import argparse
import importlib.util
from pathlib import Path

import torch


def load(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test(source,exchange,driver,addon,swap,mechanism):
    torch.manual_seed(2512)
    torch.set_num_threads(2)
    ref,ex,cr,d,sw,mech=map(load,(source,exchange,driver,addon,swap,mechanism))
    prior=torch.linspace(.02,.65,25)
    freq=torch.ones(16)/16
    raw=torch.randn(3,144,25,1152)
    y=torch.randint(0,2,(3,25)).float()
    net=cr.build(ex,exchange,prior,freq,ref.polarities())
    cr.check_paths(ex,net,raw,y)
    print('PASS: 2x2 forward identity and independent gradients')
    one=net['joint']
    z,diag=mech.grad_stats(ex,one,raw,y)
    act,den=mech.read_stats(ex,one,raw,y,1)
    assert diag['z_grad'].shape==(3,21) and den['support'].shape==(3,29,3)
    print('PASS: gradient factorization, normalized attention, read mass')
    with torch.no_grad():
        vals=sw.probe(ex,one,raw,y,[10,20,30])
        torch.testing.assert_close(vals['dynamic'],act,atol=0,rtol=0)
        _,x,i,j,_,_,s,parts,out,_,_=ex.plan(one,raw,raw.mean(2),1.)
        alt=s.scatter(1,j,-torch.inf).topk(128,1).indices
        a=one['reader']
        candidates=a.content(ex.pick(raw,alt))
        best=vals['risk']
        lo=hi=act
        for q in range(0,128,8):
            for shift in range(8):
                p=tuple(v[:,q:q+8].roll(shift,1) for v in candidates)
                gains,read=a.exchange_values(x,parts,p,y,out)
                best=torch.minimum(best,ex.risk(read,y,prior).amin(1))
                lo=torch.minimum(lo,read['z'].amin(1))
                hi=torch.maximum(hi,read['z'].amax(1))
        for x0,k in [(best,'oracle_risk'),(lo,'min_z'),(hi,'max_z')]:
            torch.testing.assert_close(x0,vals[k],rtol=1.e-5,atol=5.e-6)
    print('PASS: 1024 alternative swaps per image agree with cyclic paired swaps')
    net=d.build(ex,exchange,prior,freq,ref.polarities())
    d.check_paths(ex,net,raw,y)
    opt=torch.optim.AdamW(net.parameters(),lr=.00075)
    for ep in range(2):
        opt.zero_grad(set_to_none=True)
        noise=torch.randn(3,144)
        for name,arm in net.items():
            total,stat=d.train(ex,name,arm,raw,raw.mean(2),y,torch.tensor([1,2,0]),noise,ep,True)
            total.backward()
            assert torch.isfinite(stat).all()
            for group in d.buckets(arm):
                assert torch.nn.utils.clip_grad_norm_(group,1.,error_if_nonfinite=True)>0
        opt.step()
        for name in ('open','route'):
            assert (ep==0)==all(torch.equal(p,q) for p,q in zip(net[name].parameters(),net['live'].parameters()))
    z=d.view(ex,net,raw,torch.arange(3))
    assert torch.equal(z['open_g'],z['live_g']) and torch.equal(z['open_g'],z['route_g'])
    assert torch.equal(z['no_second_factor'][:,4:],z['live'][:,4:])
    assert all(torch.isfinite(v).all() for v in z.values())
    assert (z['donor_group']!=torch.arange(3)).all()
    for k in ('chosen','no_route_ids','wrong_route_ids','uniform_ids'):
        assert (torch.diff(torch.cat((z['anchors'],z[k]),1).sort(1).values,dim=1)>0).all()
    print('PASS: split tracks, full swaps, warm-up, demand gradients, donor and fixed-budget interventions')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key,name in [('source','fcrd'),('exchange','exchange'),('driver','credit'),('addon','demand'),
                     ('swap','swap_audit'),('mechanism','mechanism')]:
        parser.add_argument('--'+key,type=Path,default=Path(__file__).with_name('ci28_'+name+'.py'))
    test(**vars(parser.parse_args()))

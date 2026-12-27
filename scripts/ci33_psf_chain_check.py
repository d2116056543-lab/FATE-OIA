"""CPU integration check: real head and Adam, shortened transformer sequences, no image metrics."""
import argparse
import copy
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from ci33_psf_check import study,source,backbone,addon,exchange,population,sha,save
import ci33_psf_trial as trial
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fate_oia.engine.ci26_base import digest_state


def run(data):
    torch.set_num_threads(2);torch.manual_seed(3341);rng=np.random.default_rng(112413)
    pop=population(data,'outer');ids=rng.choice(len(pop),size=3,replace=False);y0=pop[ids]
    y=torch.tensor(np.vstack((y0,y0[:,study.dual.FLIP]))).float();g=torch.arange(3).repeat(2)
    prior=torch.tensor(pop.mean(0)).float();f=addon.Field(exchange.Field(prior,torch.ones(16)/16,source.polarities()))
    h=nn.ModuleDict({'field':f,'detail':study.old.Witness()});nets=nn.ModuleDict({'original':h})
    trunk=nn.Module();trunk.blocks=nn.ModuleList(backbone.Block() for _ in range(12));trunk.norm=nn.LayerNorm(384)
    trunk.prepare=lambda x:x;trunk.eval().requires_grad_(False);frozen=digest_state(trunk.state_dict())
    # Map short CPU sequences back to the unmodified 3,600-cell task head.
    pos=torch.randn(1,3,3600,384)*.02
    def reducer(v):return source.reducer(v.repeat(1,1,450,1)+pos)
    p=SimpleNamespace(backbone=trunk,mod=SimpleNamespace(source=SimpleNamespace(reducer=reducer),addon=addon,exchange=exchange))
    ctx=[study.prefix(p,torch.randn(3,13,384)) for _ in range(2)]
    raw=trial.visual(p,ctx);opt=torch.optim.AdamW(h.parameters(),lr=.00075,weight_decay=.03);opts={'original':opt}
    study.old.objective(p,h,raw,y,g,'paired',True,False)[0].backward();trial.head_clip(h,True);opt.step();opt.zero_grad(set_to_none=True)
    warm=digest_state(h.state_dict());start=digest_state(opt.state_dict())
    bases=torch.linalg.qr(torch.randn(3,5,1536,6))[0].transpose(-1,-2);a=trial.branch(nets,opts,bases)
    assert len({o.state[next(iter(o.state))]['exp_avg'].data_ptr() for o in opts.values()})==5
    assert a['role'].A.data_ptr()!=a['guided'].A.data_ptr() and torch.equal(a['role'].A,a['guided'].A)
    graph=a['guided'].delta();x=torch.cat([study.trunk(p,c,graph,recompute=False) for c in ctx])
    loss=study.old.objective(p,h,x,y,g,'paired',True,False)[0]
    dx=torch.autograd.grad(loss,x,retain_graph=True)[0];truth=torch.autograd.grad(loss,a['guided'].B)[0]
    replay=trial.pullback(p,ctx,graph.detach().requires_grad_(True),x.detach(),[dx],True)[0]@a['guided'].A.transpose(1,2)
    torch.testing.assert_close(replay,truth,rtol=2.e-5,atol=2.e-6)
    rows={};initial=copy.deepcopy(h.state_dict())
    for k,w in a.items():
        value,c,stat,r=trial.adapt(p,nets[k],w,opts[k],k,ctx,y,g,.0005,True,raw)
        assert torch.equal(value,loss.detach()) and torch.isfinite(r).all() and c.shape==(25,)
        assert torch.equal(trial.visual(p,ctx,w.delta()),trial.visual(p,ctx,merged=study.merge(p,w)))
        rows[k]=dict(update=digest_state(w.B),head=digest_state(nets[k].state_dict()),
                     first_step_reversals=int(r[4].sum()),mean_step=float(np.mean(stat['update'])))
    assert len({v['update'] for v in rows.values()})==4 and len({v['head'] for v in rows.values()})==1
    assert warm==digest_state(initial)==digest_state(h.state_dict()) and start==digest_state(opt.state_dict())
    assert frozen==digest_state(trunk.state_dict()) and rows['guided']['head']!=warm
    record=dict(test_only=True,n=3,short_tokens=13,actual_images=0,branches=rows,loss=float(loss.detach()),
                pullback_max_error=float((replay-truth).abs().max()),source=sha(Path(study.__file__)),
                trial=sha(Path(trial.__file__)),checker=sha(Path(__file__)))
    save(data/'ci33_psf_chain_check.json',record);print('PASS split VJP, branch and Adam isolation, merge',record)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);run(ap.parse_args().data)

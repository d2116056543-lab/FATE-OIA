"""First-batch replay isolation. No optimizer steps, training or feature files."""
from pathlib import Path
import json
import numpy as np
import torch
import ci33_null_trial as trial
from ci29_parent import check, SEED
from fate_oia.engine.ci26_base import OrderedImages, digest_state


def run():
    p=trial.parent.prepare('pilot');h,_=trial.restore(p)
    with np.load(Path('..')/trial.PARENT/'pred.npz',allow_pickle=False) as ref:
        y=np.concatenate([ref['paired_native'][:30],ref['paired_flip'][:30]])
    b=next(iter(OrderedImages(p.eval_ds,p.cfg,30,0,SEED+1).order(p.outer[:30])))
    raw=trial.encode(p,b['image'].cuda());result={};hooks={};origin={}
    def record(k):
        def f(module,args,out):hooks[k]=out.detach().cpu().numpy()
        return f
    for name,obj in [('interact',h['field'].interact),('cond',h['detail'].cond),
                     ('role',h['detail'].role[0]),('path0',h['detail'].path[0]),('path1',h['detail'].path[1]),
                     ('path2',h['detail'].path[2]),('path3',h['detail'].path[3])]:obj.register_forward_hook(record(name))
    with torch.no_grad():
        def measure(name):
            a,l,x,_,_=trial.method.old.predict(p.mod,h,raw,'paired')
            z=l['z'].cpu().numpy();d=abs(z-y)
            hooks.update(field=a['z'].cpu().numpy(),aa=x['aa'].cpu().numpy(),c=x['c'].cpu().numpy())
            if not origin:origin.update(hooks)
            result[name]=dict(action=int(np.count_nonzero(d[:,:4])),reason=int(np.count_nonzero(d[:,4:])),
                              peak=float(d.max()),precision=torch.get_float32_matmul_precision(),
                              change={k:float(abs(t-origin[k]).max()) for k,t in hooks.items() if not np.array_equal(t,origin[k])})
        measure('frozen');h.requires_grad_(True);measure('trainable');h.requires_grad_(False)
        trial.method.basis(h);measure('after_basis')
        saved=torch.get_float32_matmul_precision()
        for key in ('highest','high'):
            torch.set_float32_matmul_precision(key);measure('precision_'+key)
        torch.set_float32_matmul_precision(saved)
        h.requires_grad_(True);opt=torch.optim.AdamW(h.parameters(),lr=.00075);measure('adam')
        del opt
        torch.set_float32_matmul_precision(saved)
        field=h['field'];old=field.interact
        class Explicit(torch.nn.Module):
            def forward(self,z):return torch.nn.functional.linear(z,old.weight)+old.bias
        field.interact=Explicit();measure('separate_bias');field.interact=old
        check(digest_state(h.state_dict())==trial.WEIGHT,'Weight drift')
    print('NUMERIC_REPORT '+json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':run()

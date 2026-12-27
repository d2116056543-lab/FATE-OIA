"""Check credit conservation and diagnose net action-bias pressure before training ends."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import ci33_dpr as dpr
from ci33_ground_verify import audit, load, check, OWNER, dec


def compare_gradients(field, local, y, group):
    # Rebuild the contrast as the original pair loss, with no endpoint masking.
    zz = dpr.old.action_mix(local[:, :4]); a = y[:, :4]
    old, new, owner = dpr.weights(field, y, group)
    w = new/new.sum((0,1)).clamp_min(1.e-6) - old/old.sum((0,1)).clamp_min(1.e-6)
    margin = .35 - (zz[:,None]-zz[None,:]); loss = F.softplus(margin)
    value = .25*((w.clamp_min(0.)*loss/(1.+loss/3.)).sum((0,1))).mean()
    grad = torch.autograd.grad(value,zz,retain_graph=True)[0]
    allowed = torch.zeros_like(a, dtype=torch.bool)
    for j in [2,3]:
        yes = y[:,13+3*(j-2):16+3*(j-2)].bool().any(1)
        no = y[:,19+3*(j-2):22+3*(j-2)].bool().any(1)
        allowed[:,j] = torch.where(a[:,j].bool(),yes,no)
    signed = grad * allowed
    ref = torch.autograd.grad(zz, local, grad_outputs=signed, retain_graph=True)[0]
    losses = {}
    for arm in dpr.ARMS[1:]:
        extra, data = dpr.extra(field,local,y,group,arm)
        g = torch.autograd.grad(extra,local,retain_graph=True)[0]
        check(torch.isfinite(g).all(),'Gradient')
        if arm == 'd0':
            target = .25*dpr.old.compare(zz,new,.35)
            real = extra+.25*dpr.old.compare(zz,old,.35)
            torch.testing.assert_close(real,target)
            torch.testing.assert_close(torch.autograd.grad(real,local,retain_graph=True)[0],
                                       torch.autograd.grad(target,local,retain_graph=True)[0])
            continue
        mass, used, target = data
        torch.testing.assert_close(mass,signed.abs(),atol=2.e-8,rtol=2.e-5)
        for bit in [0,1]:
            mask = (a==bit)
            def by_view(x):
                return (x*mask).reshape(2,-1,4).sort(1).values
            torch.testing.assert_close(by_view(mass),by_view(used),rtol=0.,atol=0.)
        if arm != 'sham':
            torch.testing.assert_close(g[:,:4],ref[:,:4],rtol=2.e-5,atol=2.e-8)
        if arm == 'coupled':
            check(not (g[:,4:]*(1.-y[:,4:])).count_nonzero() and (g[:,4:] <= 0).all(), 'Unknown credit')
            torch.testing.assert_close((target * mass[:,None]).sum(1),mass)
        else:
            check(not g[:,4:].count_nonzero(),'Reason leakage')
        losses[arm] = float(g.norm())
    return losses


def run_split(data, part):
    root = data/'ci33_ground01'; a = load(data,root,part)
    with np.load(root/(part+'.npz'),allow_pickle=False) as f:
        np.testing.assert_array_equal(f['names'],a['names'])
        raw, early = f['views'],f['field']
    y = a['y']; b = a['live'] >= dec.logit(a['tau']); error = b != y
    groups = np.unique(a['group'],return_inverse=True)[1].reshape(-1)
    rng = np.random.default_rng(900173); repeats = []; checks = 0
    for rep in range(12):
        order = rng.permutation(len(y)); stats = []
        for start in range(0,len(y),30):
            i = order[start:start+30]
            def views(v):
                return torch.tensor(np.vstack((v[i,0],v[i,1])),dtype=torch.float32)
            field = views(early); local = views(raw).requires_grad_()
            target = torch.tensor(np.vstack((y[i],y[i][:,dec.PI])),dtype=torch.float32)
            group = torch.tensor(np.tile(groups[i],2))
            if rep == 0 and (start < 90 or len(i) != 30):
                compare_gradients(field,local,target,group); checks += 1
            old,new,owner = dpr.weights(field,target,group)
            check(owner.argmax(1).tolist() == OWNER.tolist(),'Owner mismatch')
            mass, _ = dpr.pressure(dpr.old.action_mix(local.detach()[:,:4]),target,old,new,owner)
            m = (mass[:len(i)] + mass[len(i):,[0,1,3,2]]).numpy()[:,2:]
            pos = y[i,2:4]; err = error[i,2:4]
            stats.append([m[pos].sum(),m[~pos].sum(),m[pos&err].sum(),m[~pos&err].sum(),
                          m[pos&~err].sum(),m[~pos&~err].sum(),int(not m[pos].any()),int(not m[~pos].any())])
        x = np.asarray(stats); p = x.sum(0)
        repeats.append(dict(positive_share=p[0]/(p[0]+p[1]),negative_share=p[1]/(p[0]+p[1]),
                            signed_bias=(p[1]-p[0])/(p[0]+p[1]),missed_positive_share=p[2]/(p[0]+p[1]),
                            false_positive_share=p[3]/(p[0]+p[1]),already_correct_share=(p[4]+p[5])/(p[0]+p[1]),
                            batches_without_positive=p[6]/len(x),batches_without_negative=p[7]/len(x)))
    return dict(n=len(y),checked_batches=checks,summary={k:dict(mean=float(np.mean(v)),minimum=min(v),maximum=max(v))
                for k in repeats[0] for v in [[d[k] for d in repeats]]})


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);data=p.parse_args().data
    torch.set_num_threads(2)
    out = {key:run_split(data,key) for key in ('cal','outer')}
    out.update(checker=audit.sha(Path(__file__)),objective=audit.sha(Path(dpr.__file__)),seed=900173,repeats=12,
               input_receipt=audit.sha(data/'ci33_ground01/COMPLETE.json'),
               scope='Fixed original four-epoch outputs only. Additional pre-message action gradient, not the total '
                     'loss or parameter update. Positive signed bias gradient would lower a common additive logit.')
    audit.save(data/'ci33_ground01/dpr_pressure.json',out)
    for k in ('cal','outer'):
        print(k, {q:round(v['mean'],6) for q,v in out[k]['summary'].items()})

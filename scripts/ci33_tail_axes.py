"""Equal-budget, single-checkpoint last-block perturbations. All fitting uses training rows only."""
import torch
from ci29_parent import check


PAIRS=((9,12),(10,13),(11,14),(15,18),(16,19),(17,20))
ARMS=('role','sham','generic','random')
GRID=(.005,.015,.04)


def objective(total,r):
    # Pair indexes here are reason-only: offset by four in the 25-output table.
    return (total-r.sum(),r[:9].sum(),*(r[i]+r[j] for i,j in PAIRS))


def unit(x):
    norm=x.norm(dim=(-2,-1),keepdim=True)
    check(torch.isfinite(norm).all() and (norm>1.e-14).all(),'Invalid gradient or direction')
    return x/norm


def right(g,k,used=None):
    if used is not None:g=g-(g@used.T)@used
    vals,vec=torch.linalg.eigh(g@g.T)
    check(vals[-k]>0,'Rank deficiency')
    q=vec[:,-k:].T@g
    if used is not None:q=q-(q@used.T)@used
    return torch.linalg.qr(q.T,mode='reduced')[0].T.contiguous()


def build(grads):
    # Match the entire action + longitudinal component, as well as each role's energy.
    a,long,*lateral=unit(grads.double()).unbind(); lat=torch.stack(lateral)
    base=unit(a+long); b=right(base,2); shared=unit((base@b.T)@b)
    groups={'role':((0,1,2),(3,4,5)), 'sham':((0,2,5),(1,3,4))}
    combined=unit(lat.sum(0));dirs={};spaces={}
    for name, (pos,neg) in groups.items():
        hi=unit(lat[list(pos)].sum(0));lo=unit(lat[list(neg)].sum(0))
        up=right(hi,2,b);down=right(lo,2,torch.cat([b,up]))
        dirs[name]=unit(unit((hi@up.T)@up)+unit((lo@down.T)@down))
        spaces[name]=torch.cat([up,down])
    spaces['generic']=right(combined,4,b)
    seed=torch.Generator().manual_seed(339174)
    v=torch.randn(4,base.shape[-1],generator=seed,dtype=torch.float64).to(base.device)
    spaces['random']=torch.linalg.qr((v-(v@b.T)@b).T,mode='reduced')[0].T
    for k in ('generic','random'):
        v=spaces[k];dirs[k]=unit((combined@v.T)@v)
    # Negative sign is the descent direction. The common part alone is a separate ablation.
    edits={k:-(shared+v)/(2.**.5) for k,v in dirs.items()}
    for k,v in spaces.items():
        all_axes=torch.cat([b,v]);gram=all_axes@all_axes.T
        check((gram-torch.eye(6,device=v.device)).abs().max()<1.e-7,'Non-orthogonal intervention')
        check(abs(edits[k].norm()-1.)<1.e-7,'Mismatched budgets')
        check(float((edits[k]*base).sum())<0,'Adverse shared direction')
    edits['shared']=-shared/(2.**.5)
    info=dict(raw_norm=grads.norm(dim=(-2,-1)).tolist(),
              role_cosine={k:float((v*dirs['role']).sum()) for k,v in dirs.items()},
              lateral_overlap={k:float((spaces['role']@v.T).square().sum()/4) for k,v in spaces.items()},
              descent={k:(-unit(grads.double())*v).sum((-2,-1)).tolist() for k,v in edits.items()},
              norm={k:float(v.norm()) for k,v in edits.items()})
    return {k:v.float() for k,v in edits.items()},info


def check_axes():
    torch.manual_seed(5294);g=torch.randn(8,32,64)
    a,info=build(g);b,_=build(g*torch.tensor([.5,2,4,.25,16,8,.125,32])[:,None,None])
    for k in a:
        torch.testing.assert_close(a[k],b[k],atol=1.e-6,rtol=1.e-6)
        assert torch.linalg.matrix_rank(a[k])==(2 if k=='shared' else 6)
    assert not torch.equal(a['role'],a['sham'])
    print('ROLE_AXES_PASS',info['norm'],info['role_cosine'])


if __name__=='__main__':check_axes()

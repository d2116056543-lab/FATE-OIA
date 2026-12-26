"""Source-held-out linear transfer test. Only score arrays and aggregate moments, no image feature cache."""
import hashlib
import numpy as np
import torch


def split(groups):
    order=sorted(set(groups),key=lambda k:hashlib.sha256(('transport1:'+str(k)).encode()).hexdigest())
    table={k:j%5 for j,k in enumerate(order)}
    return np.array([table[k] for k in groups])


def exchange(x,y,g,fold):
    # Rotate sorted runs, keeping the target bit and partition. Single-source bins cannot be exchanged.
    donor=np.tile(np.arange(len(x))[:,None],(1,x.shape[1]))
    for k in range(5):
        for j in range(y.shape[1]):
            for val in (0,1):
                idx=np.flatnonzero((fold==k)&(y[:,j]==val))
                ids=idx[np.argsort(g[idx],kind='stable')]
                if len(ids):
                    size=np.unique(g[ids],return_counts=True)[1].max()
                    donor[ids,j]=np.roll(ids,int(size))
    if not (np.array_equal(np.take_along_axis(y,donor,axis=0),y) and (fold[donor]==fold[:,None]).all() and
            (np.sort(donor,axis=0)==np.arange(len(x))[:,None]).all()):
        raise ValueError('Invalid matched permutation')
    return np.take_along_axis(x,donor,axis=0),int((g[donor]==g[:,None]).sum())


def summary(raw):
    grid=raw.float().mean(2).reshape(len(raw),9,16,1152)
    lateral=grid[:,:,8:,-384:].mean((1,2))-grid[:,:,:8,-384:].mean((1,2))
    return torch.cat((grid.mean((1,2)),lateral),1).double()


class Moments:
    def __init__(self,d,device):
        self.d=d
        self.gram=torch.zeros(5,d+1,d+1,device=device,dtype=torch.float64)
        self.target=torch.zeros(5,d+1,100,device=device,dtype=torch.float64)

    def add(self,x,fold,targets):
        x=torch.cat((torch.ones_like(x[:,:1]),x),1)
        for k in range(5):
            u=x[fold==k]
            if len(u):
                self.gram[k]+=u.T@u
                self.target[k]+=u.T@targets[fold==k]

    def solve(self):
        parts=[]
        for k in range(5):
            # Exclude the held source block before computing means, scales and intercepts.
            use=[j for j in range(5) if j!=k]
            G=self.gram[use].sum(0); T=self.target[use].sum(0); n=G[0,0]
            mu=G[0,1:]/n; center=T[0]/n
            cov=G[1:,1:]/n-mu[:,None]*mu[None]
            rhs=T[1:]/n-mu[:,None]*center[None]
            # Ridge = 1 in standardized feature units; lock before looking at scores.
            w=torch.linalg.solve(cov+torch.diag(cov.diag().clamp_min(1.e-10)),rhs)
            parts.append(torch.cat(((center-mu@w)[None],w)))
        return torch.stack(parts)


def apply(x,fold,w):
    out=x.new_empty(len(x),w.shape[2]);x=torch.cat((torch.ones_like(x[:,:1]),x),1)
    for k in range(5):
        out[fold==k]=x[fold==k]@w[k]
    return out

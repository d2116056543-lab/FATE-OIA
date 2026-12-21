"""Eliminate useful-looking class/side intercepts from signed read supervision."""
import torch


@torch.no_grad()
def residual(y, m, p, w):
    # Separate the two initial decisions. An edit predictable from the intercept,
    # the current confidence or a linear margin has no first-order reward.
    if (y.ndim!=2 or any(a.shape!=y.shape for a in (m,p,w)) or (w<0).any()
            or not all(torch.isfinite(a).all() for a in (y,m,p,w))):
        raise ValueError('Invalid score inputs')
    side = (m>=0).double()
    features = torch.stack((torch.ones_like(m),m.clamp(-5,5),p),-1).double()
    basis = torch.cat((features*side[...,None],features*(1.-side[...,None])),-1)
    sw = w.double().sqrt().T.unsqueeze(-1)
    x = basis.transpose(0,1)
    # The pseudoinverse covers missing sides and ties. No matrix of sample pairs.
    coef = torch.linalg.pinv(sw*x,rtol=1.e-7) @ (sw*y.double().T.unsqueeze(-1))
    err = y.double()-(x@coef).squeeze(-1).T
    return err.masked_fill(w==0,0.).to(m.dtype)


def objective(d,r,sham=None):
    # 1/4 upper-bounds the curvature of logistic loss. A wrong-site control is
    # contracted to zero, never trained to flip a label in the wrong direction.
    out = .125*d.square()-d*r.detach()
    return out if sham is None else out+.125*sham.square()

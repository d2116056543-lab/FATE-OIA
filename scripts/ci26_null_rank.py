"""Separate the score of a coarse request from the increment of its measured center."""
import torch
import torch.nn.functional as F
from ci26_dmrf import Field, detail_at
from ci26_factor_bank import TARGET


def paired_loss(live, coarse, y, z, m):
    labels = [*TARGET, *range(4,25)]
    delta = (live-coarse).clamp(-1.5,1.5)
    risk = F.binary_cross_entropy_with_logits(z[:,labels].detach()+delta,y[:,labels],reduction='none')
    w = .2+(-m[:,labels].detach().abs()).exp()
    return torch.stack([(risk[:,s]*w[:,s]).sum()/w[:,s].sum() for s in (slice(6),slice(6,None))])


class PairedField(Field):
    def training_pair(self,s,dep,reader,outer,mu,att,hint):
        cells,soft,gate,_,_ = self.address(outer,att,hint)
        grid = reader.center[None,:,None].expand(len(outer),-1,-1)
        measured = detail_at(s['raw'],grid,reader.offset).squeeze(2)-mu
        def score(field):
            hard = field[torch.arange(len(field),device=cells.device)[:,None,None],cells]
            soft_read = torch.einsum('bkpn,bnld->bkpld',soft,field)
            values = hard+(soft_read-soft_read.detach())
            return self.heads(self.project(values,gate),s,dep)
        # The shell is from the very same requested cells. Sham and donor values never
        # appear in this objective; neither can be trained to fail the evaluation.
        return score(measured),score(outer)


def subtract_shell(out):
    return {k:((v-out['pool']).clamp(-1.5,1.5) if k!='pool' else v) for k,v in out.items()}

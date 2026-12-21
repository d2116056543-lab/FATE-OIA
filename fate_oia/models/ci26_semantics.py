"""Reader-only hypotheses. No permutation of labels, classifier outputs, or thresholds."""
import torch

# SGDCL LabelSemantic.py (306e17ed) -> legacy grammar. Not an official class dictionary.
RAW_TO_GRAMMAR = (1,2,0,5,6,7,8,3,4,14,12,13,20,18,19,10,9,11,16,15,17)
ARMS = ('legacy','links','prior','unsigned','both','wrong_side')


def orient(reader,field):
    if not getattr(reader,'signed_lateral',False):
        return field
    # A positive constraint on the absence of a turn should read the opposing action pole.
    return torch.cat((field[:,:19],field[:,19:].flip(2)),1)


@torch.no_grad()
def bind_reader(reader,arm):
    if arm not in ARMS or hasattr(reader,'semantic_arm'):
        raise ValueError('Unknown or repeated semantic binding')
    reader.semantic_arm = arm
    reader.signed_lateral = arm in ('both','wrong_side')
    if arm=='legacy':
        return
    order = torch.tensor(RAW_TO_GRAMMAR,device=reader.links.device)
    turn = torch.tensor([2]*3+[3]*3+[2]*3+[3]*3,device=order.device)
    if arm=='wrong_side':
        order[9:] = order[9:].reshape(2,2,3).flip(1).flatten()
        turn = 5-turn
    if arm!='prior':
        edges = reader.links[order+4,:4].clone()
        edges[9:] = torch.nn.functional.one_hot(turn,4).bool()
        reader.links[4:,:4].copy_(edges)
        reader.links[:4,4:].copy_(edges.T)
    if arm!='links':
        reasons = reader.priors[order+4]
        reader.priors[4:].copy_(reasons)
        signed = reasons.clone()
        if reader.signed_lateral:
            signed[15:] = reasons[15:].flip(1)
        reader.priors[:4].copy_(torch.einsum('aj,jsp->asp',reader.links[:4,4:].float(),signed).clamp_max(1))
    if not (reader.links==reader.links.T).all() or not reader.links.any(1).all():
        raise ValueError('Invalid semantic graph')

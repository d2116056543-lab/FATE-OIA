"""Label-free decoder for SplitRead and Replay V2. Both action mirrors must be in native order."""
import torch


def combine(native,mirror,legacy_native,legacy_mirror,cuts,decoder):
    """First 25 columns are original logits, each mirror has four action logits before left/right remap."""
    n=len(native)
    views=(native,mirror,legacy_native,legacy_mirror)
    if n==0 or any(v.shape!=(n,w) or not torch.isfinite(v).all() for v,w in zip(views,(25,4,25,4))):
        raise ValueError('Invalid paired logits')
    if float(decoder['original_weight'])!=.75:
        raise ValueError('Unexpected legacy mirror weight')
    def as64(x):
        return torch.as_tensor(x,device=native.device,dtype=torch.float64)
    base=as64(native).clone()
    base[:,:4]=.75*base[:,:4]+.25*as64(mirror)[:,[0,1,3,2]]
    cuts=as64(cuts)
    legacy_cuts=torch.cat([as64(decoder[k+'_thresholds']) for k in ('action','reason')])
    for x in (cuts,legacy_cuts):
        if x.shape!=(25,) or not ((x>0)&(x<1)).all():
            raise ValueError('Invalid threshold array')
    # Replay V2 originally mixed in float32 before its frozen combination classifier.
    raw=.75*legacy_native[:,:4].float()+.25*legacy_mirror[:,[0,1,3,2]].float()
    code=torch.as_tensor(decoder['class_codes'],device=native.device,dtype=torch.long)
    states=((code[:,None]>>torch.arange(4,device=code.device))&1).double()
    if not ((code>=0)&(code<16)).all() or len(code.unique())!=len(code):
        raise ValueError('Invalid state order')
    x=(as64(raw)-as64(decoder['mean']))/as64(decoder['scale'])
    a=x@as64(decoder['coefficient']).T+as64(decoder['intercept'])
    prior=torch.cat([a.softmax(1)@states,as64(legacy_native[:,4:]).sigmoid()],1)
    legacy=torch.logit(prior,eps=1.e-12)
    distance=.75*(base-cuts.logit())+.25*(legacy-legacy_cuts.logit())
    fused=distance+cuts.logit()
    if not torch.isfinite(fused).all():
        raise ValueError('Invalid calibrated output')
    return dict(logits=fused,prob=fused.sigmoid(),pred=fused.sigmoid()>=cuts,margin=distance,
                split=base,legacy_prob=prior)

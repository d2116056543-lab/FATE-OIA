import unittest
import torch
from ci33_orbit_mirror import core, anchored_mix, corrected


class TestAnchor(unittest.TestCase):
    def test_anchor_correction_before_mixing(self):
        g=torch.Generator().manual_seed(451)
        x=torch.randn(20,12,generator=g,dtype=torch.double)
        d=torch.randn(20,12,generator=g,dtype=torch.double)*.4
        u=.75*(x+d).sigmoid()+.25*(core.paired(x)+d).sigmoid()
        torch.testing.assert_close(anchored_mix(x,d),torch.logit(u),atol=2e-14,rtol=0)
        self.assertGreater(float((core.mix(x+d)-torch.logit(u)).abs().max()),.1)
        q=d+core.paired(d);torch.testing.assert_close(anchored_mix(x,q),core.mix(x+q))
        torch.testing.assert_close(anchored_mix(x,d*0),core.mix(x))

    def test_reference_only_changes_allocated_evidence(self):
        g=torch.Generator().manual_seed(633)
        r=torch.randn(26,21,generator=g,dtype=torch.double);a=core.mix(r[:,9:]);d=a.sin()
        w=torch.arange(1,13,dtype=torch.double)
        base=corrected(dict(r=r,evidence=a,dx=d,weight=w))
        def mass(x):return (torch.nn.functional.softplus(x)*w).reshape(-1,4,3).sum(2)
        torch.testing.assert_close(mass(base),mass(a),atol=2e-13,rtol=0)
        self.assertTrue((base!=a).any())


if __name__=='__main__':unittest.main()

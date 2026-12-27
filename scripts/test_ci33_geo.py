import unittest
import torch
import ci33_geo as geo


class TestGeo(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(345)
        self.model=geo.LateralRead()
        self.raw=torch.randn(4,4,25,1152,requires_grad=True)
        self.pos=torch.randn(100,6,requires_grad=True)
        a=torch.rand(4,4,100);a[:,:,:4]=0
        self.a=(a/a.sum(-1,keepdim=True)).requires_grad_()
        self.support=geo.select(self.raw,self.pos,self.a)

    def test_mirror_coordinates(self):
        g=torch.randn(4,2,96,6)
        reflected=g.flip(1)*g.new_tensor([-1,1,1,-1,1,1])
        torch.testing.assert_close(geo.canonical(reflected),geo.canonical(g).flip(1))
        d=torch.tensor([[1.,2.],[5.,8.]])
        torch.testing.assert_close(geo.paired(d),torch.tensor([[2.75,2.75],[4.25,6.25]]))

    def test_shuffle_is_matched_derangement(self):
        g=self.support[1];other=geo.permute(g,7)
        self.assertTrue((g!=other).any(-1).all())
        torch.testing.assert_close(g.sort(2).values,other.sort(2).values)
        torch.testing.assert_close(geo.permute(g,7),other)

    def test_zero_and_unlock(self):
        z=self.model(self.support,'geo',88)
        self.assertEqual(z.abs().sum(),0)
        z.sum().backward();self.assertGreater(self.model.out.weight.grad.norm(),0)
        self.assertEqual(self.model.proj[0].weight.grad.norm(),0)
        with torch.no_grad():self.model.out.weight.uniform_(-.1,.1)
        self.model.zero_grad();live=torch.zeros_like(z,requires_grad=True);target=torch.ones_like(live)
        new=self.model(self.support,'geo',88)
        geo.objective(new,live,target,target,'geo').backward()
        self.assertTrue(new.abs().le(1.5).all())
        self.assertTrue(all(q.grad is None for q in (live,self.a,self.pos,self.raw)))
        self.assertTrue(all(q.grad.norm()>0 for q in self.model.parameters()))
        self.assertEqual(sum(q.numel() for q in self.model.parameters()),50368)
        before=torch.get_rng_state();self.model(self.support,'shuffled_geo',89)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_three_way_agreement(self):
        x=torch.tensor([[-2.,2.],[2.,2.]])
        cutoff=torch.tensor([0.,1.])
        p=geo.penalty(x,x.abs(),torch.tensor([[-2.,2.],[0.,0.]]),cutoff)
        torch.testing.assert_close(p>1,torch.tensor([[False,True],[True,False]]))

    def test_address_and_content_interventions(self):
        m=self.model.eval();x,g,w=self.support
        with torch.no_grad():m.out.weight.fill_(.03)
        other=geo.permute(g,77)
        self.assertFalse(torch.equal(m((x,other,w)),m((x,g,w))))
        torch.testing.assert_close(m((x,other,w),'no_geo'),m(self.support,'no_geo'),rtol=0,atol=0)
        torch.testing.assert_close(m((x.flip(2),g.flip(2),w.flip(2))),m(self.support))
        with self.assertRaises(ValueError):geo.paired(torch.zeros(3,2))

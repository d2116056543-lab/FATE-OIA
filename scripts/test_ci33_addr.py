"""Protocol checks for the paired, single-head address intervention."""
import unittest
import numpy as np
import torch
import ci33_addr as a


class AddressTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(284)
        self.y=np.random.RandomState(112).randint(2,size=(128,25)).astype(float)
        self.y[:,:4]=np.repeat((np.arange(16)[:,None]>>np.arange(4))&1,8,axis=0)
        self.g=np.arange(128)//2

    def test_strata(self):
        ix=a.donors(self.y,self.g,71)
        np.testing.assert_array_equal(np.sort(ix),np.arange(len(self.g)))
        np.testing.assert_array_equal(self.y[ix,:4],self.y[:,:4]);self.assertTrue(np.all(self.g[ix]!=self.g))
        with self.assertRaises(ValueError):a.donors(self.y,np.zeros_like(self.g),71)
        parts,s=a.decompose(self.y);self.assertEqual(parts.shape,(128,3,6))
        self.assertEqual(s['counts'],[8]*16)
        np.testing.assert_allclose(parts[:,2].reshape(16,8,6).mean(1),0,atol=1.e-10)

    def test_gradients(self):
        y=torch.tensor(self.y,dtype=torch.float);g=torch.tensor(self.g)
        q=torch.tensor(a.decompose(self.y)[0],dtype=torch.float);ix=a.donors(self.y,self.g,41)
        p=a.Heads();x=torch.randn(256,75,384)
        losses,c=a.train_loss(p,x,y,y[ix],q,g,torch.ones(6),1)
        self.assertTrue((c>0).all());self.assertEqual(losses.shape,(8,));self.assertTrue(losses.isfinite().all())
        losses[3].backward(retain_graph=True);grad=p.weight.grad.view(8,-1).norm(dim=1)
        self.assertEqual(grad.nonzero().flatten().tolist(),[3]);p.zero_grad();losses.sum().backward()
        self.assertTrue((p.weight.grad.view(8,-1).norm(dim=1)>0).all())

    def test_shift(self):
        x=torch.randn(2,8,6,3600);pi=torch.arange(3600).reshape(9,16,5,5).flip((1,3)).flatten()
        ix=torch.arange(3600).reshape(45,80).reshape(9,5,16,5).permute(0,2,1,3).flatten()
        self.assertTrue(torch.equal(ix[pi],ix//80*80+79-ix%80))
        pairs=torch.cat((x,x[:,:,a.SWAP][:,:,:,pi]));all_shifts=dict(a.shifts(pairs,[15,99]))
        for shift in all_shifts.values():
            torch.testing.assert_close(shift[:2],shift[2:,[1,0]][:,:,pi],atol=1.e-6,rtol=1.e-5)
            w=a.attention(shift);self.assertTrue(((w>0).sum(2)==96).all())
            torch.testing.assert_close(w.sum(2),torch.ones(4,2))
        torch.testing.assert_close(all_shifts['reverse'],-all_shifts['drop'])
        torch.testing.assert_close(all_shifts['shuffle'].sort().values,all_shifts['drop'].sort().values)
        for k,v in a.shifts(3*pairs+7,[15,99]):torch.testing.assert_close(v,all_shifts[k],atol=1.e-6,rtol=1.e-5)


if __name__=='__main__':unittest.main()

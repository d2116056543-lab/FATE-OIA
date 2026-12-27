"""CPU tests for the intervention and for the independent score audit."""
import unittest
import numpy as np
import torch
import ci33_bridge as bridge
import ci33_bridge_trial as trial
import ci33_mid_probe as probe
import ci33_mid_gate as gate
import ci33_mid_signal as signal
import ci33_mod_trial as mod_trial
from ci33_mod_finite import matched, mod, PLAN
from ci33_tail_attribution import paired
from ci33_full_verify import count, dec
from ci33_verify import decompose
from ci33_tail_axes import check_axes


class PredicateTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(71026);torch.manual_seed(712);torch.set_num_threads(2)

    def test_unit_consistency(self):
        z=self.rng.normal(size=(802,25));candidate=z+self.rng.normal(size=z.shape)*.70
        tau=self.rng.uniform(.20,.47,25);cut=dec.logit(tau);y=self.rng.random(z.shape)<.38
        truth=np.subtract(count(y,candidate>=cut),count(y,z>=cut))[::2]
        good=decompose(z,candidate,y,cut);prob=decompose(dec.sigmoid(z),dec.sigmoid(candidate),y,tau)
        for key in ('rank','rate'):np.testing.assert_allclose(good[key],prob[key],atol=1.e-12)
        np.testing.assert_allclose(np.add(good['rank'],good['rate']),truth,atol=1.e-12)
        wrong=decompose(z,candidate,y,tau)
        self.assertFalse(np.allclose(np.add(wrong['rank'],wrong['rate']),truth))

    def test_half_labels_are_isolated(self):
        g=np.arange(60)//2;y=self.rng.integers(0,2,(60,25));ids=list(range(30))
        parts=probe.half_membership(g,list(range(60)));s=torch.tensor(parts[:30]);self.assertEqual(set(s.tolist()),{0,1})
        u,_=probe.donors(y,g,list(range(60)),True);r,_=probe.donors(y,g,list(range(60)),False)
        t=probe.target(y,ids,u,r,'cpu');x=torch.randn(30,72,384);m=probe.HalfProbe(y,parts)
        def gradients(target):
            m.zero_grad();hp=m(torch.cat((x,x.flip(-1))))
            valid=torch.stack([s==i for i in (0,1)]).repeat(1,2)
            v=torch.nn.functional.binary_cross_entropy_with_logits(hp,target[0].expand_as(hp),reduction='none')
            (v.mean(-1)*valid[:,None,:]).sum().backward();return m.linear.weight.grad.clone()
        first=gradients(t);t[0,s.repeat(2)==1]=1-t[0,s.repeat(2)==1];second=gradients(t)
        self.assertTrue(torch.equal(first[:63],second[:63]));self.assertFalse(torch.equal(first[63:],second[63:]))

    def test_same_action_donors(self):
        y=self.rng.integers(0,2,(128,25));y[:,:4]=np.tile(np.arange(8)[:,None]%2,(16,4))
        g=np.repeat(np.arange(64),2);ix,_=probe.donors(y,g,list(range(128)),True)
        np.testing.assert_array_equal(y[:,:4],y[ix,:4]);self.assertTrue(np.all(g!=g[ix]))
        self.assertEqual(sorted(ix),list(range(128)))

    def test_constant_maps_cannot_qualify(self):
        n=140;y=self.rng.integers(0,2,(n,25)).astype(bool);g=np.repeat(np.arange(n//2),2)
        a=np.full((n,5,21),.3);h=np.full((n,2,3,21),.3);z=self.rng.normal(size=(n,25))
        result=gate.admission(a,h,np.zeros_like(a),y,g,np.full(21,300),z)
        self.assertEqual(result['spatial'],[]);self.assertEqual(result['image'],[])

    def test_gradients_and_controls(self):
        bridge.check_maps();check_axes();g=torch.randn(2,4,8,384);g[1,0]=-g[0,0]
        self.assertAlmostEqual(trial.summarize(g)['stability'][0],-1.)

    def test_flip_commutes_with_permutation(self):
        x=torch.randn(3,45,80,6);d=torch.cat((x,x.flip(2))).flatten(1,2)
        y=bridge.permute(d,[401,96,5]).unflatten(1,(45,80))
        self.assertTrue(torch.equal(y[:3].flip(2),y[3:]))

    def test_no_admission_by_reusing_weak_spatial_classes(self):
        entry=dict(spatial_screen=False,spatial=[0,1],image=[5],rows=[dict(source=3,reliability=.6) for _ in range(21)])
        index,_=signal.select(entry);self.assertEqual(index.tolist(),[5])
        z=self.rng.normal(size=(500,25));tr=np.arange(500)<375;y=self.rng.random(500)<.4
        x=signal.residual(z,np.full((500,3),.28),tr)
        self.assertLess(np.max(abs(signal.slope(x,z[:,0],y,tr))),1.e-10)
        x=self.rng.normal(size=(500,3));first=signal.slope(x,z[:,0],y,tr);y[~tr]=~y[~tr]
        np.testing.assert_array_equal(first,signal.slope(x,z[:,0],y,tr))

    def test_exact_actions_and_tied_scores(self):
        y=self.rng.integers(0,2,(128,25)).astype(bool);y[:,:4]=False
        p=np.full((128,5,21),.41);result=signal.exact_actions(y,p)
        for r in result:np.testing.assert_allclose(r['by_arm'],y[:,4+r['reason']].mean())

    def test_low_rank_pullback(self):
        mod.selftest()

    def test_equal_energy_controls_and_primary_independence(self):
        x=torch.randn(4,60,384);h=torch.randn(4,65,384);e=torch.randn(4,60,3);u=mod.random_basis(384,16).float()
        params=dict(basis=u,random=torch.linalg.qr(torch.randn(384,16)).Q,local=torch.linalg.qr(torch.randn(384,16)).Q,
                    direction={k:torch.randn(3,16) for k in ['true','random','sham','add','shuffled','local_basis','local_sham','local_shuffled']})
        vals={k:t for k,t,_ in matched(x,h,dict(true=e,sham=e.flip(2),shuffled=e.flip(1)),params)}
        primary=mod.write(h,x,e,u,params['direction']['true']*PLAN['scale'],cap=PLAN['cap'])
        self.assertTrue(torch.equal(vals['true'],primary))
        for v in vals.values():torch.testing.assert_close((v-h).norm(dim=(1,2)),(primary-h).norm(dim=(1,2)))

    def test_cross_half_reversal_is_rejected(self):
        x=torch.randn(4,75,384);h=torch.randn(4,80,384);ctx=[None,x,h]
        head=mod.Evidence(torch.randn(3,384)*.01,torch.zeros(3),torch.zeros(3),torch.ones(3),torch.ones(3),torch.zeros(3,dtype=torch.bool))
        c=mod_trial.Collector([head,head],'cpu')
        for j in range(10):
            dh=torch.randn_like(x)
            for i in (0,1):c.half=i;c(ctx,dh,[1,2],j==0)
        r,d=mod_trial.summarize(c.arrays,None);self.assertTrue(r['screen'])
        self.assertTrue(r['centered_audit']['screen'])
        torch.testing.assert_close(d['direction']['local_basis'],d['direction']['local_sham'])
        torch.testing.assert_close(d['direction']['true'],d['direction']['sham'])
        c.arrays['true'][1].neg_();self.assertFalse(mod_trial.summarize(c.arrays,None)[0]['screen'])

    def test_spatial_energy_and_uniform_gradient(self):
        dh=torch.randn(5,100,16,dtype=torch.float64);g=dh.mean(1);gc=mod.centered(dh).flatten(0,1)
        flat=dh.flatten(0,1)
        torch.testing.assert_close(g.T@g+gc.T@gc/100,flat.T@flat/100)
        x=torch.randn_like(dh);e=x[:,:,:3];uniform=dh[:,:1].expand_as(dh)
        m,_=mod.moments(x,uniform,e)
        self.assertLess(float(m.abs().max()),.0001)

    def test_shared_changes_are_not_double_counted(self):
        a=np.array([[-1.,1.,-1.,1.]]);s=np.array([[1.,-1.,-1.,1.]])
        b=np.array([[1.,1.,1.,1.]]);y=np.array([[True,False,False,True]])
        r=paired(y,a,s,b,np.zeros(4));self.assertEqual(r['shared_and_candidate']['corrected'],1)
        self.assertEqual(r['candidate_only']['harmed'],1);self.assertEqual(r['shared_only']['corrected'],1)


if __name__=='__main__':unittest.main()

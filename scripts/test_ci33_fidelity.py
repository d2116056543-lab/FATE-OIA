import unittest
import numpy as np
import torch
from PIL import Image
from fate_oia.transforms import AspectRatioLetterboxTransform
import ci33_mass as mass
import ci33_mass_image as packed
import ci33_steer_verify as steer
from ci33_steer_trial import route
import ci33_fovea as fovea
import ci33_fovea_verify as audit
import ci33_ndr as ndr
import ci33_ndr_verify as window_audit
from ci33_fidelity_common import decision


class Fidelity(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads());torch.set_num_threads(2)
        self.rng=np.random.default_rng(304);self.gen=torch.Generator().manual_seed(1004)
        self.w=np.zeros((4,21));self.w[fovea.OWNER,np.arange(21)]=self.rng.uniform(.03,.7,21);self.w[:,15:]*=-1

    def test_conservation_and_unchanged_action(self):
        x=self.rng.normal(size=(60,12))*3;t=x+self.rng.normal(size=x.shape);w=self.w
        y=mass.project(x,t,w);np.testing.assert_allclose(y,packed.conserve(x,t,dict(edges=w)),atol=1.e-12)
        np.testing.assert_allclose(mass.project(x,x,w),x,atol=1.e-12)
        a=np.logaddexp(0,x);q=np.logaddexp(0,y)
        np.testing.assert_allclose((q-a)@w[:,9:].T,0.,atol=1.e-12)
        for sl in range(0,12,3):
            u=slice(sl,sl+3);np.testing.assert_allclose((q-a)[:,u]@w[:,9:][:,u].T,0.,atol=1.e-12)
        self.assertGreater(abs(y-x).max(),.1)
        invalid=w.copy();invalid[0,9]=.1
        with self.assertRaises(ValueError):mass.project(x,t,invalid)

    def test_independent_offset_and_mirror_relabeling(self):
        v=self.rng.normal(size=(40,2,25));x=self.rng.uniform(-1.5,1.5,(40,12));s={'edges':self.w,'prior':None}
        def side(a):return steer.b.dec.signed_readout(a[:,0],a[:,1],self.w,None,mode='mirror_only')[:,13:]
        u=v.copy();u[:,0,13:]+=x;u[:,1,13:]+=x[:,fovea.PI[13:]-13]
        np.testing.assert_allclose(steer.offset(v,s,x),mass.project(side(v),side(u),self.w)-side(v),atol=1.e-12)
        np.testing.assert_allclose(steer.offset(v,s,x*0),0.,atol=1.e-12)

    def test_sign_and_strength_change_distribution_not_total(self):
        p=torch.rand(40,21,generator=self.gen);t=torch.randn(40,12,generator=self.gen,dtype=torch.double)
        torch.testing.assert_close(route(p,t*0,'both'),p,atol=0,rtol=0)
        for k in steer.ARMS:
            q=route(p,t,k);torch.testing.assert_close(q[:,:9],p[:,:9],atol=0,rtol=0)
            total=lambda x:x[:,9:].reshape(-1,4,3).sum(-1)
            torch.testing.assert_close(total(q),total(p));self.assertFalse(torch.equal(q,p))
        torch.testing.assert_close(route(p,-t,'strong'),route(p,t,'strong_negative'))
        torch.testing.assert_close(route(p,t.reshape(-1,4,3).roll(1,-1),'both'),route(p,t,'rotate'))

    def test_check_for_impossible_addresses(self):
        d=dict(views=np.zeros((3,2,25)),action=np.zeros((3,2,7,4)),changed=np.zeros((3,2,7,4),np.uint8),
               shift=np.zeros((3,2,7,4)),delta=np.zeros((3,12)))
        steer.check_arrays(d,3)
        for arm,col in [(2,2),(0,0),(1,3)]:
            d['changed'][0,0,arm,col]=1
            with self.assertRaises((ValueError,AssertionError)):steer.check_arrays(d,3)
            d['changed'].fill(0)

    def test_identical_low_pixels_and_native_grid(self):
        img=Image.fromarray(self.rng.integers(0,256,(720,1280,3),dtype=np.uint8))
        low,raw=fovea.unpack(fovea.DualResolution()(img)[None])
        torch.testing.assert_close(low[0],AspectRatioLetterboxTransform(360,640)(img),rtol=0,atol=0)
        np.testing.assert_array_equal(raw[0].permute(1,2,0).numpy(),np.asarray(img))
        ids=torch.tensor([[[[0,143],[16,15]]]])
        cells=fovea.crops(low,ids,40);flip=ids//16*16+15-ids%16
        torch.testing.assert_close(cells,fovea.crops(low.flip(-1),flip,40).flip(-1),rtol=0,atol=3.e-5)
        with self.assertRaises(ValueError):fovea.DualResolution()(img.resize((640,360)))

    def test_route_changes_with_predicates_and_wrong_control_detected(self):
        a=torch.ones(4,4,3600)/3600;r=torch.zeros(4,21,3600);r[:,:,100]=1
        t=fovea.select(a,r,torch.zeros(4,21));s=fovea.select(a,r.roll(75,2),torch.zeros(4,21))
        self.assertTrue((t[:,0,:,0]!=s[:,0,:,0]).all());self.assertTrue(torch.equal(t[:,1],s[:,1]))
        v=t.reshape(2,2,4,4,2).byte().numpy();d=np.ones((2,2,4,4));audit.tiles(v,d,2)
        v[1,0,2,0,0]+=1
        with self.assertRaises((ValueError,AssertionError)):audit.tiles(v,d,2)

    def test_fisher_streaming_and_shared_sides(self):
        x=torch.randn(51,7,4,12,dtype=torch.double,generator=self.gen);z=x[:,0,:,0];y=x[:,1,:,1].gt(0).double()
        p,q=fovea.Probe(),fovea.Probe();p.add(x,z,y)
        for i in (slice(21),slice(21,None)):q.add(x[i],z[i],y[i])
        for a,t in zip(p.solve(),q.solve()):
            torch.testing.assert_close(a,t);torch.testing.assert_close(a[:,2],a[:,3],atol=0,rtol=0)

    def test_small_improvement_does_not_admit(self):
        a=dict(f1=[.751,0,.5],equal_tp=[0,3]);base=dict(f1=[.75,0,.5]);t=dict(tp=0,p=.8)
        tests={k:t for k in ['mass','rotate','negative','action','shift','fixed','shadow']}
        self.assertFalse(all(steer.screen(dict(mass=base,both=a),tests,True).values()))
        self.assertFalse(all(audit.screen(dict(mass=base,innovation=a),tests,True).values()))

    def test_contiguous_windows_are_paired_and_can_move(self):
        a=torch.zeros(4,4,3600);r=torch.zeros(4,21,3600);z=torch.zeros(4,25)
        a[:,:,0]=1;r[:,:,3599]=1
        boxes=ndr.boxes(a,r,z);t=torch.stack(boxes.chunk(2),1).byte().numpy()
        geo=np.ones((2,2,3,2));d=window_audit.windows(t,geo,2)
        self.assertEqual(d['changed_vs_action'],2)
        for j in (0,1,2,3):
            corrupt=t.copy();corrupt[0,1,j,1]^=1
            with self.assertRaises((AssertionError,ValueError)):window_audit.windows(corrupt,geo,2)
        rgb=torch.rand(2,3,90,160,generator=self.gen)
        x=ndr.crop(rgb,boxes[:2,0],2);f=ndr.crop(rgb.flip(-1),boxes[2:,0],2)
        torch.testing.assert_close(x,f.flip(-1),rtol=0,atol=0)

    def test_window_absolute_position_and_resolution(self):
        geo=torch.arange(3600*6).reshape(3600,6);box=torch.tensor([[0,0],[30,50]])
        v=ndr.positions(geo,box).reshape(2,30,60,6)
        torch.testing.assert_close(v[0,0,0],geo[0]);torch.testing.assert_close(v[1,-1,-1],geo[-1])
        torch.testing.assert_close(v[:,0::2,0::2],v[:,1::2,1::2]);torch.testing.assert_close(v[0,0,10],geo[25])

    def test_bypass_reflection_and_streaming(self):
        x=torch.randn(1,30,60,1152,generator=self.gen);sym=torch.cat((x,x.flip(2)),0)
        p=ndr.pool_difference(sym.flatten(1,2));q=ndr.pool_difference(sym.flip(0).flatten(1,2))
        torch.testing.assert_close(p,ndr.reflect(q),rtol=1.e-5,atol=1.e-6)
        obs=torch.randn(13,13824,generator=self.gen,dtype=torch.double)
        z=obs[:,:25];y=(obs[:,25:50]>0).double();a,b=ndr.Diagonal(),ndr.Diagonal();a.add(obs,z,y)
        for i in (slice(None,5),slice(5,None)):b.add(obs[i],z[i],y[i])
        w,c=a.solve();v,d=b.solve();torch.testing.assert_close(w,v);torch.testing.assert_close(c,d)
        torch.testing.assert_close(ndr.reflect(obs)@w.T+c,(obs@w.T+c)[:,ndr.PI.tolist()])

    def test_zero_update_against_independent_tile_replay(self):
        v=self.rng.normal(size=(13,2,25));delta=self.rng.normal(size=(13,12)).clip(-1.5,1.5)
        spec=dict(edges=self.w,prior=np.full(25,.5),mirror=.25,reflect=ndr.PI,
                  groups=audit.b.axis.joint.grammar(self.rng.random((90,25))>.5)[:2])
        ref=audit.scores(v,delta,np.zeros((13,7,4)),spec)['mass']
        for t in window_audit.scores(v,delta,np.zeros((13,7,25)),spec).values():
            np.testing.assert_array_equal(t,ref)

    def test_numeric_pass_cannot_override_net_damage(self):
        r={k:dict(ledger=dict(native=dict(common=dict(net=1)))) for k in ('outer','cal')}
        self.assertTrue(decision(dict(passes_numeric=True),r,True)['eligible'])
        self.assertFalse(decision(dict(passes_numeric=False),r,True)['eligible'])
        r['cal']['ledger']['native']['common']['net']=0
        self.assertFalse(decision(dict(passes_numeric=True),r,True)['eligible'])


if __name__=='__main__':unittest.main()

import copy
import math
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci28_demand as demand
import ci28_exchange as exchange
from ci28_fcrd import polarities
import ci33_risk as r
import ci33_risk_trial as trial
import ci33_risk_verify as audit
from ci33_moments import grammar
from ci33_steer_verify import offset


class SignedRisk(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(8035)
        self.data=np.random.default_rng(446).random((700,25))<.22
        self.stats=r.strata(self.data)

    def test_prior_and_journal_tamper(self):
        audit.verify_table(self.data,self.stats)
        broken=copy.deepcopy(self.stats);broken['counts'][2][2][0]+=1
        with self.assertRaises(AssertionError):audit.verify_table(self.data,broken)
        rows=[dict(event='init',identity=audit.ID),dict(event='probe',step=1,
              stats={k:dict(active=False) for k in audit.ARMS})]
        for t in [1,100,200,300,389]:
            f=t/1556.;lr=.00075*min(1.,f/.08)*(.55+.45*math.cos(math.pi*max(0.,f-.08)/.92))
            rows.append(dict(event='update',step=t,epoch=1,lr=lr,n=min(11646,t*30),objective=[2.]*7))
        history=[dict(order='same',epoch=1,step=389,n=11646)]
        rows.append(dict(event='coverage',totals={},**history[0]))
        self.assertEqual(list(audit.journal(rows,history)),['1'])
        for i,key,value in [(1,'step',390),(2,'n',1),(3,'lr',.01),(4,'objective',[1.]+[2.]*6),
                            (5,'objective',[float('nan')]*7),(-1,'order','different'),(-1,'totals',{'role':[1]})]:
            changed=copy.deepcopy(rows);changed[i][key]=value
            with self.assertRaises(ValueError):audit.journal(changed,history)
        with self.assertRaises(ValueError):audit.journal(rows[:-2]+rows[-2:][::-1],history)
        with self.assertRaises(ValueError):audit.journal(rows,history,True)

    def test_no_promotion_from_control_or_one_metric(self):
        scores={k:dict(f1=[.75,.77,.50,.60],equal_tp=[0,0]) for k in audit.ARMS}
        scores['direction'].update(f1=[.76,.77,.50,.60],equal_tp=[8,0])
        d={k:dict(mixed=dict(tp=1),common=dict(net=1),silent=dict(net=1),reported=dict(net=-4),
                  rate=.0015,pre_projection=[.75,.77,.51,.60]) for k in audit.ARMS}
        d['direction']['mixed']['tp']=2
        tests={k:dict(tp=1,p=.049) for k in audit.ARMS}
        def check():return audit.gate(scores,d,tests,True)
        self.assertTrue(all(check().values()))
        tests['permuted']['tp']=0;tests['original']['p']=.05;d['unstrat']['mixed']['tp']=2
        scores['direction']['f1'][2]=.499;scores['write']['equal_tp']=[9,2]
        self.assertEqual({k for k,v in check().items() if not v},{'specific','prefix','mixed','reason','write'})

    def test_mirror_and_correct_harm_partition(self):
        y=self.data;cos=np.random.default_rng(36).uniform(-1,1,(len(y),2,4))
        mirrored=cos[:,0][:,[0,1,3,2]];cos[:,1]=mirrored
        ans=audit.geometry(cos,y);z=cos[:,0,2:4];on=r.codes(torch.tensor(y)).numpy()[:,2:4]>0
        self.assertAlmostEqual(ans['reported_gap'],z[on&y[:,2:4]].mean()-z[on&~y[:,2:4]].mean())
        x=y[:,:4];a=x.copy();a[:20]=~x[:20];b=x.copy();b[16:28]=~x[16:28]
        tally=audit.tally(x,a,b,np.ones_like(x))
        self.assertEqual((tally['fix'],tally['harm'],tally['net']),(64,32,32))

    def test_between_and_within_are_not_the_same(self):
        def cols(values):return np.repeat(np.asarray(values)[:,None],4,axis=1)
        truth=cols([False,True,False,True]);old=cols([True,False,True,False]);codes=cols([0,0,1,1])
        # Both groups would gain one TP with their old quotas, but the new top two are in group 1.
        row=audit.quota_flow(cols([0.,1.,2.,3.]),old,truth,codes)
        self.assertEqual(row['global_gain'],[1]*4);self.assertEqual(row['within'],[2]*4)
        self.assertEqual(row['between'],[-1]*4);self.assertEqual(row['rows']['0']['moved'],[-1]*4)
        bits=self.data;np.testing.assert_array_equal(audit.roles(bits),r.codes(torch.tensor(bits)).numpy())
        rng=np.random.default_rng(34);z={k:rng.normal(size=bits.shape) for k in ('original','direction')}
        local={k:v[:,:4] for k,v in z.items()};out=audit.trace_gain(bits,z,local,np.zeros(25))
        self.assertEqual(out['direction']['message_delta'],[0]*4)
        self.assertEqual(out['original']['flow']['annotation']['within'],[0]*4)

    def test_prior_and_ownership(self):
        y=self.data;x=r.codes(torch.tensor(y)).numpy();n=np.asarray(self.stats['counts'])
        for j,mask in enumerate((x==0,x>0,x>=2,x%2==1,np.ones_like(x,bool))):
            for bit in (0,1):
                freq=(mask&(y[:,:4]==bit)).sum(0);freq[2:]=freq[2:].sum()
                np.testing.assert_array_equal(freq,n[:,j,bit])
        self.assertEqual(self.stats['beta'][2],self.stats['beta'][3]);self.assertFalse(self.stats['valid'][0][2])
        np.testing.assert_array_equal(r.codes(torch.tensor(y[:,r.old.dual.FLIP])),x[:,[0,1,3,2]])

    def test_donor_respects_class_label_view(self):
        y=torch.tensor(self.data[:30]);y=torch.cat((y,y[:,r.old.dual.FLIP]));g=torch.arange(30).repeat(2)
        code=r.codes(y);perm=r.permute(code,y[:,:4],g)
        self.assertGreater(int((perm!=code).sum()),20);torch.testing.assert_close(perm[30:],perm[:30,[0,1,3,2]])
        for k in range(4):
            for bit in (0,1):
                sub=y[:30,k]==bit
                torch.testing.assert_close(perm[:30,k][sub].sort().values,code[:30,k][sub].sort().values)

    def test_factual_derivative_and_angular_path(self):
        p=SimpleNamespace(mod=SimpleNamespace(addon=demand,exchange=exchange),risk=r.tensors(self.stats,'cpu'))
        f=demand.Field(exchange.Field(torch.full((25,),.25),torch.ones(16)/16,polarities()))
        h=nn.ModuleDict(dict(field=f,detail=r.old.Witness()));raw=torch.randn(6,144,25,1152)
        y=torch.tensor(self.data[:3]).float();y[:,0]=1;y[:,4]=torch.tensor([1.,0.,1.]);y[:,2]=torch.tensor([1.,0.,0.])
        y=torch.cat((y,y[:,r.old.dual.FLIP]));g=torch.arange(3).repeat(2)
        ref=r.align.objective(p,h,raw,y,g,'write',390,False)[0]
        expected=torch.autograd.grad(ref,list(h.parameters()),allow_unused=True)
        for arm in r.ARMS:
            h.zero_grad(set_to_none=True);loss,stats,_=r.objective(p,h,raw,y,g,arm,True,True);loss.backward()
            self.assertTrue(torch.isfinite(loss));self.assertIsNotNone(h['detail'].aq.grad)
            if arm=='write':
                torch.testing.assert_close(loss,ref,rtol=0,atol=0)
                for a,b in zip(h.parameters(),expected):torch.testing.assert_close(a.grad,b,rtol=0,atol=0)
            if arm in r.DIR:
                self.assertLess(stats['radial'],1.e-5);self.assertFalse(stats['leak']);self.assertGreater(stats['path_ratio'],0.)
        pars=[torch.zeros((12,2),dtype=torch.double),torch.ones((12,2),dtype=torch.double)]
        d=trial.observe(p,h,raw,pars,True);v=d['views'];dx=d['delta']
        spec=dict(groups=grammar(self.data)[:2],edges=(f.signs*torch.nn.functional.softplus(f.factor)).detach().numpy(),
                  prior=f.prior.numpy(),reflect=r.old.dual.FLIP,mirror=.25)
        a=trial.run4.axis.read(v[:,0],v[:,1],spec);a[:,13:]+=offset(v,spec,dx)
        np.testing.assert_allclose(a,trial.replay(v,dx,spec),atol=1.e-12,rtol=0)


if __name__=='__main__':unittest.main()

import copy
import math
import unittest
import numpy as np
import ci33_svtrain_verify as audit
from ci33_svtrain_coverage import opportunities
from ci33_source_overlap import sign_test, overlap


class TestSVTrain(unittest.TestCase):
    def test_constant_class_and_scene_prior_cannot_solve_reversals(self):
        y=np.zeros((24,25),bool);y[:,0]=True
        y[::2,4]=True;y[1::2,5]=True
        bias=np.arange(21)[None,:]+np.arange(24)[:,None]
        r=audit.comparisons(y,np.arange(24)//2,dict(prior=bias,seen=bias+y[:,4:],wrong=bias-y[:,4:]))
        self.assertEqual(r['eligible_labels'],[4,5])
        self.assertEqual(r['buckets'][0]['n'],132)
        self.assertEqual([s['macro'] for s in r['scores'].values()],[.5,1.,0.])

    def test_mirror_and_per_class(self):
        rng=np.random.default_rng(113)
        y=rng.random((180,25))<.30
        # The native view is uninformative, so restoring the mirrored indices is necessary.
        v=np.zeros((len(y),2,21));v[:,1]=y[:,audit.dec.PI[4:]]
        addr=np.full(v.shape,48,np.uint8)
        self.assertEqual(audit.visual_scores(v,addr,y)['mean'],1.)
        v[:,1]=v[:,1,audit.dec.SIDE]
        self.assertLess(audit.visual_scores(v,addr,y)['mean'],.9)
        addr[6,1,20]=49
        with self.assertRaises(ValueError):audit.visual_scores(v,addr,y)

    def test_prefix_and_no_signal(self):
        self.assertEqual(sign_test(np.array([1,-1,0]),np.array([1,1,2]))['p'],1.)
        y=np.zeros((9,25),bool); y[1,0]=True;y[3,1]=True
        z=np.full(y.shape,-2.);z[0,0]=1.
        v=z.copy();v[1,0]=4.
        r=overlap(y,np.arange(len(y)),z,v,v,np.zeros(25))
        self.assertEqual(r['quota']['action']['gain']['shared'],1)
        self.assertEqual(r['quota']['action']['delta']['tp'],0)
        self.assertEqual(r['fixed']['action']['delta']['p'],1.)

    def test_existing_vs_new_positive(self):
        y=np.zeros((3,25),bool);y[0,4:7]=True
        result=opportunities(y,np.arange(3))
        self.assertEqual(result['cross'][0],2)
        self.assertEqual(result['within'][0],0)
        y[0,6]=False
        result=opportunities(y,np.zeros(3))
        self.assertEqual(result['new_positive'][0],1)
        self.assertEqual(result['within_negative'][2],2)

    def test_journal_rejects_corruption(self):
        history=[dict(epoch=i,n=11646,step=389*i,order=str(i),pairs=[i]*25) for i in range(1,5)]
        events=[dict(event='init',identity=audit.ID)]
        for i,r in enumerate(history):
            events.append(dict(event='coverage',totals={k:r['pairs'] for k in audit.ARMS} if i else {},**r))
        for t in sorted({*range(100,1557,100),*[389*i+1 for i in range(4)],*[389*i for i in range(1,5)]}):
            r=t/1556.
            events.append(dict(event='update',step=t,epoch=(t-1)//389+1,n=min(11646,((t-1)%389+1)*30),
                               lr=.00075*min(1.,r/.08)*(.55+.45*math.cos(math.pi*max(0.,r-.08)/.92)),objective=[1.]*6))
        for t in (1,390,584,1200):
            d={k:dict(active=10,shortcut=False,kv=1.,bias=1.,pos=1.,budget=True,pairs=21,per_reason=[1]*21)
               for k in audit.ARMS}
            d['original']={'max_error':0.}
            events.append(dict(event='probe',stats=d,step=t))
        for n in (30,900,1800,2700,3124):events.append(dict(event='eval',n=n))
        events.append(dict(event='complete',scores={},digest='ok'))
        end=dict(scores={},files={'pred.npz':'ok'})
        audit.journal(events,history,end)
        for mutation in ['omit','shortcut','donor','coverage','warmup']:
            bad=copy.deepcopy(events)
            if mutation=='omit':bad.pop(6)
            if mutation=='shortcut':bad[-7]['stats']['svcc']['shortcut']=True
            if mutation=='donor':bad[-7]['stats']['source']['active']=9
            if mutation=='coverage':bad[1]['n']-=1
            if mutation=='warmup':bad[5]['objective'][1]+=.1
            with self.assertRaises(ValueError):audit.journal(bad,history,end)

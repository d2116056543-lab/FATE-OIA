"""Verify one-checkpoint RGB deployment against the algebraic intervention, including every bit."""
import argparse
import json
from pathlib import Path
import numpy as np
from ci33_mass import readout,b,source,restore
from ci33_full_verify import check_inputs,RUN


def verify(data,root):
    meta,done=[b.read(root/k) for k in ('manifest.json','COMPLETE.json')]
    b.check(meta['checkpoint']==done['checkpoint']==b.audit.sha(root/'ci33_mass.pth') and not meta['independent_test']
            and done['manifest']==b.audit.sha(root/'manifest.json') and done['sha']==b.audit.sha(root/'pred.npz')
            and all(b.audit.sha(Path(__file__).with_name(k))==v for k,v in meta['code'].items()) and
            done['n']==meta['n']==4572 and not list(root.glob('*.part')),'Checkpoint or replay changed')
    logs=[json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    b.check([(r['event'],r.get('n')) for r in logs]==[('init',None)]+[('rgb',i) for i in [5,*range(500,4572,500),4572]]+
            [('complete',None)] and logs[0]['checkpoint']==meta['checkpoint'] and logs[-1]['sha']==done['sha'],'Coverage')
    m,y,g,names,*_=check_inputs(data,data/RUN);tau=np.asarray(m['tau']);src=data/'ci33_bpe_transfer01'
    spec=b.read(src/'manifest.json')['spec'];_,params=source(data)
    b.check(b.audit.sha(src/'pred.npz')==b.read(src/'verified.json')['prediction_sha'],'Intervention trace changed')
    with np.load(src/'pred.npz',allow_pickle=False) as ref,np.load(root/'pred.npz',allow_pickle=False) as pred:
        np.testing.assert_array_equal(names,ref['names']);np.testing.assert_array_equal(names,pred['names'])
        b.check(set(pred.files)=={'names','bits','z'} and pred['bits'].dtype==bool,'Deployment archive')
        delta=restore(ref['inside'],ref['outside'],params)['side_reason']
        views=ref['views'];expected,err=readout(views,spec,delta);z=pred['z'];bits=pred['bits'];base=expected['live']
    np.testing.assert_allclose(z,expected['conserved'],rtol=0,atol=2.e-12)
    np.testing.assert_array_equal(bits,b.dec.sigmoid(z)>=tau)
    np.testing.assert_array_equal(bits,expected['conserved']>=b.dec.logit(tau))
    # BLAS and the joint marginal projection depend on batch shape at machine precision.
    # Require exact untouched logits with the deployment batch; retain the whole-file check above.
    b.check(meta['batch']==5,'Deployment batch drift')
    same=np.concatenate([b.axis.read(a[:,0].astype(float),a[:,1].astype(float),spec)
                         for a in (views[i:i+5] for i in range(0,len(views),5))])
    np.testing.assert_array_equal(z[:,:13],same[:,:13])
    np.testing.assert_array_equal(same>=b.dec.logit(tau),base>=b.dec.logit(tau))
    with np.load(data/RUN/'epoch_12.npz',allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref['pred'],base>=b.dec.logit(tau));np.testing.assert_array_equal(bits[:,:13],ref['pred'][:,:13])
    r=b.score(base,{'packed':z},y,g,tau,4000);s=r['scores']['packed'];checks=b.read(data/'ci33_mass01.json')['parts']['development']
    b.check(b.count(y,bits)==s['f1']==checks['scores']['conserved']['f1'] and s['equal_tp']==checks['scores']['conserved']['equal_tp'],'Metric mismatch')
    changed=bits!=(base>=b.dec.logit(tau));q=(b.fixed_volume(z,base>=b.dec.logit(tau))&y).astype(int)
    before=(base>=b.dec.logit(tau))&y
    r.update(checkpoint=meta['checkpoint'],prediction=done['sha'],rows=len(y),bits=int(y.size),prefixes=len(set(g)),
             max_abs=float(abs(z-expected['conserved']).max()),mass_error=err,bit_mismatch=0,
             batch_ref_max=float(abs(same-base).max()),untouched_exact=int(same[:,:13].size),
             action_changed=int(changed[:,:4].sum()),reason_changed=int(changed[:,4:].sum()),
             by_label=(q-before).sum(0).tolist(),action_met=bool(s['f1'][0]>=.76),independent_test=False,
             verifier=b.audit.sha(Path(__file__)),scope='Fixed full RGB checkpoint with pilot-derived scalar readout. '
             'Developed after reviewing the same development split. Not an independent generalization estimate.')
    print('verified',s['f1'],s['equal_tp'],s['corrected'],s['harmed'],r['max_abs'],r['bits']);return r


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    a=ap.parse_args();b.audit.save(a.root/'verified.json',verify(a.data,a.root))

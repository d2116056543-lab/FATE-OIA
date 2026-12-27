"""Diagnose replay drift; a sensitivity check must never substitute for exact replay."""
import argparse
from pathlib import Path
import json
import numpy as np
import ci30_audit as audit
import ci30_predicate as dec
import ci33_axis as axis


def run(data):
    retry=data/'ci29_ci33nullretry01';old=data/'ci29_ci33fine01';inc=data/'ci29_ci33increment01'
    read=lambda p:json.loads(p.read_bytes())
    m=read(retry/'manifest.json');s=m['spec'];tau=np.array(s['tau']);e=read(retry/'alignment.json')
    assert e['changed_bits']==0 and e['names_equal'] and e['labels_equal'] and m['recovered_from']==e['source']
    for p in (old,inc):assert audit.sha(p/'pred.npz')==read(p/'COMPLETE.json')['files']['pred.npz']
    assert audit.sha(retry/'probe.pth')==m['frozen_sha']
    with np.load(old/'pred.npz',allow_pickle=False) as o, np.load(inc/'pred.npz',allow_pickle=False) as i, \
            np.load(retry/'diagnostic_only.npz',allow_pickle=False) as d:
        for k in ('tau','names','y'):
            np.testing.assert_array_equal(o[k],i[k]);np.testing.assert_array_equal(o[k],d[k])
        ref=np.stack([o['paired_native'],o['paired_flip']],1);v=d['views'];y=d['y'];n=d['names']
        g=np.array([Path(a).stem.split('_')[0] for a in n]);j=d['donor']
        assert len(y)==3124 and len(set(g))==1941 and (g[j]!=g[:,None]).all() and d['valid'].all()
        def decode(t):return axis.read(t[:,0],t[:,1],s)
        a=decode(ref);b=decode(v);base=dec.sigmoid(a)>=tau;err=abs(ref-v)
        np.testing.assert_array_equal(base,dec.sigmoid(b)>=tau)
        assert abs(a-b).max()==e['max_logit'] and (err!=0).any((1,2)).sum()==e['rows']
        def deviations(t):return dict(mean=float(t.mean()),peak=float(t.max()),changed=int((t>0).sum()))
        res=dict(original_to_retrained=deviations(abs(ref-i['original_views'])),
                 retrained_to_replay=deviations(abs(i['original_views']-v)),action=deviations(err[:,:,:4]),
                 reason=deviations(err[:,:,4:]),mismatch_by_class=(err>0).sum((0,1)).tolist(),
                 no_exact_replay=True,independent_test=False,n=len(y),groups=len(set(g)),fit=11646,
                 correction_archive=audit.sha(retry/'diagnostic_only.npz'),outside=d['outside'].mean(0).tolist(),
                 weights=m['weights'],source=m['identity'],code=audit.sha(Path(__file__)),arms={})
        for k in ['baseline',*m['arms']]:
            u=d[k] if k!='baseline' else np.zeros((len(y),4));assert np.isfinite(u).all()
            preds=[];row={}
            for key,x in [('archived',a),('replayed',b)]:
                q=x.copy();q[:,:4]+=u;pr=dec.sigmoid(q);bits=pr>=tau;preds.append(bits)
                stat=audit.evaluate(y,bits,pr,base)
                row[key]={t:stat[t] for t in ('f1','equal_tp','corrected','harmed')}
                row[key]['per_action_tp']=stat['per_label']['equal_tp'][:4]
            row['decision_difference']=int((preds[0]!=preds[1]).sum());res['arms'][k]=row
        return res


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True)
    print(json.dumps(run(ap.parse_args().data),allow_nan=False))

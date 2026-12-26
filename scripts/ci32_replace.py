"""Pilot only: replace a signed reason message once, without an action feedback loop."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def replace(base, raw_reason, updated, edges):
    # The archived reason includes a reverse action message. Its difference
    # cancels that term, preserving only the image-derived update.
    d = updated - base[:, 4:]
    gain = np.logaddexp(0., raw_reason+d) - np.logaddexp(0., raw_reason)
    # Match the reduction order even when the control permutes columns.
    contributions=gain[:,None,:]*np.ascontiguousarray(edges)[None,:,:]
    return np.c_[base[:, :4]+contributions.sum(-1), updated]


def run(root, snapshot):
    sys.path.insert(0, str(snapshot.resolve()))
    import ci30_audit as audit
    from ci30_predicate import signed_readout, sigmoid, SIDE
    read = lambda p: json.loads(p.read_bytes())
    meta, end = (read(root/k) for k in ('manifest.json', 'COMPLETE.json'))
    audit.require(meta['mode']=='pilot' and meta['reader']=='ci32_roles' and meta['parent']==audit.PILOT,
                  'Never use development test in this screen')
    audit.require(end['exact'] and end['identity']==meta['identity'] and end['n']==3124 and
                  audit.sha(root/'pred.npz')==end['files']['pred.npz'], 'Bad archive')
    for k in ('ci30_predicate.py','ci30_audit.py'):
        audit.require(audit.sha(snapshot/k)==meta['source'][k], 'Source drift')
    ref=root.parent/'ci29_single_pilot01'/'outer.npz'
    audit.require(audit.sha(ref)=='2c63063d2d45642fd87c355ee2d7f084bbc89e097497fb6bf98e0737c38041ae','Wrong split')
    with np.load(ref,allow_pickle=False) as original, np.load(root/'pred.npz',allow_pickle=False) as saved:
        for k in ('y','names','tau'): np.testing.assert_array_equal(original[k],saved[k])
        y,tau,groups=original['y'].astype(bool),original['tau'],original['group']
        w=np.asarray(meta['edges'])
        args=(original['z'],original['flip'],w,meta['prior'])
        base=signed_readout(*args)
        np.testing.assert_array_equal(base,saved['baseline'])
        reason=signed_readout(*args,mode='mirror_only')[:,4:]
        np.testing.assert_array_equal(replace(base,reason,base[:,4:],w),base)
        scores={'baseline':base}
        for k in ('real','plain','shuffled','no_flow'):
            scores[k]=replace(base,reason,saved[k][:,4:],w)
        scores['wrong_side']=replace(base,reason,saved['real'][:,4:],w[:,SIDE])
        scores['reason_only']=saved['reason_only']
        np.testing.assert_array_equal(scores['real'][:,4:],scores['reason_only'][:,4:])
        np.testing.assert_array_equal(scores['wrong_side'][:,:2],scores['real'][:,:2])
    preds={k:sigmoid(x)>=tau for k,x in scores.items()}
    table={k:audit.evaluate(y,preds[k],sigmoid(x),preds['baseline']) for k,x in scores.items()}
    for k,v in table.items():
        if k!='real': v['real_minus_this_ci']=audit.bootstrap(y,[preds[k],preds['real']],groups,4000)[0]
        print(k, np.round(v['f1'],6),np.round(v['mAP'],6),v['equal_tp'],v['corrected'],v['harmed'],flush=True)
    r=table['real']
    passes=all(r['f1'][0]>table[k]['f1'][0] and r['mAP'][0]>table[k]['mAP'][0] and
               r['equal_tp'][0]>table[k]['equal_tp'][0] for k in ('baseline','plain','shuffled','wrong_side'))
    passes=bool(passes and r['f1'][2]>=table['baseline']['f1'][2] and r['corrected'][0]>r['harmed'][0])
    audit.save(root/'replacement.json',dict(run=meta['identity'],n=len(y),pilot_only=True,passes=passes,
               script=audit.sha(Path(__file__)),source=end['files']['pred.npz'],scores=table))
    print('CHECKED',passes,audit.sha(root/'replacement.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('root','snapshot'): ap.add_argument('--'+k,type=Path,required=True)
    run(**vars(ap.parse_args()))

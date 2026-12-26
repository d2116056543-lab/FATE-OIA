"""Separate proposal supply, selection errors, and ranking on the same near-tie pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
import ci30_audit as audit
from ci30_predicate import logit, sigmoid
from ci32_rank import pairs, LABELS


def pair_stats(m, y, groups, updates):
    a,b=pairs(y,m,groups)
    keep=(np.abs(m.ravel()[a])<1.) & (np.abs(m.ravel()[b])<1.)
    a,b=a[keep],b[keep]
    def rate(v): return float(.5+.5*np.sign(v.ravel()[a]-v.ravel()[b]).mean())
    return dict(n=len(a),unique_images=len(np.unique(np.r_[a,b]//2)),parent=rate(m),
                delta={k:rate(v) for k,v in updates.items()},joint={k:rate(m+v) for k,v in updates.items()})


def moves(y,base,after,plain):
    right=after==y; edit=base!=after
    fixed=edit & right; broken=edit & ~right
    ceiling=np.where(fixed,after,base)
    def tasks(x): return [int(x[:,:4].sum()),int(x[:,4:].sum())]
    def tally(arm): return audit.score((y&arm).sum(0),y.sum(0)+arm.sum(0)).tolist()
    return dict(oracle_only=tally(ceiling),rescued_fn=tasks(fixed&y),removed_fp=tasks(fixed&~y),
                added_fn=tasks(broken&y),added_fp=tasks(broken&~y),
                unique_fixes_vs_plain=tasks(fixed&(plain==base)),unique_harms_vs_plain=tasks(broken&(plain==base)),
                gain_vs_plain=tasks(right & (plain!=y)),loss_vs_plain=tasks(~right & (plain==y)))


def run(root):
    end=json.loads((root/'COMPLETE.json').read_bytes())
    for k in ('edits.npz','pred.npz'):
        audit.require(audit.sha(root/k)==end['files'][k], 'Corrupt '+k)
    with np.load(root/'pred.npz',allow_pickle=False) as z, np.load(root/'edits.npz',allow_pickle=False) as e:
        y=z['y']; tau=z['tau']; base=z['baseline']; names=z['names']
        groups=np.array([s.split('_')[0] for s in names])
        audit.require(len(set(names))==len(y)==end['n'] and y.dtype==bool and set(e.files)==set(end['scores']),'Rows')
        bits=sigmoid(base)>=tau; plain=sigmoid(z['plain'])>=tau
        deltas={}; ledger={}
        for k in e.files:
            p=z[k]; b=sigmoid(p)>=tau
            np.testing.assert_array_equal(np.packbits(b^bits,axis=1),e[k])
            metrics=audit.evaluate(y,b,sigmoid(p),bits)
            for tag in metrics: audit.require(metrics[tag]==end['scores'][k][tag], 'Score mismatch '+k+'/'+tag)
            if k not in ('off','action_only','reason_only','baseline'):
                deltas[k]=p-base; ledger[k]=moves(y,bits,b,plain)
        pairs_by_task={k:pair_stats(base[:,ix]-logit(tau[list(ix)]),y[:,ix],groups,
                                      {name:v[:,ix] for name,v in deltas.items()}) for k,ix in LABELS.items()}
    result=dict(run=end['identity'],pred=end['files']['pred.npz'],script=audit.sha(Path(__file__)),
                near=pairs_by_task,edits=ledger,oracle_uses_truth=True)
    audit.save(root/'diagnostic.json',result)
    print('turn',pairs_by_task['turn'],flush=True)
    print('real',ledger['real'],flush=True)
    print('CHECKED',audit.sha(root/'diagnostic.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    run(**vars(ap.parse_args()))

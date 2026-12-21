"""Where did same-read, two-label evidence disappear? Offline diagnostic only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def effect(y,p,actual,control,cut,grant,approved):
    if (p.ndim!=2 or p.shape[1]!=2 or not len(p) or
            any(x.shape!=p.shape for x in [y,actual,control,cut,approved]) or
            grant.shape!=(len(p),) or not np.isin(y,[0,1]).all() or
            not np.isfinite(p+actual+control+cut).all() or
            ((p<=0)|(p>=1)|(cut<=0)|(cut>=1)).any()):
        raise ValueError('Invalid paired evidence')
    z = np.log(p)-np.log1p(-p)
    threshold = np.log(cut)-np.log1p(-cut)
    side = p>=cut
    crosses = (z+actual>=threshold)!=side
    truth = y.astype(bool)
    good = (2.*truth-1)*actual>0
    wins = (2.*truth-1)*(actual-control)>0
    both = lambda mask: mask.all(1)
    def loss(x):
        return np.logaddexp(0.,x*(1-2.*truth))
    self_gain = loss(z)-loss(z+actual)
    other_gain = loss(z+control)-loss(z+actual)
    errs = side!=truth
    eligible = np.ones(len(y),dtype=bool)
    cases = dict(planned=eligible,granted=grant,neither_wrong=~errs.any(1),
                 only_action_wrong=errs[:,0]&~errs[:,1],only_reason_wrong=~errs[:,0]&errs[:,1],
                 both_wrong=both(errs),both_directed=both(good),both_controlled=both(good&wins),
                 both_cross=both(crosses),both_cross_granted=both(crosses)&grant,
                 both_approved=both(approved),neither_approved=~approved.any(1))
    if (both(approved)&~grant).any() or (approved&~crosses).any():
        raise ValueError('Observed write incompatible with logged proposals')
    def row(m):
        res = dict(n=int(m.sum()))
        if not m.any():
            return res
        res.update(both_need_change=int(both(errs)[m].sum()),cross=crosses[m].sum(0).tolist(),
                   both_cross=int(both(crosses)[m].sum()),both_directed=int(both(good)[m].sum()),
                   both_controlled=int(both(good&wins)[m].sum()),
                   controlled_needs_both=int(both(good&wins&errs)[m].sum()),
                   controlled_needs_one=int((both(good&wins)&(errs.sum(1)==1))[m].sum()),
                   both_granted=int(grant[m].sum()),both_approved=int(both(approved)[m].sum()),
                   both_correct_edits=int(both(crosses&errs)[m].sum()),
                   pair_mean_bce_drop=self_gain[m].mean(0).tolist(),
                   pair_mean_bce_advantage_vs_wrong=other_gain[m].mean(0).tolist(),
                   mean_abs_delta=abs(actual[m]).mean(0).tolist(),
                   mean_abs_margin=abs(z-threshold)[m].mean(0).tolist())
        return res
    return {k:row(v) for k,v in cases.items()}


def run(root,dest):
    if dest.exists() or root.resolve() in dest.resolve().parents:
        raise ValueError('Fresh output outside run required')
    finished = json.loads((root/'FINISHED.json').read_bytes())
    score = finished['score']
    summary = json.loads((root/'interventions.json').read_bytes())
    path = root/'test/audit_best.npz'
    with np.load(path,allow_pickle=False) as z:
        names = z['names'].tolist()
        if (len(names)!=len(set(names)) or len(names)!=4572 or
                hashlib.sha256(json.dumps(names,sort_keys=True).encode()).hexdigest()!=score['order_hash'] or
                not np.array_equal(z['p']>=z['tau'],z['b']) or not np.array_equal(z['arm_live'],z['p'])):
            raise ValueError('Test endpoint mismatch')
        used = z['pair_eligible']
        idx = z['labels'][used]
        if not ((idx[:,0]>=0)&(idx[:,0]<4)&(idx[:,1]>=4)&(idx[:,1]<25)).all():
            raise ValueError('Invalid paired label IDs')
        pick = lambda k:np.take_along_axis(z[k][used],idx,1)
        accepted = pick('r0_approved')
        if not np.array_equal(accepted.all(1),z['pair_accepted'][used]):
            raise ValueError('Approval mismatch')
        results = effect(pick('y'),pick('orig'),z['pair_actual'][used].astype(float),
                         z['pair_control'][used].astype(float),z['tau'][idx],z['pair_granted'][used],accepted)
    prior = summary['first_proposal_diagnostic']
    row = results['planned']
    for key,k in [('n','eligible'),('both_approved','both_approved'),('both_granted','both_granted'),
                  ('both_directed','both_point_to_truth'),('both_controlled','both_conditions')]:
        if row[key]!=prior[k]:
            raise ValueError('Diagnostic mismatch: '+key)
    out = dict(experiment=finished['identity'],model=finished['policy_digest'],archive=hashlib.sha256(path.read_bytes()).hexdigest(),
               scope='First planned pair only. Counterfactual pre-grant logits; no refitting. '
                     'Signed proposals or lower log loss do not prove shared final dependence.',results=results)
    with dest.open('x',encoding='utf8') as f:
        json.dump(out,f,allow_nan=False,indent=2)
    print('PAIR_GAP',row,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    run(**vars(parser.parse_args()))

"""Enumerate every mirror- and owner-preserving lateral 3+3 partition, on fit only."""
import argparse
import itertools
from pathlib import Path
import numpy as np
from ci33_moments import population
from ci30_audit import save, sha


def analyze(y):
    assert y.dtype == bool and y.shape == (11646,25)
    pairs = [(j,j+3) for j in (13,14,15,19,20,21)]
    rates = y.astype(float).mean(0)
    counts = np.asarray([int(y[:,p].sum()) for p in pairs])
    co = np.array([[(y[:,j] & y[:,side]).sum() for j,side in zip(pair,(2,3))] for pair in pairs])
    true = (3,4,5); expected = counts[list(true)].sum(); rows = []
    for ids in itertools.combinations(range(len(pairs)),3):
        labels = sorted(i for k in ids for i in pairs[k]); pos = int(y[:,labels].sum())
        by_owner = y[:,[pairs[i] for i in ids]].sum(axis=(0,1))
        assert pos == sum(counts[list(ids)]) == by_owner.sum()
        rows.append(dict(negative=labels, positive_events=pos, events_by_owner=by_owner.tolist(),
                         switched_pairs=len(set(ids)-set(true)), gap=int(expected-pos),
                         normalized_gap=float((expected-pos)/len(y)),
                         compatible_rate=float(co[list(ids)].sum()/pos)))
    rows.sort(key=lambda x:abs(x['gap']))
    assert len(rows) == 20 and rows[0]['negative'] == list(range(19,25))
    assert rows[1]['negative'] == [14,17,19,20,22,23] and rows[1]['gap']>0
    assert max(counts[:3]) < min(counts[3:])
    # Counts can be balanced in a loss, but not by any hard permutation of these pairs.
    return dict(n=len(y), columns='0-based, four actions first', pairs=pairs, pair_positives=counts.tolist(),
        per_label_positive=y.sum(0).tolist(), action_given_pair=(co.sum(1)/counts).tolist(),
        pair_prevalence=(counts/(2*len(y))).tolist(), min_swapped_event_gap=rows[1]['gap'],
        gap_relative_to_true=float(rows[1]['gap']/expected), control=rows[1], partitions=rows,
        true_is_unique_maximum=True, positive_rate_gap_per_slot=rows[1]['normalized_gap']/6,
        support_max=float(rates[13:19].max()), restriction_min=float(rates[19:].min()),
        warning='Frequency and lateral polarity are perfectly rank-separated here. Discrete sham is not frequency-matched.')


if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);d=ap.parse_args().data
    result=analyze(population(d,'outer'));result['source']=sha(Path(__file__))
    save(d/'ci33_role_balance.json',result)
    print({k:v for k,v in result.items() if k!='partitions'})

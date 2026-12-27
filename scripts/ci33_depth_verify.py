"""Frozen depth audit: re-read thresholds, recompute scores and paired controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from ci33_ground_verify import audit, axis, check, dec, digest, read
from ci33_lift_verify import archive
from ci33_mir_cond import test_delta
from ci33_sbef_verify import concordance, probe_ledger
from ci33_verify import score


ID = '3aa63169d775d4f7800ec89b5dac2dc89042f9afd0fd0545b0b6ce0c0102fe39'
ARMS = ('transfer', 'wrong', 'shift', 'self', 'old', 'direct', 'cls', 'scene')
CONTROLS = ('wrong', 'shift', 'self', 'old')


def verify_files(data, root):
    m = read(root/'manifest.json')
    end = read(root/'COMPLETE.json')
    parent = data/'ci33_lift01'
    check(m['identity'] == end['identity'] == ID == digest({k:v for k,v in m.items() if k != 'identity'}), 'Run hash')
    check(m['parent'] == audit.sha(parent/'COMPLETE.json') and all(
        m[k] == read(parent/'manifest.json')[k] for k in ('backbone', 'weight')), 'Checkpoint')
    check(all(audit.sha(Path(__file__).with_name(k)) == v for k,v in m['code'].items()), 'Code change')
    check(not list(root.glob('*.part')) and not list(root.glob('*.incoming')), 'Incomplete output')
    events = [json.loads(s) for s in (root/'events.jsonl').read_bytes().splitlines()]
    check(events[0]['identity'] == events[-1]['identity'] == ID and events[-1]['event'] == 'complete', 'Events')
    expected = [('init', None)]
    result = {}
    for part, n in [('cal', 1312), ('outer', 3124)]:
        expected.extend((part, t) for t in [5, *range(400, n, 400), n])
        ref = archive(data, parent, part)
        record = end['results'][part]
        file = root/(part+'.npz')
        check(record['n'] == len(ref['names']) == n and record['exact'] and audit.sha(file) == record['sha'], 'Coverage')
        with np.load(file, allow_pickle=False) as f:
            keys = ARMS if part == 'outer' else ()
            check(set(f.files) == {'names', 'live', *keys}, 'Payload')
            np.testing.assert_array_equal(f['names'], ref['names'])
            np.testing.assert_array_equal(f['live'], ref['views']['live'])
            for k in keys:
                v = f[k]
                check(v.shape == (n, 2, 25) and np.isfinite(v).all() and (v.std(0) > 0).all(), 'Probe')
                result[k] = v
        result[part] = ref
    check([(e['event'], e.get('n')) for e in events] == [*expected, ('complete', None)], 'Event order')
    check(not set(result['cal']['group']) & set(result['outer']['group']), 'Source overlap')
    return result, end


def verdict(row, ref, contrasts):
    a, r = row['equal_tp']
    return dict(action=row['f1'][0] > ref[0] and a >= 5,
                reasons=row['f1'][2] > ref[2] and r >= 2,
                controls=all(contrasts[k]['tp'] >= 3 and contrasts[k]['p'] < .05 for k in CONTROLS))


def message(views, edges):
    log_failure = -np.logaddexp(0., views[:, 0, 4:])
    flip = -np.logaddexp(0., views[:, 1, dec.PI[4:]])
    return -np.logaddexp(np.log(.75)+log_failure, np.log(.25)+flip) @ np.asarray(edges).T


def verify(data, root):
    pack, end = verify_files(data, root)
    c, r = pack['cal'], pack['outer']
    y, tau, g = r['y'], r['tau'], r['group']
    origin = r['views']['live'].astype(float)
    live = r['live']
    b = live >= dec.logit(tau)
    decoded, residual, effect = {}, {}, {}
    before = message(origin, r['spec']['edges'])
    for k in ARMS:
        d = 4 * pack[k]
        pair = origin + d
        decoded[k] = axis.read(pair[:, 0], pair[:, 1], r['spec'])
        direct = .75*d[:, 0, :4] + .25*d[:, 1, [0, 1, 3, 2]]
        indirect = message(pair, r['spec']['edges']) - before
        residual[k] = direct + indirect
        effect[k] = dict(direct_mae=float(np.abs(direct).mean()), indirect_mae=float(np.abs(indirect).mean()),
                         indirect_max=float(np.abs(indirect).max()))
        np.testing.assert_allclose(decoded[k][:, :4], live[:, :4] + residual[k], atol=2.e-12, rtol=0.)
    scores = score(live, decoded, y, g, tau, 4000)
    base = scores['baseline']['f1']
    np.testing.assert_allclose(base[::2], [.7541112320177645, .5054743115460918], atol=1.e-12, rtol=0.)
    contrasts = {k: test_delta(y, decoded['transfer'], b, z, g) for k,z in decoded.items() if k != 'transfer'}
    gates = verdict(scores['scores']['transfer'], base, contrasts)
    ledger = {k: probe_ledger(r, z) for k,z in decoded.items()}
    ranks = concordance(c, r, dict(live=live, **residual))
    for k,row in scores['scores'].items():
        z = decoded[k] >= dec.logit(tau)
        hit = (z & y).sum(0)
        f = 2 * hit / np.maximum(1, z.sum(0) + y.sum(0))
        np.testing.assert_allclose(row['f1'][::2], [f[:4].mean(), f[4:].mean()], atol=1.e-12, rtol=0.)
        print(k, np.round(row['f1'][::2], 7), row['equal_tp'], row['corrected'], row['harmed'], ledger[k]['common'])
    scores.update(identity=ID, files=end['results'], verifier=audit.sha(Path(__file__)), n=len(y), groups=len(set(g)),
                  contrasts=contrasts, ledger=ledger, ranks=ranks, effects=effect, gates=gates, eligible=all(gates.values()),
                  scope='Training-side diagnostic. Frozen single head, trace-normalized centered residual probes. '
                        'No development scores, no trained depth routing. Matching the same label quota is diagnostic only. '
                        'The wrong control exchanges groups of different sizes for longitudinal actions. '
                        'Neighbor pairs are dependent. The location control moves addresses, not image contents.')
    print('Contrasts', contrasts, 'gates', gates)
    return scores


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    audit.save(args.root/'verified.json', verify(args.data, args.root))

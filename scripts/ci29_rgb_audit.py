"""Independently verify the paired RGB replay and export metrics in raw BDD-OIA order."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def record(p, content):
    if p.exists():
        check(p.read_bytes() == content, 'Conflicting result: ' + str(p))
    else:
        with p.open('xb') as file:
            file.write(content)


def load(p):
    with np.load(p, allow_pickle=False) as file:
        return {k: file[k] for k in file.files}


def measurement(y, z, threshold):
    pred = z >= threshold
    tp = (y & pred).sum(0)
    fp = (~y & pred).sum(0)
    fn = (y & ~pred).sum(0)
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    ap = []
    for truth, score in zip(y.T, z.T):
        # Aggregate ties by unique score, not the arbitrary sort order of file names.
        _, level = np.unique(-score, return_inverse=True)
        d = np.bincount(level.ravel())
        pos = np.bincount(level.ravel(), weights=truth.astype(float))
        ap.append((pos * (pos.cumsum() / d.cumsum())).sum() / max(1, truth.sum()))
    metrics = []
    for block in (slice(4), slice(4, 25)):
        metrics.extend([f1[block].mean(), 2 * tp[block].sum() / (2 * tp + fp + fn)[block].sum()])
    return pred, dict(tp=tp, fp=fp, fn=fn, f1=f1, ap=np.array(ap)), metrics


def audit(root, grammar, source):
    out = root / 'ci29_dual02'
    margin = root / 'ci29_margin01'
    def read(p):
        return json.loads(p.read_bytes())
    end, meta = [read(out / f) for f in ('COMPLETE.json', 'manifest.json')]
    report = read(margin / 'verified.json')
    arms = read(root / 'ci29_transfer02/verified.json')['arms']
    effect = read(root / 'ci29_effect01/verified.json')
    check(sha(source / 'ci29_effect.py') == effect['script'] and effect['input'] == [report['file'], report['inputs'][3]], 'Effect ledger')
    check(sha(out / 'manifest.json') == end['manifest'] and sha(out / 'pred.npz') == end['file'], 'File identity')
    check(sha(margin / 'paired.npz') == report['file'] == '5e5d73c8073711eef5cd4358b61283d51c4be8f44801b591f2b75c61ae335382', 'Archive identity')
    check(meta['split'] == 'd4b146d47a90cc3c2931facacbda852e295bde06363dc83acf4bcda729ff52b6'
          and meta['old'] == '720cae7af5836921f16599be5d980cf5576772b29ad475b06373b11733122415'
          and meta['decoder'] == '11bf799c83750612cea1b089b548371a5c5af673af474b8a73124e80dac9d821', 'Checkpoints')
    check(meta['mirror'] == meta['old_weight'] == .25 and meta['mode'] == 'full' and
          not any(meta[k] for k in ('labels_in_predict', 'training', 'feature_cache', 'independent_test')), 'Protocol')
    check(all(sha(source / file) == meta['source'][file] for file in ('ci29_dual.py', 'ci29_margin.py', 'ci29_parent.py')), 'Source identity')
    check(end['exact_decisions'] and end['differences'] == [0] * 4 and end['changes'] == 0 and end['max_error'] < 1e-10, 'Replay incomplete')
    logs = [json.loads(line) for line in (out / 'events.jsonl').read_bytes().splitlines()]
    checks = [item for item in logs if item['event'] == 'verification']
    states = [item for item in logs if item['event'] == 'legacy_state']
    check([s['n'] for s in states] == [30, 4572] and end['legacy_state']['aliases'] == 24 and
          end['legacy_state']['canonical'] == meta['old_state'] and end['split_state'] == meta['split_state'] and
          end['backbone'] == meta['public'] and all(s[k] == v for s in states for k, v in end['legacy_state'].items()), 'State drift')
    check(logs[0]['event'] == 'start' and logs[-1]['event'] == 'complete' and
          [i['n'] for i in checks] == [30, *range(600, 4201, 600), 4572] and
          all(i['differences'] == [0] * 4 for i in checks), 'Invalid verification ledger')
    a, r = load(out / 'pred.npz'), load(margin / 'paired.npz')
    check(len(set(a['names'])) == len(a['names']) == end['n'] == meta['n'] == 4572, 'Coverage')
    check(all(np.array_equal(a[k], r[k]) for k in ('names', 'y', 'tau')) and np.array_equal(a['tau'], meta['tau']), 'Panel mismatch')
    y, z, tau = a['y'], a['logits'], a['tau']
    check(y.dtype == bool and y.shape == z.shape == (4572, 25) and np.isfinite(z).all(), 'Output shape')
    check(np.max(np.abs(z - r['rerun'])) == end['max_error'], 'Logits drift')
    cut = np.log(tau) - np.log1p(-tau)
    base, u, old = measurement(y, r['base'], cut)
    live, v, new = measurement(y, z, cut)
    check(np.array_equal(live, a['bits']) and int((live != base).sum()) == end['base_changes'], 'Decisions')
    for metric, reference in [(new, end['metrics']), (new, arms['full']['f1']), (old, arms['base']['f1'])]:
        check(np.allclose(metric, reference, rtol=0, atol=1e-12), 'F1 mismatch')
    for scores, key in ((u, 'base'), (v, 'rerun')):
        ref = report['arms'][key]
        check(all(np.array_equal(scores[k], val) for k, val in ref['counts'].items()), 'Per-label F1 mismatch')
        check(np.allclose(scores['ap'], ref['ap'], rtol=0, atol=1e-12), 'AP mismatch')
    check(np.allclose(v['ap'], arms['full']['ap'], rtol=0, atol=1e-12), 'Intervention reference mismatch')
    check(np.array_equal(v['f1'], effect['arms']['paired']['per_label']) and
          np.array_equal(u['f1'], effect['arms']['base']['per_label']), 'Different effect panel')
    off = np.array(effect['arms']['no_cross']['per_label'])
    check(np.allclose([off[:4].mean(), off[4:].mean()], arms['no_cross']['f1'][::2], rtol=0, atol=1e-12), 'Ablation drift')
    check(sha(grammar) == '6f33bbd27ea6c98c0ac94baa1ff47650142e4af36d409edd4248a7532d594a58', 'Column dictionary')
    with grammar.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    labels = ['Forward', 'Stop', 'Left', 'Right'] + [x['raw_name_at_legacy_slot'] for x in rows]
    check(len(set(labels)) == 25 and all(labels[4 + int(x['maps_to_raw'])] == x['meaning'] for x in rows), 'Raw reason order')
    result = io.StringIO(newline='')
    writer = csv.writer(result)
    comparisons = ['no_cross', 'all_off', 'swap_cross']
    writer.writerow(['task', 'index', 'label', 'support', 'tau', 'corrected', 'harmed'] +
                    [f'{k}_{s}' for k in u for s in ('base', 'dual', 'delta')] + ['f1_no_cross', 'f1_full_minus_no_cross'] +
                    ['ap_full_minus_' + k for k in comparisons])
    gain = ((base != y) & (live == y)).sum(0)
    harm = ((base == y) & (live != y)).sum(0)
    for i, label in enumerate(labels):
        writer.writerow(['act' if i < 4 else 'exp', i if i < 4 else i-4, label, y[:, i].sum(), tau[i], gain[i], harm[i]] +
                        [x for k in u for x in (u[k][i], v[k][i], v[k][i]-u[k][i])] +
                        [off[i], v['f1'][i] - off[i]] + [v['ap'][i] - arms[k]['ap'][i] for k in comparisons])
    summary = dict(rows=len(y), baseline=old, live=new, delta=np.subtract(new, old).tolist(),
                   sha256=end['file'], max_error=end['max_error'], elapsed=logs[-1]['time']-logs[0]['time'],
                   peak_mib=max(x['peak_mib'] for x in checks), independent_test=False)
    for name, s in [('action', slice(4)), ('reason', slice(4, 25))]:
        delta = (v['f1']-u['f1'])[s]
        summary[name] = dict(corrected=int(gain[s].sum()), harmed=int(harm[s].sum()), f1_up=int((delta > 0).sum()),
                             min_leave_one_class_out=float(((delta.sum()-delta)/(len(delta)-1)).min()),
                             ap_up_vs_both=int(((v['ap'][s] > arms['no_cross']['ap'][s]) &
                                                (v['ap'][s] > arms['swap_cross']['ap'][s])).sum()))
    record(out / 'by_class.csv', result.getvalue().encode('utf-8-sig'))
    record(out / 'local_check.json', json.dumps(summary, indent=2, allow_nan=False).encode())
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('grammar', type=Path)
    args = parser.parse_args()
    audit(args.root, args.grammar, Path(__file__).resolve().parent)

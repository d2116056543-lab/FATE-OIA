"""Separate rank failures from score shifts after a frozen predicate intervention."""
import argparse
from pathlib import Path
import numpy as np
import ci33_zero_verify as zero
from ci33_ground_verify import audit, check, dec, auc
from ci33_dpr_verify import error_ledger
from ci32_verify import recount


def fixed_margin(source, reference):
    # Diagnostic only: the target score histogram is known for this evaluation cohort.
    order = np.argsort(-source, axis=0, kind='stable')
    result = np.empty_like(reference)
    np.put_along_axis(result, order, -np.sort(-reference, axis=0), axis=0)
    np.testing.assert_array_equal(np.sort(result, axis=0), np.sort(reference, axis=0))
    return result


def transfer(x, a, b):
    # Per-side empirical transport, fit without labels on the calibration set only.
    y = np.empty_like(x)
    for j in range(x.shape[1]):
        knots, count = np.unique(a[:, j], return_counts=True)
        mid = np.cumsum(count) - (count+1)/2
        ref = np.interp(mid, np.arange(len(b)), np.sort(b[:, j]))
        y[:, j] = np.interp(x[:, j], knots, ref)
    return y


def action(part, spec, index):
    x = part['views'].copy()
    x[:, :, 2:4] = part['action'][:, :, index]
    return dec.signed_readout(x[:, 0], x[:, 1], spec['edges'], spec['prior'])[:, 2:4]


def verify(data, root):
    m = zero.validate(data, root)
    cal, out = [zero.collect(data, root, m, p) for p in ('cal', 'outer')]
    check(not set(cal['g']) & set(out['g']), 'Calibration overlap')
    ref, y, cut = out['z'], out['y'], dec.logit(out['tau'])
    side = slice(2, 4)
    refside = ref[:, side]
    old = ref >= cut
    blank = ~y[:, 13:].reshape(-1, 2, 2, 3).any((1, 3))
    restriction = y[:, 19:].reshape(-1, 2, 3).any(2) & ~y[:, 13:19].reshape(-1, 2, 3).any(2)
    check(blank.sum() == 2903 and restriction.sum() == 3100, 'Wrong slices')

    def row(values):
        z = ref.copy(); z[:, side] = values
        bits = z >= cut
        stats = recount(y, old, bits)
        counts = lambda arr: arr.sum(0).astype(int).tolist()
        change = (bits[:, side].astype(int)-old[:, side].astype(int))*y[:, side]
        a = y[:, side]
        detail = error_ledger(y, ref, z, cut)
        return dict(action=stats['f1'][0], returned=counts(bits[:, side]), delta_tp=counts(change),
                    corrected=stats['corrected'][0], harmed=stats['harmed'][0],
                    silent_delta_tp=counts(change*blank), marked_delta_tp=counts(change*~blank),
                    restriction_fp=detail['restriction']['fp']['after'], silent_fp=detail['silent']['fp']['after'],
                    silent_fn=detail['silent']['fn']['after'], support_fn=detail['support']['fn']['after'],
                    both_fn=detail['both']['fn']['after'],
                    auc=[auc(a[:, j], values[:, j]) for j in range(2)],
                    silent_auc=[auc(a[blank[:, j], j], values[blank[:, j], j]) for j in range(2)])

    base = row(refside); arms = {}
    for i, name in enumerate([*zero.NAMES, 'wrong']):
        a = action(cal, m['spec'], i); x = action(out, m['spec'], i)
        res = dict(native=row(x), rank_only=row(fixed_margin(x, refside)),
                   shift_only=row(fixed_margin(refside, x)), calibrated=row(transfer(x, a, cal['z'][:, side])))
        check(res['rank_only']['returned'] == base['returned'] and
              res['shift_only']['returned'] == res['native']['returned'], 'Unmatched margins')
        arms[name] = res
    return dict(identity=m['identity'], receipt=audit.sha(root/'COMPLETE.json'), verifier=audit.sha(Path(__file__)),
                n=len(y), calibration=len(cal['y']), independent_test=False, base=base, arms=arms,
                scope='Final action ranks only; reasons held fixed. Exact cohort histograms are not deployable. '
                      'No label-dependent threshold fit or change to the original checkpoint.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args(); dest = args.data/'ci29_ci33zero01'
    audit.save(dest/'rank_verified.json', verify(args.data, dest))

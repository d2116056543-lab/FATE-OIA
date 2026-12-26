"""Training-only analysis of whether predicting a teacher delta recovers useful conditional information."""
import argparse
import json
from pathlib import Path
import numpy as np

from ci29_rgb_audit import measurement, record, check, sha, load


def grouped(values):
    return [float(values[:4].mean()), float(values[4:].mean())]


def r2(y, pred):
    return 1.-((y-pred)**2).sum(0)/np.maximum(1.e-12, ((y-y.mean(0))**2).sum(0))


def predictions(b, target, fold):
    """No fit uses the teacher rows in its held group. No true labels are arguments."""
    out = {k: np.zeros_like(b) for k in ('intercept', 'same_score', 'all_scores')}
    for k in range(5):
        idx = fold == k
        x = b[~idx]
        center = x.mean(0)
        mu = target[~idx].mean(0)
        ref = target[~idx]-mu
        x = x-center
        out['intercept'][idx] = mu
        slope = (x*ref).sum(0)/np.maximum(1e-12, (x*x).sum(0))
        out['same_score'][idx] = mu+(b[idx]-center)*slope
        out['all_scores'][idx] = mu+(b[idx]-center)@np.linalg.lstsq(x, ref, rcond=None)[0]
    return out


def matched(scores, base, y, groups, fold, width):
    # Within the same held fold and signed margin bin, compare positives to negatives.
    # Report both task-pooled counts and per-class results. Pairs are not independent.
    total = np.zeros(25, dtype=np.int64)
    right = {k:np.zeros(25) for k in scores}
    for j in range(25):
        bins = np.floor(base[:, j]/width).astype(int)*5+fold
        for key in np.unique(bins[np.abs(base[:, j]) < 1.]):
            sel = (bins == key) & (np.abs(base[:, j]) < 1.)
            pos = np.flatnonzero(sel & y[:, j]); neg = np.flatnonzero(sel & ~y[:, j])
            if not len(pos) or not len(neg):
                continue
            a, b = np.where(groups[pos, None] != groups[neg][None, :])
            total[j] += len(a)
            for name, z in scores.items():
                right[name][j] += (.5+.5*np.sign(z[pos[a], j]-z[neg[b], j])).sum()
    return dict(pairs=total.tolist(), pooled={k:[float(v[s].sum()/max(1,total[s].sum())) for s in
                 (slice(4), slice(4, 25))] for k, v in right.items()}, wins={k:v.tolist() for k,v in right.items()})


def run(root):
    path = root/'pred.npz'
    check(sha(path)=='1e3dd35d71918dfef392c9f3b95be111ff159901e24d2ca069bae9f518641942','Wrong pilot archive')
    a = load(path)
    y, f, g, t, z, tau = [a[k] for k in ('y','fold','group','teacher','base','tau')]
    check(len(set(zip(f, g))) == len(set(g)) == 2424 and len(y) == 2632 and y.dtype==bool,'Group panel')
    b = z-np.log(tau/(1-tau))
    delta = t-b
    maps = predictions(b, delta, f)
    visual, shuffle, truth, _ = np.split(a['mapped'], 4, axis=1)
    maps.update(visual=visual, same_label_shuffle=shuffle, label=truth)
    result = dict(input=sha(path), script=sha(Path(__file__)), train_only=True, scores={},
                  note='The old teacher used these images for calibration. Scores are not held-out benchmark performance.')
    base = b>=0
    for key, corr in {'unchanged':np.zeros_like(b), **maps, 'teacher':delta}.items():
        adjusted = b+.25*corr
        bit, scores, metrics = measurement(y, adjusted, 0.)
        idx = np.argsort(-adjusted, axis=0, kind='stable')
        hit = (np.take_along_axis(y,idx,axis=0)*(np.arange(len(y))[:,None]<base.sum(0))).sum(0)
        diff = hit-(base&y).sum(0)
        rs = grouped(r2(delta, corr))
        result['scores'][key] = dict(delta_r2=rs, map=grouped(scores['ap']), f1=metrics,
                                    same_budget=[int(diff[:4].sum()),int(diff[4:].sum())])
        print(key, 'delta R2', np.round(rs,5), 'mAP', np.round(grouped(scores['ap']),6),
              'F1',np.round(metrics,6), 'matched TP', result['scores'][key]['same_budget'])
    check(np.allclose(result['scores']['visual']['delta_r2'], [.13136003611506075,.1736118123354192]), 'R2 mismatch')
    # Contrast separately fitted maps: the shared negative student term cancels exactly.
    result['teacher_minus_shuffle_r2'] = grouped(r2(t-a['perm'], visual-shuffle))
    result['matched'] = {}
    for width in (.1,.2,.05):
        summary = matched(dict(base=b, teacher=t, visual_delta=visual, shuffle_delta=shuffle,
                               label_delta=truth, score_delta=maps['all_scores'], visual_minus_shuffle=visual-shuffle), b,y,g,f,width)
        result['matched'][str(width)] = summary
        print('width', width, 'pairs', [sum(summary['pairs'][:4]), sum(summary['pairs'][4:])], summary['pooled'])
    print('R2 of paired teacher and matched-shuffle contrast', result['teacher_minus_shuffle_r2'])
    record(root/'signal.json', json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False).encode())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)

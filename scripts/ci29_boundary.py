"""Paired near-threshold discrimination; no score fitting or operating-point selection."""
import argparse
import json
from pathlib import Path
import numpy as np

from ci29_rgb_audit import load, record, check, sha
from ci29_signal import matched


def summarize(y, b, t, g):
    combined = .75*b+.25*t
    result = {}
    for width in (.05, .10, .20):
        audit = matched({'student':b, 'teacher':t, 'combined':combined}, b,y,g,np.zeros(len(y),int),width)
        audit['counts'] = [sum(audit['pairs'][:4]),sum(audit['pairs'][4:])]
        audit['per_class'] = {k:[None if not n else float(w/n) for w,n in zip(v,audit['pairs'])]
                              for k,v in audit['wins'].items()}
        print(width, audit['counts'], audit['pooled'])
        result[str(width)] = audit
    return result


def run(root):
    pilot=root/'ci29_probe01/pred.npz'
    full=root/'ci29_margin01/paired.npz'
    check(sha(pilot)=='1e3dd35d71918dfef392c9f3b95be111ff159901e24d2ca069bae9f518641942' and
          sha(full)=='5e5d73c8073711eef5cd4358b61283d51c4be8f44801b591f2b75c61ae335382','Panel')
    a, h = load(pilot),load(full)
    check(not set(a['names']) & set(h['names']) and np.array_equal(a['tau'],h['tau']),'Name overlap or cuts')
    cut=np.log(h['tau']/(1.-h['tau']))
    b=h['base']-cut
    # Invert the frozen 75:25 mixture. There is no use of y in this reconstruction.
    t=4.*(h['rerun']-cut)-3.*b
    check(np.array_equal(.75*b+.25*t>=0.,h['rerun']>=cut),'Failed reconstruction')
    result = dict(probe=sha(pilot), paired=sha(full), source=sha(Path(__file__)),
                  notes='RGB model scores only, separate populations, descriptive pooled pairs, repeated rows, no tuning.')
    for side,data,student,teacher in [('train_probe',a,a['base']-cut,a['teacher']),('dev',h,b,t)]:
        print(side)
        g=np.unique([Path(n).stem.split('_')[0] for n in data['names']],return_inverse=True)[1].ravel()
        result[side]=summarize(data['y'],student,teacher,g)
    record(root/'ci29_margin01/boundary.json',json.dumps(result,indent=2,allow_nan=False).encode())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)

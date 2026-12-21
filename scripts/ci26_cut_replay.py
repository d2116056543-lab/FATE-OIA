"""Score previously frozen training-only cuts on the whole official test table."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ci26_cut_guard import scores
from ci26_epoch_pairs import verify


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(path, spec, manifest):
    frozen = json.loads(spec.read_bytes())
    rec = json.loads(path.with_suffix('.json').read_bytes())
    m = json.loads(manifest.read_bytes())
    if (rec['endpoint'] != 'initial' or rec['tag'] != frozen['tag'] or rec['calibration'] != frozen['calibration']
            or m['identity'] != frozen['identity'] or frozen['rows']!=1625 or m['training_count'] != 16082):
        raise ValueError('Mismatched checkpoint or endpoint')
    for key, expected in frozen['inputs'].items():
        if sha(Path(__file__).with_name(key)) != expected:
            raise ValueError('Different calibration script: '+key)
    cuts = np.asarray(frozen['new'])
    if cuts.shape != (21,) or not ((cuts>0)&(cuts<1)).all():
        raise ValueError('Invalid cuts')
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as src:
        np.testing.assert_array_equal(src['tau'][4:],frozen['old'])
        data = {k:src[k] for k in ('p','b','y','names','tau')}
    reference = verify(rec, data)
    y, b = data['y'], data['b']
    pred = data['p'] >= np.r_[data['tau'][:4],cuts]
    np.testing.assert_array_equal(pred[:,:4],b[:,:4])
    f1 = scores(y[:,:4],pred[:,:4]) + scores(y[:,4:],pred[:,4:])
    after = dict(zip(reference['scores'],f1))
    diff = {key:after[key]-value for key,value in reference['scores'].items()}
    def counts(p):
        return dict(tp=(y&p).sum(0).tolist(),fp=(~y&p).sum(0).tolist(),fn=(y&~p).sum(0).tolist())
    return dict(reference=reference,after=after,delta=diff,before_counts=counts(b),after_counts=counts(pred),
                improved=((b!=pred)&(pred==y)).sum(0).tolist(),hurt=((b!=pred)&(pred!=y)).sum(0).tolist(),
                selected=frozen['selected'],base=frozen['base'],rule_sha=sha(spec),npz_sha=sha(path.with_suffix('.npz')),
                scope='Test-aware development, post-processing only, not the trained policy or a new best.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('path','spec','manifest','dest'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    res = report(args.path,args.spec,args.manifest)
    with args.dest.open('x', encoding='utf8') as handle:
        json.dump(res,handle,allow_nan=False,indent=2)
    print(res['after'],res['delta'])
    for k in ('before_counts','after_counts'):
        print(k,{j:(sum(v[4:]),v[10]) for j,v in res[k].items()})

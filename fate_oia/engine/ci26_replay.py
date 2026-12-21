"""Bind a paired reader experiment to an immutable, independently replayable base."""
from __future__ import annotations

import json
import numpy as np

from fate_oia.engine.ci26_base import file_sha256


def verify_origin(manifest, split_sha, seed, backbone):
    expected = dict(training_count=16082, test_count=4572, seed=seed, split_sha=split_sha,
                    base_scope='official_train_all', task_init='random', feature_cache=False,
                    smoke=False, batch=15, accum=2, public_backbone=backbone)
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError('Incompatible reference: '+key)


def bind_source(source, split_sha, seed, opt):
    manifest = json.loads((source/'manifest.json').read_bytes())
    verify_origin(manifest, split_sha, seed, opt['public_sha256'])
    base_hash = file_sha256(source/'best_base.pth')
    if base_hash != opt['repair']['reference_sha256']:
        raise ValueError('Unrecognized base checkpoint')
    final = json.loads((source/'FINISHED.json').read_bytes())
    if final['identity'] != manifest['identity'] or final['baseline']['tag'] != 'base_avg04_08':
        raise ValueError('Source selection or run identity changed')
    return dict(identity=manifest['identity'], base_sha=base_hash, decoder=final['baseline']['calibration'],
                table_tag=final['baseline']['tag'],table_sha=file_sha256(source/'test/base_avg04_08.npz'))


def verify_replay(reference, trial, rows):
    with np.load(reference, allow_pickle=False) as old, np.load(trial, allow_pickle=False) as new:
        if len(old['names']) < rows or len(new['names']) != rows:
            raise ValueError('Wrong replay coverage')
        for key in ('names', 'orig', 'tau', 'y'):
            a = old[key] if key == 'tau' else old[key][:rows]
            if not np.array_equal(a, new[key]):
                raise ValueError('Frozen source drift: '+key)
    return rows

"""Verify a second copy of the original CI33 stills. Never materialize image features."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from ci29_parent import check, read, sha
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fate_oia.datasets.bdd_oia_multitask import BDDOIAMultiTaskDataset
from fate_oia.transforms import AspectRatioLetterboxTransform
from fate_oia.utils.aie_hashes import file_sha256, object_sha256


def dataset(images, split):
    data = BDDOIAMultiTaskDataset(images, split=split, load_image=True,
        transform=AspectRatioLetterboxTransform(360, 640, patch_size=8))
    check(not data.missing_image and not data.missing_reason, 'Missing RGB or reason: '+str((len(data.missing_image), len(data.missing_reason))))
    return data


def verify(data, images):
    from fate_oia.engine.ci27_data import load_plan, split_indices
    from fate_oia.engine.train_ci26 import shuffled
    from fate_oia.engine.ci26_base import atomic
    source = data/'ci27_scan01/data.json'
    scan = read(source)
    check(sha(source) == read(data/'ci28_splitread01/manifest.json')['scan'], 'Wrong reference')
    ds, test = [dataset(images, split) for split in ('train', 'test')]
    g, folds = load_plan(source, ds)
    fit, cal, outer = split_indices(g, folds, 4)
    fit = sorted(set(fit)-set(cal)); outer = shuffled(outer, 23275)
    parts = [object_sha256(x) for x in (fit,cal,outer)]
    check(parts == read(data/'ci28_bass01/manifest.json')['split'], 'Partition mismatch')
    check(len(ds) == 16082 and len(test) == 4572 and object_sha256([s.file_name for s in test.samples]) == scan['test_names_sha256'], 'Test order')
    for d, ids, ref in [(ds, outer, 'ci29_ci33fine01/pred.npz'),(test, range(len(test)), 'ci29_ci33full01/epoch_12.npz')]:
        with np.load(data/ref, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['names'], [d.samples[i].file_name for i in ids])
            np.testing.assert_array_equal(z['y'], [d.samples[i].action+d.samples[i].reason for i in ids])
    print('SPLIT_LABELS_OK', len(ds), len(test), [len(x) for x in (fit, cal, outer)], flush=True)
    paths = [s.image_path for s in ds.samples + test.samples]
    expected = scan['hashes']+scan['test_hashes']
    check(len(expected) == len(paths), 'Reference count')
    with ThreadPoolExecutor(4) as pool:
        for i, digest in enumerate(pool.map(file_sha256, paths)):
            check(digest == expected[i], 'Image bytes differ: '+paths[i])
            if (i+1)%4000 == 0: print('IMAGE_SHA', i+1, flush=True)
    report = dict(images=str(images.resolve()), scan=sha(source), split=parts, train=len(ds), test=len(test),
        matched=len(paths), labels=True, image_sha256=object_sha256(expected), feature_cache=False)
    atomic(data/'ci33_local_rgb.json', report)
    print('RGB_ARCHIVE_OK', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    verify(**vars(parser.parse_args()))

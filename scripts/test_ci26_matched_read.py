import numpy as np
from ci26_matched_read import pool, predict


def test_geometry():
    rng = np.random.default_rng(301)
    raw = rng.normal(size=(4, 3, 2, 5, 384))
    a, b = pool(raw), pool(raw * 3)
    assert a['topology'].shape == (4, 135) and a['native'].shape == (4, 768)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1.e-12)
        assert np.isfinite(pool(raw*0.)[k]).all()
    mirror = pool(raw[:, :, ::-1])
    assert not np.allclose(mirror['topology'], a['topology'])
    np.testing.assert_allclose(mirror['native'][:, :384], a['native'][:, 384:])


def test_signal():
    rng = np.random.default_rng(100)
    n, split = 500, 400
    y = rng.random((n, 25)) > .5
    pair = np.tile([0, 4], (n, 1))
    v = (y[:, [0, 4]].astype(float)-.5)*2.
    m = rng.normal(0, .15, (n, 25))
    data = dict(z=m, m=m, pair=pair)
    for k in ['compact', 'native', 'topology']:
        data[k] = v if k != 'topology' else np.zeros_like(v)
        data[k+'_sham'] = -data[k]
    src = np.arange(n)//2
    out, coef, edits, _ = predict(data, y[:split], src)
    b = m[split:, [0, 4]] >= 0
    def acc(key):
        return ((b ^ edits[key]) == y[split:, [0, 4]]).mean()
    assert acc('compact_dense') > .97 and acc('compact_dense_sham') < .1
    assert not coef['topology_dense'].any()
    np.testing.assert_array_equal(edits['prior'], edits['topology_dense'])
    np.testing.assert_allclose(out['compact_dense'], out['compact_selected'])
    # Probe rows must not influence other rows, nuisance regressions or shrinkage.
    mutated = {k: x.copy() for k, x in data.items()}
    mutated['compact'][-1] *= 100.
    mutated['z'][-1] *= 90.
    out2, coef2, edits2, _ = predict(mutated, y[:split], src)
    for k in out:
        np.testing.assert_allclose(out[k][:-1], out2[k][:-1])
        np.testing.assert_array_equal(edits[k][:-1], edits2[k][:-1])
    for k in coef:
        np.testing.assert_allclose(coef[k], coef2[k])
    for invalid, sources in [(dict(data, target=y), src), (data, np.zeros_like(src))]:
        try:
            predict(invalid, y[:split], sources)
        except ValueError:
            continue
        raise AssertionError('Ignored invalid source split or outcome access')


if __name__ == '__main__':
    test_geometry()
    test_signal()
    print('Geometry, signal, matched controls, zero input and split isolation passed')

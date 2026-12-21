from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from fate_oia.engine.ci26_locus import keys_before_mixing, locations, local, paired_strength, views_at
from fate_oia.models.ci26_policy import start, choose
from test_ci26_repair import repair_fixture


def test_key_tap_uses_last_view_without_cls_and_removes_hook():
    layer = nn.Identity()
    dino = SimpleNamespace(blocks=[SimpleNamespace(attn=SimpleNamespace(qkv=layer))])
    v = torch.zeros(1, 3601, 1152)
    with keys_before_mixing(dino, [1]) as store:
        layer(v)
        v[:, 1:, 384:768] = 2.
        layer(v)
        assert store[1].shape == (1, 3600, 384) and (store[1] == 2.).all()
        with pytest.raises(ValueError):
            layer(v[:, 1:])
    assert not store and not layer._forward_hooks


@torch.no_grad()
def test_addresses_are_disjoint_sector_preserving_and_gather_original_layers():
    pol, s, _, _ = repair_fixture()
    menu = pol.menu(s, start(s), 0)
    ids = torch.arange(25).expand(len(s['p0']), -1)*4
    ins = choose(menu, ids)
    p = locations(pol.reader, ins)
    assert p.shape == (len(ids), 2, 25, 2, 5)
    assert torch.equal(p[:, 0, ..., 0], ins['sites'])
    a, b = p.flatten(3).unbind(1)
    assert not (a[..., None] == b[..., None, :]).any()
    assert torch.equal(a//80, b//80)
    assert torch.equal((a%80//5)*3//16, (b%80//5)*3//16)
    x = torch.randn(len(ids), 3, 3600, 8)
    z = local(x.unbind(1), p)
    assert z.shape == (len(ids), 2, 25, 2, 3, 8)
    torch.testing.assert_close(z[0, 0, 2, 1, 1], F.layer_norm(x[0, 1, p[0, 0, 2, 1]].mean(0), (8,)))


@torch.no_grad()
def test_same_input_yields_key_and_feature_identity_and_node_negative_control():
    pol, s, _, _ = repair_fixture()
    n = len(s['p0'])
    s['raw'] = torch.randn(n, 3, 3600, 8)
    s['original'] = torch.randn(n, 25)
    layers = (3, 7, 11)
    slots = dict(zip(layers, s['raw'].unbind(1)))
    m, c, v = views_at(pol, s, slots, layers)
    assert m.shape == (n, 25) and c.shape == (n, 25, 26)
    assert torch.equal(v['raw'], v['key']) and torch.equal(v['node'][:, 0], v['node'][:, 1])
    assert v['compressed'].shape == (n, 2, 25, 160)


def test_no_correction_no_artificial_localization():
    y = np.eye(25, dtype=bool)
    m = np.full((25, 25), -.1)
    args = (y, m, np.arange(25)%5, np.zeros(25), np.ones(25))
    d = np.zeros((25, 2, 25))
    report = paired_strength(*args, d)
    assert report['reason']['advantage'] == 0 and report['action']['corrected'] == 0
    d[1, 0, 1] = .3
    report = paired_strength(*args, d)
    assert report['action']['advantage'] > 0 and report['action']['additions'] == [1, 0]
    with pytest.raises(ValueError):
        paired_strength(*args, d[:, 0])

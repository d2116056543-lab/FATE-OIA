import pytest
import torch
import json
from types import SimpleNamespace

from fate_oia.engine.ci26_node_replay import arms
from fate_oia.models.ci26_innovation import NodeInnovation, node_context, with_shift
from fate_oia.models.ci26_policy import start
from test_ci26_reserve import enabled


def test_entrypoint_validates_actual_reader_membership(tmp_path,monkeypatch):
    from fate_oia.engine import ci26_node_replay as runner
    src = tmp_path/'source'
    src.mkdir()
    repair = dict(reserve=True,base_only_fractions=[.5,.23,.27],reader_salt='probe')
    meta = dict(smoke=True,config=dict(repair=repair),reader_reference=dict(base_sha='sha'))
    (src/'manifest.json').write_text(json.dumps(meta))
    (src/'reader_split.json').write_text(json.dumps(dict(names=dict(proposal=['wrong.jpg']))))
    ds = SimpleNamespace(samples=[SimpleNamespace(file_name=f'{i}_0.jpg') for i in range(4)])
    split = dict(proposal=[0],approval=[1],C=[2],route=[3],base_only=[],B=list(range(4)))
    monkeypatch.setattr(runner,'setup',lambda cfg: (None,ds,None,split,None))
    monkeypatch.setattr(runner,'file_sha256',lambda path: 'sha')
    with pytest.raises(ValueError,match='Reader assignment changed'):
        runner.run(src,src,tmp_path/'out')


def fixture():
    policy,s,_,ref = enabled()
    policy.navigation_ready.fill_(True)
    weights = dict(direction=torch.eye(25,384),context=torch.zeros(25,28),
                   scale=torch.ones(25),rms=torch.ones(25),gate=torch.arange(25)%2==0)
    return policy,s,ref,NodeInnovation(weights)


@torch.no_grad()
def test_shift_keeps_deployment_and_reason_logits_consistent():
    pol,s,ref,head = fixture()
    m,c = node_context(pol,s)
    assert m.shape==(6,25) and c.shape==(6,25,27)
    s['p0'][0,0],s['p0'][0,5] = 1.,0.
    z = start(s)['z']
    data = with_shift(s,torch.full_like(z,.3))
    mask = (s['p0']!=0)&(s['p0']!=1)
    torch.testing.assert_close(start(data)['z'][mask],z[mask]+.3,atol=2e-5,rtol=1e-5)
    assert torch.equal(data['p0'][~mask],s['p0'][~mask])
    assert torch.equal(data['original'][:,:4],s['original'][:,:4])
    assert torch.equal(data['original'][:,4:],start(data)['z'][:,4:])


@torch.no_grad()
def test_off_reverse_and_export(tmp_path):
    policy,s,ref,head = fixture()
    p,z = s['p0'].clone(),s['original'].clone()
    torch.save(head.state_dict(),tmp_path/'head.pth')
    restored = NodeInnovation(torch.load(tmp_path/'head.pth',weights_only=True))
    assert torch.equal(head(s,policy,'off')['p0'],p)
    live = head(s,policy)
    assert torch.equal(live['p0'],restored(s,policy)['p0'])
    assert torch.equal(live['p0'][:,1::2],p[:,1::2])
    assert (head(s,policy,'ungated')['p0'][:,1::2]!=p[:,1::2]).any()
    delta = start(live)['z']-start(s)['z']
    assert delta.abs().max()<=1.5001 and delta.any()
    torch.testing.assert_close(start(head(s,policy,'reverse'))['z'],start(s)['z']-delta,atol=2e-5,rtol=1e-5)
    assert torch.equal(s['p0'],p) and torch.equal(s['original'],z)
    with pytest.raises(ValueError):
        head(s,policy,'invalid')


@torch.no_grad()
def test_zero_scale_replays_reads_and_outputs_exactly():
    policy,s,ref,head = fixture()
    head.scale.zero_()
    out = arms(s,policy,ref,head)
    assert torch.equal(out['orig'],out['node'])
    for mode in ('reader','reader_defer','reader_cost','reader_defer_cost'):
        assert torch.equal(out[mode],out['node_'+mode])
    assert (out['reader_defer_cost']>=out['reader_cost']).all()

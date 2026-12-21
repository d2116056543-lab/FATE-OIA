import numpy as np

from test_ci26_repair import repair_fixture
from fate_oia.engine import ci26_attribution,ci26_compare


def test_one_batch_scene_must_reproduce_both_previous_audits(monkeypatch):
    policy,s,y,ref = repair_fixture()
    policy.navigation_ready.fill_(True)
    calls = []
    def views(*args):
        calls.append(True)
        return s
    package = None,policy,dict(ref=ref)
    for mod,fn in ((ci26_attribution,ci26_attribution.collect),(ci26_compare,ci26_compare.batch_stats)):
        monkeypatch.setattr(mod,'views',views)
        old = fn(package,None)
        new = fn(package,None,scene=s)
        assert set(old)==set(new)
        assert all(np.array_equal(v,new[k]) for k,v in old.items())
    assert len(calls)==2

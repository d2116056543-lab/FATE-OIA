import torch

from fate_oia.engine.ci26_defer import conditional_recheck, intervene
from fate_oia.models.ci26_policy import start
from test_ci26_reserve import enabled


@torch.no_grad()
def test_defer_changes_only_the_rows_where_a_profitable_second_read_was_blocked(monkeypatch):
    policy,s,_,ref = enabled()
    policy.navigation_ready.fill_(True)
    orig = policy.price
    def prices(s,st,t,ins,ref):
        row = orig(s,st,t,ins,ref)
        g = torch.zeros_like(row['one_gain'])
        g[:(3 if t else 4),:,0:2] = .02
        return dict(row,one_gain=g,gain=g/2 if not t else g,grant=ins['permission'])
    monkeypatch.setattr(policy,'price',prices)
    r = intervene(policy,s,ref)
    assert r['committed'].sum()==4 and r['extra'].sum()==3
    assert torch.equal(r['opened'][3:],r['live'][3:])
    assert torch.equal(r['live'],r['first']) and not r['original'].any()
    assert torch.equal(r['held_only'][~r['held']],r['live'][~r['held']])


@torch.no_grad()
def test_recheck_refuses_missing_grant_prior_edit_and_unpaid_prefix(monkeypatch):
    policy,s,_,ref = enabled()
    st = start(s)
    st['spent'][:5] = 1
    st['reserve'] = torch.zeros_like(st['z'])
    st['reserve'][:4,0] = .05
    st['reserve'][5,0] = .05
    st['p'] = st['p'].clone()
    st['z'] = st['z'].clone()
    st['z'][2,1] *= -1
    st['p'][2,1] = st['z'][2,1].sigmoid().double()
    commit = torch.ones(len(st['p']),dtype=torch.bool)
    commit[3] = False
    first = dict(after=st,price=dict(commit_one=commit))
    def price(s,st,t,menu,ref):
        grant = menu['permission'].clone()
        grant[1] = False
        return dict(grant=grant,one_gain=torch.ones((*grant.shape[:2],4)))
    monkeypatch.setattr(policy,'price',price)
    end,log,eligible = conditional_recheck(policy,s,ref,first)
    assert eligible.tolist()==[True,False,True,True,False,False]
    assert log['obs']['active'].flatten().tolist()==[True,False,False,False,False,False]
    assert torch.equal(end['p'][1:],st['p'][1:])
    assert end['spent'].tolist()==[2,1,1,1,1,0]

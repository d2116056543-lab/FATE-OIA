import torch

from test_ci26_joint import aligned
from fate_oia.engine.ci26_online_loss import online_loss, prefix, crossing_risk
from fate_oia.engine.ci26_online_plan import phase
from fate_oia.models.ci26_policy import start


def fixture():
    policy, s, y, ref = aligned()
    policy.repair.update(net_cost=True, rollouts=3)
    policy.navigation_ready.fill_(True)
    return policy, s, y, ref


def test_training_prefix_matches_actual_decisions_and_history():
    pol, s, _, ref = fixture()
    st = start(s)
    menu = pol.menu(s, st, 0)
    obs = pol.observe(s, st, 0, menu, menu['legal'])
    after, onward, _ = prefix(pol, s, st, menu, obs, ref, 0.)
    _, trace = pol(s, ref)
    for key in ('z', 'p', 'h', 'used', 'spent'):
        assert torch.allclose(after[key], trace[0]['after'][key], atol=1.e-5)
    assert torch.equal(onward, (after['spent']>0) & ~trace[0]['price']['commit_one'])


def test_joint_gradients_and_counterfactual_navigation():
    pol, s, y, ref = fixture()
    for key in ('nodes', 'prior', 'detail', 'label_map', 'original'):
        s[key].requires_grad_()
    loss, diag = online_loss(pol, s, y, ref, dict(phase(3,1), explore=1.))
    assert torch.isfinite(loss) and diag['explored'] == len(y)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in pol.parameters())
    for step in pol.steps:
        for group in (step.proposal, step.predict, step.approval, step.route):
            assert any(p.grad is not None and p.grad.norm() > 0 for p in group.parameters())
    assert pol.steps[0].route.navigation[-1].weight.grad.norm() > 0
    assert pol.steps[1].proposal.nominate.history.weight.grad.norm() > 0
    assert s['original'].grad is None
    for key in ('nodes', 'prior', 'detail', 'label_map'):
        assert s[key].grad.norm()>0


def test_no_eligible_actions_means_no_fake_history():
    pol, s, y, ref = fixture()
    for step in pol.steps:
        step.approval.support.zero_()
    loss, diag = online_loss(pol, s, y, ref, dict(phase(3,1), explore=0.))
    assert not diag['would_buy'] and not diag['on_policy_second']
    assert not diag['read2_approval'] and not diag['read2_repair']
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in pol.parameters())


def test_crossing_regret_rewards_fix_and_penalizes_break():
    d = torch.tensor([[[.15, .15], [.85, .85]]])
    risk, mass, _ = crossing_risk(d, torch.full((1,2),-.5), torch.tensor([[1.,0.]]),
                                  torch.ones_like(d,dtype=torch.bool),1.5,.2)
    assert risk[0,0,0] > risk[0,1,0] and risk[0,0,1] < risk[0,1,1]
    assert torch.equal(mass.sum(1),torch.ones(1,2))

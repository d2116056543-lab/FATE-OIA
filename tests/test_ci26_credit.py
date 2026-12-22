import torch

from fate_oia.engine import ci26_online_loss as loss
from fate_oia.engine.ci26_learn import immediate_loss, approve_loss
from fate_oia.models.ci26_policy import start
from test_ci26_online_loss import fixture


def test_isolation_blocks_price_supervision_but_not_probability_training():
    pol, s, y, ref = fixture()
    for t, step in enumerate(pol.steps):
        st = start(s)
        st['spent'].fill_(t)
        menu = pol.menu(s, st, t)
        obs = pol.observe(s, st, t, menu, menu['legal'])
        pol.repair['isolate_risk'] = False
        old = pol.price(s, st, t, menu, ref)
        pol.repair['isolate_risk'] = True
        new = pol.price(s, st, t, menu, ref)
        for key in ('p', 'grant', 'raw', 'gain'):
            assert torch.equal(old[key], new[key])
        route = immediate_loss(pol, s, st, t, ref, menu, obs, y)[0]
        gp, gr = torch.autograd.grad(route, (step.approval.offset, step.route.events[-1].weight),
                                     allow_unused=True, retain_graph=True)
        assert gp is None, 'Route changed the probability estimator'
        assert gr.norm() > 0
        proper = approve_loss(pol, s, st, t, menu, obs, y, menu['permission'])[0]
        assert torch.autograd.grad(proper, step.approval.offset)[0].norm() > 0


def test_directional_credit_reaches_closed_gate_and_wrong_saturated_signal():
    gate = torch.full((1, 1, 4), -30., requires_grad=True)
    signal = torch.tensor([[[-30., 30., -30., 30.]]], requires_grad=True)
    dist = torch.tensor([[-.7, .7, -1.6, .3]])
    y = torch.tensor([[1., 0., 1., 1.]])
    use = torch.tensor([[[True, True, True, False]]])
    risk = loss.factor_risk(gate, signal, dist, y, use, torch.full((4,), 1.5), .32)
    a,b = torch.autograd.grad(risk.sum(), (gate, signal))
    assert (a[0,0,:2] < -.01).all() and b[0,0,0] < -.01 and b[0,0,1] > .01
    assert a[0,0,2:].count_nonzero() == b[0,0,2:].count_nonzero() == 0
    assert torch.isfinite(risk).all() and risk[0,0,2:].count_nonzero() == 0


def test_factor_credit_does_not_open_correct_or_already_safe_proposals():
    gate = torch.tensor([[[6., 6., -6., 6.]]], requires_grad=True)
    signal = torch.tensor([[[6., -6., -6., 6.]]], requires_grad=True)
    y = torch.tensor([[1., 0., 0., 0.]])
    dist = torch.tensor([[-.1, .1, -.2, -.5]])
    aux = loss.factor_risk(gate, signal, dist, y, torch.ones_like(gate,dtype=torch.bool),
                           torch.full((4,),1.5), .32)
    a,b = torch.autograd.grad(aux.sum(), (gate, signal))
    assert a[0,0,:3].count_nonzero() == b[0,0,:3].count_nonzero() == 0
    assert a[0,0,3] > 0 and b[0,0,3] > 0


def test_writer_exposes_exact_preactivations_without_changing_inference():
    pol, s, y, ref = fixture()
    st = start(s)
    menu = pol.menu(s, st, 0)
    step = pol.steps[0]
    obs = pol.observe(s, st, 0, menu, menu['legal'])
    a, b, c = step.proposal.factors(obs['e'], menu)
    torch.testing.assert_close(c, obs['content'])
    torch.testing.assert_close(obs['proposal'], menu['permission']*step.proposal.beta*a.sigmoid()*b.tanh())
    pol.repair['factor_credit'] = 0.
    # The displaced address control draws random cells. Hold those fixed across arms.
    rng = torch.get_rng_state()
    old, anchor = loss.repair_loss(pol, s, st, 0, menu, obs, y)
    torch.set_rng_state(rng)
    pol.repair['factor_credit'] = .25
    new, info = loss.repair_loss(pol, s, st, 0, menu, obs, y)
    assert torch.equal(anchor['address'], info['address'])
    assert info['factor'] > 0
    torch.testing.assert_close(new, old + .25*info['factor'])
    assert torch.equal(obs['proposal'], pol.observe(s, st, 0, menu, menu['legal'])['proposal'])

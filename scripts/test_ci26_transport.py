import itertools

import torch

from ci26_transport import split_write, transport
from fate_oia.engine.ci26_deploy import deploy


def test_transport_respects_separate_actions_and_unchanged_reasons():
    torch.manual_seed(128)
    d = dict(mean=torch.randn(4),scale=torch.rand(4)+.5,coef=torch.randn(16,4),
             inter=torch.randn(16),bits=torch.tensor(list(itertools.product([0.,1.],repeat=4))).double())
    original = torch.randn(5,25)
    flip = torch.randn(5,4)
    p = deploy(original,flip,d)
    s = dict(original=original,flip=flip,p0=p)
    delta = torch.randn_like(original)
    delta[1,2] = 0
    moved = transport(s,d,delta)
    assert torch.equal(moved[:,4:],delta[:,4:])
    assert moved[1,2].item()==0
    for j in range(4):
        trial = original.clone()
        trial[:,j] += delta[:,j]
        expected = deploy(trial,flip,d)[:,j].logit()-p[:,j].logit()
        torch.testing.assert_close(moved[:,j],expected.float(),atol=2.e-6,rtol=1.e-5)
    assert torch.equal(transport(s,d,delta*0),delta*0)


def test_sign_split_conserves_observed_proposal_even_for_nonlinear_writer():
    torch.manual_seed(302)
    actual = torch.randn(12,25,16)
    predicted = torch.randn_like(actual)
    def writer(x):
        return x.sum(-1).tanh()*x.abs().mean(-1).sigmoid()
    results = split_write(writer,actual,predicted)
    torch.testing.assert_close(results['live'],writer(actual-predicted))
    torch.testing.assert_close(results['odd']+results['even'],results['live'])
    torch.testing.assert_close(results['even']-results['odd'],writer(-actual-predicted))
    torch.testing.assert_close(results['positive_only'],writer(actual))
    torch.testing.assert_close(results['predicted_only'],writer(-predicted))
    for k in ('odd','even','predicted_only'):
        other = split_write(writer,-actual,predicted)
        torch.testing.assert_close(results[k],(-1 if k=='odd' else 1)*other[k])

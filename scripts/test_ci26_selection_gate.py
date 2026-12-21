"""No evaluation target, source overlap, post-veto action changes or empty writes."""
import numpy as np
from threadpoolctl import threadpool_limits

from ci26_selection_gate import assign, authorize, inputs


def negative_tests():
    rng = np.random.default_rng(11)
    n = 1000
    m = rng.normal(size=(n,25))*.6
    auxiliary = rng.normal(size=(n,3,25))
    z = m+.15
    x = dict(z=z, m=m, original=auxiliary, flipped=rng.normal(size=auxiliary.shape))
    g = np.arange(n)//2
    y = 1.7*auxiliary[:,0]+m+rng.logistic(size=m.shape)>0
    nfit = 800
    info,changes,diag = assign(x,y[:nfit],g,nfit)
    assert info['count']>100 and sum(info['folds'])==nfit
    for key in ('live','original','mirror','alien','wrong','no_grammar','no_private','null'):
        for mode in ('post','decisive','prior_veto'):
            limited = changes[mode+'_'+key]
            np.testing.assert_array_equal(changes[key][:,:4],limited[:,:4])
            assert not (limited & ~changes[key]).any()
        assert not (changes['decisive_'+key] & ~changes['post_'+key]).any()
        assert not (changes['decisive_'+key][:,4:] & changes['prior_veto_'+key][:,4:]).any()
    assert not changes['null'].any()
    noshift = np.zeros_like(diag['delta'])
    out,post,prior,_ = authorize(info,m[nfit:],z[nfit:],diag['pre'],noshift,changes['live'])
    np.testing.assert_array_equal(post,prior)
    assert not out['decisive'][:,4:].any()
    for data,groups in ((x, g%20), (dict(x,y=y),g)):
        try:
            inputs(data,np.arange(nfit,n),np.arange(nfit),groups)
        except ValueError:
            pass
        else:
            raise AssertionError('Leakage guard not enforced')
    # No evaluation targets passed to fitting, pricing, selection or veto.
    y[nfit:] = ~y[nfit:]
    _,again,_ = assign(x,y[:nfit],g,nfit)
    for key in changes:
        np.testing.assert_array_equal(changes[key],again[key])
    # Other test rows supply the alien control only. Never let them change a real edit.
    short = {k:v[:nfit+32] for k,v in x.items()}
    _,subset,details = assign(short,y[:nfit],g[:nfit+32],nfit)
    for key in changes:
        if 'alien' not in key:
            np.testing.assert_array_equal(changes[key][:32],subset[key])
    np.testing.assert_allclose(diag['p'][:32],details['p'],atol=1.e-10)
    print('PASS: veto-only, no action edits by veto, zero evidence, source and label firewalls')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        negative_tests()

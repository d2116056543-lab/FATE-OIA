import numpy as np
from ci26_net_gate import ref, utility, fields, evaluate_gate


def test_unit_flip():
    rng = np.random.default_rng(33)
    y = rng.random((32,6))<.3
    old = rng.random(y.shape)<.5
    f,den = ref(y,old)
    delta = utility(f,den,old,y)
    for i,j in np.ndindex(y.shape):
        new = old.copy()
        new[i,j] ^= True
        np.testing.assert_allclose(ref(y,new)[0][j]-f[j],delta[i,j],atol=1.e-12)


def test_blinding():
    rng = np.random.default_rng(45)
    fit,rows = np.arange(200),np.arange(200,260)
    names = np.arange(260)//2
    target = np.array([0,1,2,3,2,3])
    owner = np.repeat(np.arange(6),[3,6,3,3,3,3])
    data = {k:rng.normal(size=(260,25)) for k in ('z','m')}
    data['p'] = np.full((260,25),.5)
    data['p'][:,0] = 0.
    y = rng.random((200,25))<.4
    for mode in ('pool','live','sham','swap','donor'):
        for suffix,w in (('a',6),('g',6),('r',21)):
            data['b_'+mode+'_'+suffix] = rng.normal(size=(260,w))
    def run():
        x = fields(data,'b',target,owner)
        return evaluate_gate(x,fit,rows,y,names)
    a,ka = run()
    for suffix in ('a','r','g'):
        data['b_live_'+suffix][rows] *= -7
    b,kb = run()
    assert ka==kb
    for k,value in a.items():
        assert not value[:,0].any() and value[:,:4].sum(1).max()<=1 and value[:,4:].sum(1).max()<=1
        if not k.endswith(('_live','_raw')):
            np.testing.assert_array_equal(value,b[k])
    names[201] = names[0]
    with np.testing.assert_raises(ValueError):
        run()


if __name__=='__main__':
    test_unit_flip()
    test_blinding()
    print('PASS: exact one-bit utility, blinded routing, fixed controls, locked scores, grouped holdout')

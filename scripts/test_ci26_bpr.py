import numpy as np
from ci26_bpr import project, fit_and_score, continue_value


def test_project():
    m = np.array([0., .1, -.01, -1.6, .1, -.1, 0., .4])
    gain = np.array([2., 2., 2., 2., 0., -2., 0., .25])
    step, flip = project(m,np.array([-1.]*7+[-2.]),gain)
    assert flip.tolist()==[True,True,True,False,False,False,False,False]
    assert (step[gain<=0]==0).all() and np.max(abs(step))<=1.5
    assert (np.where(m>=0,-1.,1.)*step>=0).all()
    assert np.array_equal(flip, (m>=0)!=((m+step)>=0))


def test_information_and_negative_controls():
    rng = np.random.default_rng(34)
    n,cut = 1000,750
    side = rng.random((n,25))>.5
    m = np.where(side,.06,-.06)
    y = rng.random((n,25))>.5
    j = np.tile(np.array([0,4]),(n,1))
    x = np.where(y[:,[0,4]],1.,-1.)+rng.normal(size=(n,2))*.01
    data = dict(z=m,m=m,labels=j,live=x,sham=-x,plain=x,negative=-x,
                prior=np.zeros((n,2)),valid=np.ones(n,bool))
    fit,rows = np.arange(cut),np.arange(cut,n)
    groups = np.arange(n)
    table = fit_and_score(data,fit,rows,y[fit],groups)
    assert not table['zero'].any()
    assert not table['live'][:,1:4].any() and not table['live'][:,5:].any()
    def acc(key):
        return ((side[rows]^table[key])[:,[0,4]]==y[rows][:,[0,4]]).mean()
    assert acc('live')>.97 and acc('sham')<.1
    groups[cut]=groups[0]
    try:
        fit_and_score(data,fit,rows,y[fit],groups)
    except ValueError:
        return
    raise AssertionError('Source overlap was not rejected')


def test_receipt_only():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(700,4))
    net = .01*np.sign(x[:500,0])
    value = continue_value(x[:500],x[500:],net)
    assert ((value>0)==(x[500:,0]>0)).mean()>.88


if __name__=='__main__':
    test_project()
    test_information_and_negative_controls()
    test_receipt_only()
    print('BPR controls passed')

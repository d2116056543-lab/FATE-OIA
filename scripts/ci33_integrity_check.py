"""Test the deployment audit with real predictions and isolated in-memory corruption."""
import argparse
from pathlib import Path
import numpy as np
from ci33_full_verify import RUN, check_inputs, decode, count, dec, read, digest


def test(data,epoch):
    folder=data/RUN;m,y,g,n,*_=check_inputs(data,folder)
    with np.load(folder/('epoch_%02d.npz'%epoch),allow_pickle=False) as f:
        a=dict(f)
    z,q,spec=decode(a,m,y,n)
    assert count(y,a['pred'])==count(y,z>=dec.logit(m['tau']))
    for field in ('names','y','pred','tau','z','flip','edges'):
        bad=dict(a);v=bad[field]=a[field].copy()
        if field=='names':v[[0,1]]=v[[1,0]]
        elif field in ('y','pred'):v[0,0]=~v[0,0]
        elif field=='tau':v[0]=np.nextafter(v[0],1.)
        elif field=='edges':v[:,0]=np.roll(v[:,0],1)
        else:v[0,0]=float('nan')
        try:decode(bad,m,y,n)
        except (AssertionError,ValueError):print('REJECTED',field)
        else:raise AssertionError('Uncaught corruption: '+field)
    print('OK',epoch,len(n),a['pred'].size,count(y,a['pred']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--epoch',type=int,default=4)
    test(**vars(p.parse_args()))

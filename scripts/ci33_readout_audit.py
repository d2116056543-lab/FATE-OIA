"""Audit the actual trained reason summands, not the accuracy of a replacement probe."""
import argparse
from pathlib import Path
import numpy as np
from ci33_ground_verify import load, read, audit, check, dec, ap
from ci33_reflection import fixed_volume


def mix(v):
    return .75*dec.sigmoid(v[:,0])+.25*dec.sigmoid(v[:,1][:,dec.PI])


def bootstrap(y, g, scores, samples=2000):
    ids, inv = np.unique(g,return_inverse=True); inv = inv.reshape(-1)
    rng=np.random.default_rng(333051); diffs=[]
    def prepare(z,j):
        idx=np.argsort(-z[:,j],kind='stable')
        ends=np.r_[np.nonzero(np.diff(z[idx,j]))[0],len(y)-1]
        return idx,ends
    ranks=[[prepare(z,j) for j in range(6)] for z in scores]
    for start in range(0,samples,40):
        w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=min(40,samples-start))[:,inv]
        values=[]
        for columns in ranks:
            out=[]
            for j,(idx,ends) in enumerate(columns):
                weight=w[:,idx]; hit=(weight*y[None,idx,j]).cumsum(1)[:,ends]
                precision=hit/np.maximum(1,weight.cumsum(1)[:,ends])
                out.append((np.diff(hit,axis=1,prepend=0)*precision).sum(1)/np.maximum(1,hit[:,-1]))
            values.append(np.mean(out,0))
        diffs.extend(values[1]-values[0])
    return np.quantile(diffs,[.025,.975]).tolist()


def run(data):
    ref=data/'ci33_ground01'; a=load(data,ref,'outer'); y=a['y']; g=a['group']
    with np.load(ref/'outer.npz',allow_pickle=False) as archive:
        np.testing.assert_array_equal(a['names'],archive['names'])
        field=archive['field'].astype(float); full=archive['views'].astype(float)
    local=full-field
    prob={'global':mix(field), 'local_term':mix(local), 'sum':mix(full), 'deployment':dec.sigmoid(a['live'])}
    np.testing.assert_allclose(prob['sum'][:,4:],a['prob'],atol=1.e-12,rtol=0.)
    truth=y[:,13:19]; quota=prob['deployment'][:,13:19]>=a['tau'][13:19]
    rows={}
    for name,x in prob.items():
        v=x[:,13:19]; hits=fixed_volume(v,quota)&truth
        aps=[ap(truth[:,i],v[:,i]) for i in range(6)]
        rows[name]=dict(support_ap=float(np.mean(aps)), each=aps, equal_tp=hits.sum(0).tolist(),
                        total=int(hits.sum()), restriction_ap=float(np.mean([ap(y[:,j],x[:,j]) for j in range(19,25)])))
    ci=bootstrap(truth,g,[prob['global'][:,13:19],prob['sum'][:,13:19]])
    return dict(n=len(y), prefix=len(set(g)), source=read(ref/'COMPLETE.json')['results']['outer']['sha'],
                support=truth.sum(0).tolist(), quota=quota.sum(0).tolist(), rows=rows,
                delta=rows['sum']['support_ap']-rows['global']['support_ap'], ci=ci,
                scope='Same trained four-epoch head. Local reads depend on global queries. '
                      'Local term alone is not a separately trained classifier; AP comparison is not causal attribution.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);d=p.parse_args().data
    r=run(d);audit.save(d/'ci33_ground01'/'readout_audit.json',r)
    for k,v in r['rows'].items():print(k,v['support_ap'],v['total'],v['restriction_ap'])
    print(r['delta'],r['ci'])

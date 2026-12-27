"""Where does within-owner supervision have a direct target? No label-conditioned prediction."""
import argparse
from pathlib import Path
import numpy as np
from ci33_common_errors import RUN, archive, check_inputs, axis, dec, audit, read, check, count
from ci33_moments import SETS


def analyze(y,spec,live,static,field,expected):
    def prediction(v):
        return axis.read(v[:,0],v[:,1],spec)>=dec.logit(spec['tau'])
    coarse=live.copy();coarse[:,:,:4]=field[:,:,:4]
    b,s,c=map(prediction,(live,static,coarse))
    wrong=(b!=y)[:,:4]; same=wrong&(b[:,:4]==s[:,:4])&(b[:,:4]==c[:,:4])
    check([int(wrong.sum()),int(same.sum())]==expected,'Reference errors')
    result={}
    for j,*ids in SETS:
        support=y[:,[k for k in ids if k<19]]; restriction=y[:,[k for k in ids if k>=19]]
        a=support.any(1); r=restriction.any(1)
        positive_pair=a&~support.all(1);negative_pair=r&~restriction.all(1)
        masks={'all':np.ones(len(y),bool),'no_report':~a&~r,'only_support':a&~r,'only_restriction':~a&r,'both':a&r,
               'support_pair':positive_pair,'restriction_pair':negative_pair,'no_pair':~positive_pair&~negative_pair}
        out={}
        for tag,m in masks.items():
            out[tag]=dict(n=int(m.sum()),wrong=int((wrong[:,j]&m).sum()),common=int((same[:,j]&m).sum()),
                          fp=int((wrong[:,j]&m&~y[:,j]).sum()),fn=int((wrong[:,j]&m&y[:,j]).sum()),
                          common_fp=int((same[:,j]&m&~y[:,j]).sum()),common_fn=int((same[:,j]&m&y[:,j]).sum()))
        for key in out['all']:
            check(out['all'][key]==sum(out[k][key] for k in ('no_report','only_support','only_restriction','both')),'Partition')
        result[str(j)]=out
    totals={scope:{key:{tag:sum(result[str(j)][key][tag] for j in which) for tag in result['0']['all']}
                  for key in result['0']} for scope,which in [('side',(2,3)),('front',(0,1)),('all',range(4))]}
    return dict(n=len(y),f1=count(y,b),by_action=result,totals=totals)


def run(data):
    r=archive(data,data/'ci33_lift01','outer')
    with np.load(data/'ci33_ground01'/'outer.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],r['names'])
        pilot=analyze(r['y'],r['spec'],r['views']['live'],r['views']['static'],d['field'],[2325,1957])
    root=data/'ci33_jec_reference01';h=read(root/'verified.json');m=read(root/'manifest.json')
    _,y,g,names,*_=check_inputs(data,data/RUN)
    check(h['bit_mismatch']==0 and h['source']==audit.sha(root/'outputs.npz') and
          m['head']==audit.sha(data/RUN/'epoch_12.pth'),'Development source')
    with np.load(root/'outputs.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],names)
        dev=analyze(y,m['spec'],d['live'],d['static'],d['global'],[3412,2938])
    return dict(pilot=pilot,development=dev,code=audit.sha(Path(__file__)),pilot_source=r['source'],dev_source=h['source'],
                scope='Post-hoc label strata. One row per action bit, not per image. A comparison requires at least '
                      'one positive and one unreported label within one owner and polarity. Lack of a direct pair '
                      'does not imply lack of transferable visual information. Test used historically for selection.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    data=p.parse_args().data
    result=run(data)
    audit.save(data/'ci33_svtrain_scope.json',result)
    for split in ('pilot','development'):
        print(split,result[split]['f1'][::2])
        for tag,values in result[split]['totals'].items():
            print(tag,{k:[v['wrong'],v['common']] for k,v in values.items()})

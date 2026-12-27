"""Measure actual support visibility, action errors before/after signed readout, and matched confusion."""
import argparse
from pathlib import Path
import numpy as np
from ci33_svtrain_scope import audit,read,check,archive,RUN,check_inputs,axis,dec
from ci33_pair_audit import concordance
from ci33_mid_verify import ap


def describe(y,g,v,spec):
    z=axis.read(v[:,0],v[:,1],spec)
    q=dec.signed_readout(v[:,0],v[:,1],spec['edges'],spec['prior'],mode='mirror_only')
    cut=dec.logit(spec['tau']); w=np.asarray(spec['edges'])
    raw=q>=cut; b=z>=cut
    msg=np.logaddexp(0.,q[:,4:])
    np.testing.assert_allclose(z[:,:4]-q[:,:4],msg@w.T,rtol=0.,atol=1.e-12)
    details=[]
    for j in [2,3]:
        cols=13+3*(j-2)+np.arange(3);deny=cols+6
        s=y[:,cols].any(1); r=y[:,deny].any(1); truth=y[:,j]
        visible=(raw[:,cols]&y[:,cols]).any(1); exported=(b[:,cols]&y[:,cols]).any(1)
        prior=raw[:,j]; final=b[:,j]
        record={'direction':j}
        pos=msg[:,cols-4]@w[j,cols-4]; neg=msg[:,deny-4]@w[j,deny-4]
        np.testing.assert_allclose(pos+neg,z[:,j]-q[:,j],rtol=0.,atol=1.e-12)
        for k,m in [('neither',~s&~r),('both',s&r),('only_support',s&~r),('only_restriction',~s&r)]:
            p=m&truth; miss=p&~final; n=m&~truth
            record[k]=dict(n=int(m.sum()),positives=int(p.sum()),fp=int((final&n).sum()),
                           raw_fn=int((p&~prior).sum()),fn=int(miss.sum()),
                           rescued=int((p&~prior&final).sum()),new_miss=int((miss&prior).sum()),
                           raw_support_hit_miss=int((miss&visible).sum()),final_support_hit_miss=int((miss&exported).sum()),
                           missed_without_negative_edge=int((miss&(z[:,j]-neg<cut[j])).sum()),
                           raw_at_positive=int((p&visible).sum()),exported_at_positive=int((p&exported).sum()))
        # Compare presence of support within a reported restriction. No action/label mask enters inference.
        scores={'pre_message_action':q[:,j],'post_message_action':z[:,j],
                'support_strength':pos,'restriction_strength':neg,'support_peak':q[:,cols].max(1)}
        restriction=y[:,deny]@(1<<np.arange(3)); paired={}
        for key,u in scores.items():
            terms=[concordance(u,s,g,restriction==k) for k in range(1,8)]
            total=sum(t['pairs'] for t in terms)
            paired[key]=dict(auc=sum(t['wins_twice'] for t in terms)/(2*total),pairs=total,
                             ap_among_restrictions=ap(s[r],u[r]))
        record['ranking']=paired
        details.append(record)
    totals={k:{a:sum(v[k][a] for v in details) for a in details[0][k]} for k in ('neither','only_support','only_restriction','both')}
    return dict(n=len(y),by_direction=details,totals=totals)


def run(data):
    pilot=archive(data,data/'ci33_lift01','outer')
    ref=read(data/'ci33_svtrain_scope.json')
    root=data/'ci33_jec_reference01';m=read(root/'manifest.json')
    _,y,g,names,*_=check_inputs(data,data/RUN)
    check(ref['pilot_source']==pilot['source'] and ref['dev_source']==audit.sha(root/'outputs.npz') and
          m['head']==audit.sha(data/RUN/'epoch_12.pth'),'Input drift')
    out={'pilot':describe(pilot['y'],pilot['group'],pilot['views']['live'],pilot['spec'])}
    with np.load(root/'outputs.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(d['names'],names)
        out['development']=describe(y,g,d['live'],m['spec'])
    for k,v in out.items():
        check(sum(d['fn']+d['fp'] for d in v['totals'].values())==ref[k]['totals']['side']['all']['wrong'],'Ledger')
    return dict(out,source=audit.sha(data/'ci33_svtrain_scope.json'),code=audit.sha(Path(__file__)),
                scope='Ground-truth masks used only after image-only predictions. Support hit requires at least one '
                      'correctly identified reported support reason. Raw uses the same old thresholds as final. '
                      'No-negative-edge is a one-path intervention, not evidence of real-world causality.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    data=p.parse_args().data
    report=run(data)
    audit.save(data/'ci33_svtrain_conflict.json',report)
    for k in ('pilot','development'):
        print(k,report[k]['totals']['both'])
        for v in report[k]['by_direction']:print(v['direction'],{tag:round(st['auc'],4) for tag,st in v['ranking'].items()})

'''Frozen query geometry on real RGB, with counterfactual energy shifts only.'''
import argparse
from pathlib import Path
import numpy as np
import torch
import ci33_count_rgb as rgb
import ci33_risk_trial as trial
from ci33_increment import extract, norm, read
from ci33_daw import route


ARMS = ('pivot', 'gemini', 'static', 'opposite', 'radial_only')
PLAN = dict(primary='pivot', arms=list(ARMS), train=False, test=False, cache=False, batch=30,
            weight=rgb.rgb.WEIGHT, keep='joint longitudinal, raw reasons, 96 cells, score condition',
            gate='Both: macro action increase, matched TP >=8/3, no loss in reason macro and matched TP, '
                 'beat static and opposite, outer prefix p<.05. This tests transfer, not retraining.')


def center(z):return z-z.mean(-1,keepdim=True)


def decompose(anchor, delta):
    base, diff = center(anchor), center(delta)
    radius = base.square().sum(-1,keepdim=True).clamp_min(1.e-12)
    ratio = (base*diff).sum(-1,keepdim=True)/radius
    return base, diff-ratio*base, ratio


def pivots(m, s):
    c = s['c']; zero = m.cond(torch.zeros_like(c)); change = m.cond(c)-zero
    a, t, r = decompose(m.aq+zero, change)
    plain = norm(m.aq)
    literal = change-(change*plain).sum(-1,keepdim=True)*plain/(plain.square().sum(-1,keepdim=True)+1.e-6)
    wrong = decompose(m.aq+zero,change[:,[0,1,3,2]])[1]
    queries = dict(pivot=norm(a+t),gemini=norm(plain+literal),static=s['static'],
                   opposite=norm(a+wrong),radial_only=norm(a*(1+r)))
    err = (t*a).sum(-1).abs()/a.square().sum(-1).clamp_min(1.e-12)
    rgb.check(float(err.max())<2.e-5,'Projection not orthogonal')
    torch.testing.assert_close(norm(a*(1+r)+t),s['live'],rtol=0,atol=1.e-5)
    return {k:torch.cat((s['live'][:,:2], q[:,2:]),1) for k,q in queries.items()}, r[:,:,0]


@torch.no_grad()
def observe(p, raw, pars):
    h = p.net; m = h['detail']; s = extract(p.mod,h,raw,False)
    before,aux,_,_ = read(p.mod,h,s,s['live'])
    baseline = trial.observe(p,h,raw,pars,False)
    pair = lambda z:torch.stack(z.chunk(2),1).cpu().numpy()
    np.testing.assert_array_equal(pair(before['z']),baseline['views'])
    original, old = route(m,s,s['live'])
    rgb.check(torch.equal(old,aux['aa']),'Different baseline read')
    queries,ratio = pivots(m,s)
    for k, q in queries.items():
        score, att = route(m,s,q)
        rgb.check(torch.equal(score[:,:2],original[:,:2]) and torch.equal(att[:,:2],old[:,:2])
                  and (att.gt(0).sum(-1)==96).all(),'Address or front changed')
        baseline[k+'_shift'] = pair((score-original)[:,2:])
        baseline[k+'_changed'] = pair((att.gt(0)&old.eq(0)).sum(-1)[:,2:].byte())
    baseline.update(energy=pair(before['energy']), ratio=pair(ratio[:,2:]))
    return baseline


def calibration(data):
    source=data/'ci29_ci33bpe01/COMPLETE.json'
    rgb.check(rgb.audit.sha(source)==trial.RECEIPT,'Unverified moment parameters')
    par=rgb.read(source)['params']['bipolar']
    return [torch.as_tensor(np.asarray(par[k])[13:,1::2],device='cuda') for k in ('mean','coef')]


@torch.no_grad()
def run(data,root):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    p=rgb.rgb.setup(data,data/'ci33_mid01');ds,_,cal,outer,_,groups=rgb.prepare(data)
    scan=rgb.read(data/'ci27_scan01/data.json');pars=calibration(data)
    rgb.check(not set(groups[cal]) & set(groups[outer]),'Prefix leak')
    root.mkdir(exist_ok=False);out={'states':p.net['field'].states.cpu().numpy()}
    meta=dict(plan=PLAN,script=rgb.audit.sha(Path(__file__)),parent=rgb.audit.sha(data/'ci33_mid01/pilot_head.pth'))
    rgb.atomic(root/'manifest.json',meta);rgb.log(root,'init',primary=PLAN['primary'])
    for part,ids in [('outer',outer),('cal',cal)]:
        rows={};pos=0
        for batch,ix in rgb.batches(ds,ids,30,0):
            np.testing.assert_array_equal(ix,ids[pos:pos+len(ix)])
            rgb.check(all(rgb.file_sha256(ds.samples[i].image_path)==scan['hashes'][i] for i in ix),'RGB drift')
            raw=trial.run4.encode(p,batch['image'].cuda());record=observe(p,raw,pars)
            for k,v in record.items():rows.setdefault(k,[]).append(v)
            pos+=len(ix)
            if pos==30 or pos%600==0 or pos==len(ids):rgb.log(root,part,n=pos,peak=torch.cuda.max_memory_reserved()//2**20)
        rgb.check(pos==len(ids) and rgb.digest_state(p.net.state_dict())==PLAN['weight'],'Input coverage or weight change')
        out[part+'_names']=np.asarray([ds.samples[i].file_name for i in ids])
        out.update({part+'_'+k:np.concatenate(v) for k,v in rows.items()})
    rgb.check(rgb.digest_state(p.backbone.state_dict())==rgb.read(data/'ci29_ci33fine01/manifest.json')['frozen'],'Backbone drift')
    sha=rgb.atomic_npz(root/'pred.npz',**out)
    rgb.atomic(root/'COMPLETE.json',dict(sha=sha,n=3124,cal=1312,manifest=rgb.audit.sha(root/'manifest.json')))
    rgb.log(root,'complete',sha=sha)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--root',type=Path,required=True)
    run(**vars(ap.parse_args()))

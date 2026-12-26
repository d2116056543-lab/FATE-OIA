"""Source-disjoint residual learning, with paired controls on the same raw images."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import ci29_fold as fold
import ci29_parent as parent
import ci29_scope as scope
import ci29_train as train
from ci29_parent import check, read, sha, SEED

DESIGN=dict(train.DESIGN,primary='scope',lr=.00065,epochs=2,
    arms=['base','scope','seen','plain','pool','anonymous','wrong','bridge','direct','off_state'],
    fit='frozen SplitRead; four source folds; matched in-sample control; two fixed epochs; no test fit',
    supervision='weak predicates from reported reasons; opposite explicit states only',
    intervention='other-source encoded eight-cell bundle swap; no pixel-level location supervision',
    inference='final 16-state energy, original queries untouched; original and reflected RGB')


def validate_rows(p,group,idx,names,assign,values):
    check(np.array_equal(idx,p.fit) and names.tolist()==[p.ds.samples[i].file_name for i in p.fit],
          'Anchor identity/order changed')
    check(np.array_equal(assign,group[idx]) and set(assign)==set(range(4)), 'Wrong fold assignment')
    check(values.shape==(len(idx),2,41) and np.isfinite(values).all(), 'Invalid logits or energies')


def anchors(p):
    from fate_oia.engine.ci26_base import object_sha256,digest_state,load
    from fate_oia.engine.train_ci26 import shuffled
    root=Path('../ci29_fold_'+p.mode+'01')
    m=read(root/'manifest.json'); end=read(root/'COMPLETE.json')
    f=fold.folds(p.groups,p.fit); sizes=np.bincount(f[p.fit],minlength=4)
    check(m['identity']==end['identity']==object_sha256({k:v for k,v in m.items() if k!='identity'}),
          'Fold identity')
    check(m['script']==sha(Path(fold.__file__)) and m['parent_script']==sha(Path(parent.__file__)) and
          m['public']==p.public and m['mode']==p.mode and not m['test_labels_used'] and m['seed']==SEED and
          m['fit_sha']==object_sha256(p.fit) and m['fold_sha']==object_sha256(f.tolist()) and
          sizes.tolist()==m['fold_counts'] and m['epochs']==fold.EPOCHS and
          end['n']==m['fit']==len(p.fit) and m['steps']==end['steps']==math.ceil(len(p.fit)/30)*fold.EPOCHS,
          'Fold protocol drift')
    events=[json.loads(line) for line in (root/'events.jsonl').read_bytes().splitlines()]
    coverage=[x for x in events if x['event']=='coverage']
    check(events[-1]['event']=='complete' and len(coverage)==fold.EPOCHS,'Incomplete fold training')
    for i,c in enumerate(coverage,1):
        check(c['epoch']==i and c['n']==len(p.fit) and c['per_head']==(len(p.fit)-sizes).tolist() and
              c['order']==object_sha256(shuffled(p.fit,SEED+i)), 'Fold coverage mismatch')
    check(sha(root/'oof.npz')==end['file'] and sha(root/'resume.pth')==end['checkpoint'],'Fold files changed')
    with np.load(root/'oof.npz',allow_pickle=False) as a:
        idx=a['idx']; values=a['values']
        validate_rows(p,f,idx,a['names'],a['fold'],values)
    ck=load(root/'resume.pth'); state=ck['model']
    check(ck['identity']==m['identity'] and ck['step']==m['steps'] and digest_state(state)==end['heads'],
          'Unmatched fold weights')
    def stack(key):
        return torch.stack([state[str(k)+'.field.'+key] for k in range(4)]).cuda()
    p.bias=stack('prior')[:,4:].logit(); p.signs=stack('signs')*F.softplus(stack('factor'))
    p.anchors=torch.zeros(len(f),2,41,device='cuda'); p.anchors[idx]=torch.from_numpy(values).cuda()
    p.fold=torch.as_tensor(f,device='cuda')
    lookup={g:i for i,g in enumerate(dict.fromkeys(p.groups))}
    p.group=torch.tensor([lookup[g] for g in p.groups],device='cuda')
    z=p.anchors[idx]
    check(torch.allclose(p.mod.addon.marginal(z[:,:,25:],p.net['field'].states),z[:,:,:4],atol=1.e-5,rtol=1.e-5),
          'Fold logits not from final energies')
    return dict(identity=m['identity'],file=end['file'],checkpoint=end['checkpoint'],fold_counts=m['fold_counts'])


def build(p):
    h=scope.Adapter(p.net['local'].geo)
    models=nn.ModuleDict({k:copy.deepcopy(h) for k in ('scope','seen','plain','pool','anonymous')})
    for k in ('plain','pool'):
        models[k].action.mode=models[k].reason.mode=k
    return models.to(p.net['field'].prior.device)


def objective(p,models,raw,ids,y):
    avg=raw.mean(2); ix=torch.as_tensor(ids,device=raw.device)
    base=p.anchors[ix]; owners=p.fold[ix]; groups=p.group[ix]
    losses=[]
    for key,h in models.items():
        slot=int(key=='seen'); j=(owners+slot)%4
        cost,action=h.loss(p,raw,avg,base[:,slot],y,p.bias[j],p.signs[j],key=='anonymous',groups)
        losses.append(cost)
    return torch.stack(losses)


def clip(models):
    grams=[]
    for h in models.values():
        for parts in ([*h.action.parameters(),h.bridge,h.scale],
                      [*h.reason.parameters(),*h.state.parameters(),*h.report.parameters()]):
            grams.append(nn.utils.clip_grad_norm_(parts,1.,error_if_nonfinite=True))
    return grams


@torch.no_grad()
def predict(p,models,raw,x,z,seed):
    field=p.net['field']; local=p.net['local']; sr=p.mod.reader; d=p.mod.addon
    orig=sr.update(d,local,x,*sr.propose(local,raw,x['z']))
    check(torch.equal(orig['z'],z),'Wrong local prediction')
    energy=orig['energy']; bias=field.prior[4:].logit(); signs=field.signs*F.softplus(field.factor)
    avg=raw.mean(2); out=dict(base=z)
    def inject(h,da,dr):
        return scope.resolve(d,field.states,z,energy,da,dr,bias,signs,h.bridge.sigmoid())['z']
    for key,h in models.items():
        r=h(raw,avg,z,anonymous=key=='anonymous')
        out[key]=inject(h,r['da'],r['dr'])
        if key!='scope':
            continue
        da,dr=r['da'],r['dr']; za=torch.zeros_like(da); zr=torch.zeros_like(dr)
        check(torch.equal(inject(h,za,zr),z),'Zero correction changed baseline')
        wrong=h(raw,avg,z,wrong=True)
        for name in ('ai','ri'):
            check(torch.equal(wrong[name].flatten(1).sort(1).values,r[name].flatten(1).sort(1).values),
                  'Wrong-scope control changed read budget')
        out['wrong']=inject(h,wrong['da'],wrong['dr'])
        out['bridge']=inject(h,za,dr); out['direct']=inject(h,da,zr)
        untyped=h.decode(h.action.contrast(r['a']),h.reason.contrast(r['r']),True)
        out['off_state']=inject(h,da,untyped['dr'])
        check(torch.equal(out['direct'][:,4:],z[:,4:]) and torch.equal(out['bridge'][:,4:],out[key][:,4:]),
              'Cross-branch leak')
        out.update(ai=r['ai'].byte(),ri=r['ri'].byte(),da=da,dr=dr,state=r['state'],report=r['report'],
                   support=scope.support(z,dr,bias,signs)*h.bridge.sigmoid(),energy=energy)
    return out


if __name__=='__main__':
    train.main(design=DESIGN,builder=build,objective=objective,predictor=predict,prepare_inputs=anchors,clip=clip)

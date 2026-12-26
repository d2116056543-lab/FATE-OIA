"""Action address intervention: change the condition sent to the query, not to the scorer."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import ci29_parent as parent
import ci33_witness as model
import ci30_predicate as dec
import ci33_axis as axis
import ci30_audit as audit
from ci33_trial import encode

check=parent.check
read=parent.read
RUN='ci29_ci33full01'
ID='9990edad90ed005e2117af887d396da4607794bcce1eb64b73e8e33f4cffc429'


def build(mod,ck):
    state=ck['model']
    base=mod.exchange.Field(state['field.prior'],torch.ones(16)/16.,state['field.signs'])
    net=nn.ModuleDict({'field':mod.addon.Field(base),'detail':model.Witness()})
    net.load_state_dict(state,strict=True)
    return net.eval().requires_grad_(False)


def predict(mod,net,raw,mode):
    # Replace only the input to the learned query MLP. The visual residual,
    # direct vote, and multiplicative scorer still receive the true condition.
    def override(module,args):
        c,=args
        if mode=='static':return (torch.zeros_like(c),)
        if mode=='swap':return (c[:,[1,0,3,2]],)
        if mode=='no_product':return (torch.zeros_like(c),)
        raise ValueError(mode)
    if mode=='live':return model.predict(mod,net,raw,'paired')
    target=net['detail'].path[2] if mode=='no_product' else net['detail'].cond
    hook=target.register_forward_pre_hook(override)
    try:return model.predict(mod,net,raw,'paired')
    finally:hook.remove()


def compare_path(base,other,mode):
    for key in ('c','hr','ar'):
        check(torch.equal(base[2][key],other[2][key]),'Not an isolated intervention: '+key)
    a,b=base[2]['aa'],other[2]['aa']
    check(torch.equal(base[1]['z'][:,4:],other[1]['z'][:,4:]),'Reason path changed')
    check((a.gt(0).sum(-1)==96).all() and (b.gt(0).sum(-1)==96).all(),'Budget')
    if mode=='no_product':check(torch.equal(a,b) and torch.equal(base[2]['h'],other[2]['h']),'Retrieval drift')
    return torch.stack((((a>0)&(b>0)).sum(-1).float()/96.,.5*(a-b).abs().sum(-1)),dim=-1)


@torch.no_grad()
def replay(root):
    from fate_oia.engine.ci26_base import OrderedImages,log,atomic,digest_state,object_sha256,truth
    from fate_oia.engine.ci27_data import data
    from fate_oia.engine.train_ci26 import source_id,check_batch_names
    from fate_oia.engine.ci27_replay import atomic_npz
    src=Path('..')/RUN;m=read(src/'manifest.json');e=read(src/'COMPLETE.json');best=e['best']
    check(m['identity']==ID==e['identity'] and e['exact'] and e['n']==4572,'Identity')
    old=read(Path('../ci28_splitread01/manifest.json'))
    check(source_id()==old['source'] and old['identity']==parent.TASK,'Dataset code')
    check(all(parent.sha(Path(__file__).parent/k)==s for k,s in m['scripts'].items() if k!='ci33_full.py'),'Method code')
    ckfile=src/('epoch_%02d.pth'%best['epoch']);check(parent.sha(ckfile)==best['checkpoint'],'Head hash')
    ck=torch.load(ckfile,map_location='cpu',weights_only=True);spec=ck['spec']
    mod=parent.modules(old);net=build(mod,ck).cuda();cfg,opt,ds,test=data()
    p=SimpleNamespace(mod=mod,backbone=mod.trunk.RegSmall(Path('../dinov2_vits14_reg4_pretrain.pth')).cuda().eval())
    check(digest_state(net.state_dict())==best['weights'] and digest_state(p.backbone.state_dict())==m['public'],'Weights')
    names=[v.file_name for v in test.samples];check(object_sha256(names)==m['test_names'],'Order')
    loader=OrderedImages(test,cfg,30,3,parent.SEED+1)
    meta=dict(parent=ID,epoch=best['epoch'],weights=best['weights'],models=1,n=4572,independent_test=False,
              source={f.name:parent.sha(f) for f in sorted(Path(__file__).parent.glob('*.py'))})
    meta['identity']=object_sha256(meta);root.mkdir(exist_ok=False);atomic(root/'manifest.json',meta)
    log(root,'init',epoch=best['epoch'],identity=meta['identity']);pos=0;rows={}
    def add(k,t):rows.setdefault(k,[]).append(t.cpu().numpy())
    modes=['static','swap','no_product']
    for b in loader.order(range(4572)):
        n=check_batch_names([b],names,pos);raw=encode(p,b['image'].cuda(non_blocking=True))
        actual=predict(mod,net,raw,'live')
        add('native',actual[1]['z'][:n]);add('flip',actual[1]['z'][n:]);add('y',truth(b).bool())
        for k in modes:
            ablated=predict(mod,net,raw,k)
            add(k+'_path',torch.stack(compare_path(actual,ablated,k).chunk(2),1))
            add(k+'_action',torch.stack(ablated[1]['z'][:,:4].chunk(2),1))
        pos+=n;del raw,actual,ablated
        if pos==n or pos%1200==0 or pos==4572:log(root,'eval',n=pos)
    a={k:np.concatenate(v) for k,v in rows.items()};tau=np.array(spec['tau'])
    check(pos==4572 and digest_state(net.state_dict())==best['weights'] and digest_state(p.backbone.state_dict())==m['public'],'Drift')
    ref=src/('epoch_%02d.npz'%best['epoch']);check(parent.sha(ref)==best['pred'],'Reference digest')
    with np.load(ref,allow_pickle=False) as f:
        for k,j in [('native','z'),('flip','flip'),('y','y')]:np.testing.assert_array_equal(a[k],f[j])
        z=axis.read(a['native'],a['flip'],spec);bits=dec.sigmoid(z)>=tau;np.testing.assert_array_equal(bits,f['pred'])
    scores={}
    for k in modes:
        v=a[k+'_action'];q=axis.read(np.c_[v[:,0],a['native'][:,4:]],np.c_[v[:,1],a['flip'][:,4:]],spec)
        p0=dec.sigmoid(q);scores[k]=audit.evaluate(a['y'],p0>=tau,p0,bits)['f1']
    digest=atomic_npz(root/'probe.npz',names=np.array(names),**a)
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],exact=True,n=pos,files={'probe.npz':digest},scores=scores))
    log(root,'complete',scores=scores,n=pos)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);replay(ap.parse_args().root)

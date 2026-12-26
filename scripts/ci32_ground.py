"""Learn spatial predicates on the RGB frame that actually owns each annotation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

import ci29_parent as parent
from ci29_parent import check, sha, SEED

ROOT = Path('E:/sbw/BDD100K')
FIELDS = ['direct', 'alternative', 'motor_footprint', 'parallel_solid', 'parallel_dashed',
          'curb', 'crossing', 'vulnerable_footprint']
WEIGHT = [2., 3., 6., 10., 18., 15., 18., 35.]


def paths(stem, split):
    return (ROOT/'bdd100k_images/bdd100k/images/100k'/split/(stem+'.jpg'),
            ROOT/'bdd100k_labels/bdd100k/labels/100k'/split/(stem+'.json'),
            ROOT/'bdd100k_drivable_maps/bdd100k/drivable_maps/labels'/split/(stem+'_drivable_id.png'))


def find(stem):
    for split in ('train','val'):
        row = paths(stem, split)
        if all(q.is_file() for q in row):
            return (stem, split, sha(row[0]))
    return None


def line_points(poly):
    # Old BDD polylines encode Bezier handles with C,C followed by the next endpoint.
    points = []
    i = 0
    while i < len(poly):
        x, y = poly[i][:2]
        if points and i+2 < len(poly) and poly[i][2:] == ['C'] and poly[i+1][2:] == ['C']:
            p0 = np.array(points[-1]); p1,p2,p3 = np.array([a[:2] for a in poly[i:i+3]])
            for t in np.linspace(0.,1.,13)[1:]:
                u = 1.-t
                points.append(tuple(u**3*p0 + 3*u*u*t*p1 + 3*u*t*t*p2 + t**3*p3))
            i += 3
        else:
            points.append((x,y)); i += 1
    return [(min(79,max(0,int(x/16))),min(44,max(0,int(y/16)))) for x,y in points]


def target(drive, objects):
    check(drive.shape == (45,80) and drive.max() <= 2, 'Expected a raw drivable ID mask')
    canvases = [Image.new('L',(80,45)) for _ in FIELDS]
    draw = [ImageDraw.Draw(c) for c in canvases]
    lane = any(x['category'].startswith('lane/') for x in objects)
    boxes = any('box2d' in x for x in objects)
    for x in objects:
        c, a = x['category'], x.get('attributes',{})
        if c.startswith('lane/') and x.get('poly2d'):
            if c == 'lane/crosswalk': k = 6
            elif c == 'lane/road curb': k = 5
            elif a.get('direction') == 'parallel' and a.get('style') in ('solid','dashed'):
                k = 3 if a['style']=='solid' else 4
            else: continue
            pt = line_points(x['poly2d'])
            if len(pt) >= 2: draw[k].line(pt,fill=1,width=2)
        elif 'box2d' in x and c in ('car','bus','truck','train','person','rider','motor','bike'):
            b=x['box2d']; k=2 if c in ('car','bus','truck','train') else 7
            top = b['y2'] - .32*(b['y2']-b['y1'])
            draw[k].rectangle((int(b['x1']/16),int(top/16),int(b['x2']/16),int(b['y2']/16)),fill=1)
    arr = np.stack([np.asarray(c) for c in canvases],axis=2)
    arr[...,0],arr[...,1] = drive==1,drive==2
    observed = np.array([drive.any(),drive.any(),boxes,lane,lane,lane,lane,boxes],np.float32)
    return arr,observed


class References(torch.utils.data.Dataset):
    def __init__(self,rows): self.rows=rows
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        from fate_oia.transforms import FixedSizeResizeTransform
        stem,split,_ = self.rows[i]
        rgb,js,seg = paths(stem,split)
        desc = json.loads(js.read_bytes())
        check(desc['name']==stem and len(desc['frames'])==1, 'Annotation frame mismatch')
        with Image.open(rgb) as im:
            check(im.size==(1280,720),'Reference size')
            img = FixedSizeResizeTransform(360,640)(im)
        with Image.open(seg) as im:
            check(im.size==(1280,720),'Mask size')
            drive = np.asarray(im.resize((80,45),Image.Resampling.NEAREST))
        y,mask=target(drive,desc['frames'][0]['objects'])
        return img,y,mask,i


class Ground(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(1152,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,len(FIELDS)))
        self.register_buffer('weight',torch.tensor(WEIGHT))

    def forward(self,raw):
        b=len(raw)
        q=self.head(raw.detach()).view(b,9,16,5,5,-1).permute(0,1,3,2,4,5).reshape(b,45,80,-1)
        return q - self.weight.log()

    def objective(self,q,y,mask):
        per=F.binary_cross_entropy_with_logits(q+self.weight.log(),y,pos_weight=self.weight,reduction='none')
        return (per.mean((1,2))*mask).sum()/mask.sum().clamp_min(1)


def references(p):
    from fate_oia.engine.ci26_base import prefix
    from fate_oia.engine.ci27_data import data
    scan=parent.read(Path('../ci27_scan01/data.json'))
    test = p.eval_ds if p.mode=='full' else data()[3]
    blocked={prefix(s.file_name) for s in test.samples}
    excluded=set(scan['test_hashes']) | set(scan['hashes'])
    keys = lambda rows: {prefix(p.ds.samples[i].file_name) for i in rows}
    fit=keys(p.fit) - blocked
    if p.mode=='pilot':
        check(not fit & keys(p.outer+p.cal),'Group contamination')
        valid=keys(p.cal)-blocked
    else:
        valid={s for s in fit if int(hashlib.sha256(s.encode()).hexdigest()[:5],16)%12==0}
        fit-=valid
    rows=[[],[]]; used=set(); skips=Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in pool.map(find, sorted(fit|valid)):
            if row is None: skips['missing']+=1; continue
            key,split,h=row
            if h in excluded or h in used: skips['overlap']+=1; continue
            used.add(h); rows[int(key in valid)].append(row)
    check(len(rows[0])>3000 and len(rows[1])>200,'Unexpected reference pool')
    return rows,dict(skips)


def run(root,mode):
    from fate_oia.engine.ci26_base import atomic,log,object_sha256,digest_state
    from fate_oia.engine.train_ci26 import verify_space
    root.mkdir(exist_ok=False)
    p=parent.prepare(mode)
    log(root,'loaded',mode=mode,free=verify_space(root,p.opt))
    rows,skips=references(p)
    epochs=2
    meta=dict(script=sha(Path(__file__)),public=p.public,parent=p.ck,mode=mode,fields=FIELDS,weights=WEIGHT,
              epochs=epochs,seed=SEED,n=list(map(len,rows)),excluded=skips,split=object_sha256(rows),
              training='RGB reference and its own spatial annotations, no OIA targets',features_cached=False)
    meta['identity']=object_sha256(meta)
    atomic(root/'manifest.json',meta)
    atomic(root/'membership.json',rows)
    log(root,'membership',n=meta['n'],excluded=skips)
    torch.manual_seed(SEED)
    net=Ground().cuda()
    arms=nn.ModuleDict({'real':net,'displaced':copy.deepcopy(net)})
    opt=torch.optim.AdamW(arms.parameters(),lr=.002,weight_decay=.02)
    def loader(train):
        return torch.utils.data.DataLoader(References(rows[int(not train)]),batch_size=30,
                shuffle=train,num_workers=4,persistent_workers=train,pin_memory=True,
                generator=torch.Generator().manual_seed(SEED))
    ld=loader(True)
    for ep in range(epochs):
        seen=[]; positive=torch.zeros(len(FIELDS),device='cuda')
        for j,(rgb,y,m,i) in enumerate(ld):
            seen.extend(i.tolist()); y=y.cuda().float(); m=m.cuda()
            raw=p.mod.driver.encode(p.backbone,rgb.cuda(),p.mod.source)
            positive+=(y*m[:,None,None]).sum((0,1,2))
            t=ep*len(ld)+j+1
            lr=.002*min(t/12,1.)*(.60+.40*math.cos(math.pi*t/(epochs*len(ld))))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            losses=torch.stack([model.objective(model(raw),label,m) for model,label in
                                [(net,y),(arms['displaced'],y.roll(40,2))]])
            losses.sum().backward()
            for model in arms.values():
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                if not j: check(model.head[0].weight.grad.norm()>0,'No spatial gradient')
            opt.step(); del raw
            if j%40==0 or j+1==len(ld): log(root,'step',epoch=ep+1,n=len(seen),loss=losses.tolist())
        check(sorted(seen)==list(range(len(rows[0]))) and (positive>0).all(),'Coverage issue')
        log(root,'coverage',epoch=ep+1,n=len(seen),pixels=positive.tolist())
        atomic(root/'ground.pth',dict(meta=meta,state=arms.state_dict(),epoch=ep+1))
    del ld
    arms.eval(); stats={}; seen=[]
    with torch.no_grad():
        for rgb,y,m,i in loader(False):
            seen.extend(i.tolist()); y=y.cuda().float(); m=m.cuda()[:,None,None,:]
            raw=p.mod.driver.encode(p.backbone,rgb.cuda(),p.mod.source)
            pred={k:h(raw).sigmoid() for k,h in arms.items()}
            pred['wrong_side']=pred['real'].flip(2)
            for k,q in pred.items():
                b=q>.5
                v=torch.stack([(b*y*m).sum((0,1,2)),(b*m).sum((0,1,2)),(y*m).sum((0,1,2)),
                               ((q-y).square()*m).sum((0,1,2)),m.sum((0,1,2))*3600]).double()
                stats[k]=stats.get(k,0)+v
            del raw
    check(seen==list(range(len(rows[1]))) and digest_state(p.backbone.state_dict())==p.public,'Bad replay')
    result={}
    for k,(tp,pos,gt,sse,n) in stats.items():
        result[k]=dict(iou=(tp/(pos+gt-tp).clamp_min(1)).tolist(),brier=(sse/n).tolist(),
                       tp=tp.tolist(),pos=pos.tolist(),truth=gt.tolist())
    atomic(root/'COMPLETE.json',dict(identity=meta['identity'],n=meta['n'],evaluation=result,
                                     model=sha(root/'ground.pth'),membership=sha(root/'membership.json')))
    log(root,'complete',n=len(seen),iou={k:v['iou'] for k,v in result.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--mode',choices=['pilot','full'],required=True)
    run(**vars(ap.parse_args()))

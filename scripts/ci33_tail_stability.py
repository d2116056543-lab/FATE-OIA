"""Cross-half directional derivatives of the training loss, not generalization scores."""
import argparse
from pathlib import Path
import torch
from ci33_full_verify import check, read, digest, audit
import ci33_tail_axes as axes


def analyze(root):
    torch.set_num_threads(2); torch.set_float32_matmul_precision('highest')
    m=read(root/'manifest.json');meta=read(root/'directions.json');path=root/'sketch.pth'
    check(m['identity']==digest({k:v for k,v in m.items() if k!='identity'}) and audit.sha(path)==meta['sketch'] and
          audit.sha(Path(axes.__file__))==m['code']['ci33_tail_axes.py'],'Sketch or source drift')
    a=torch.load(path,weights_only=True,map_location='cpu');v=a['sum'].double()/32
    check(a['identity']==m['identity'] and a['step']==64 and v.shape==(2,8,384,1536),'Partial sketch')
    u=axes.unit(v);edits=[axes.build(h)[0] for h in v]
    for row in edits:
        for k in axes.ARMS:row[k+'_side']=row[k]-row['shared']
    def project(d,g):return ((-d.double())*g).sum((-2,-1))
    results={}
    for k in edits[0]:
        d=axes.unit(torch.stack([e[k] for e in edits]).double());sim=float((d[0]*d[1]).sum())
        if k in meta['half_cosine']:check(abs(sim-meta['half_cosine'][k])<.00005,'CPU/GPU directions differ')
        within=torch.stack([project(d[i],u[i]) for i in (0,1)])
        cross=torch.stack([project(d[i],u[1-i]) for i in (0,1)])
        raw=torch.stack([project(d[i],v[1-i]) for i in (0,1)])
        results[k]=dict(stability=sim,own_cosine=within.tolist(),other_cosine=cross.tolist(),
                        other_derivative=(-raw).tolist(),both_improve_count=int((cross>0).all(0).sum()),
                        other_mean_cosine=cross.mean(0).tolist(),mean_lateral=float(cross[:,2:].mean()),
                        mean_action=float(cross[:,0].mean()),mean_reason_derivative=float(-raw[:,1:].sum(1).mean()))
        print(k,'stability, action, lateral, both positive:',round(sim,5),round(float(cross[:,0].mean()),5),
              round(float(cross[:,2:].mean()),5),results[k]['both_improve_count'],flush=True)
    return dict(identity=m['identity'],source=meta['sketch'],function=audit.sha(Path(__file__)),
                n=1920,rows_per_half=960,paired_by='alternating batches, not source-disjoint',
                scope='Training-side first-order sensitivity. No new RGB inference. No finite-step, OOD or F1 claim.',
                labels=['action','longitudinal',*[list(x) for x in axes.PAIRS]],
                raw_cosine=(u[0]*u[1]).sum((-2,-1)).tolist(),results=results)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args()
    audit.save(a.root/'stability.json',analyze(a.root))

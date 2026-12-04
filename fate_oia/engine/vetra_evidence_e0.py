"""Frozen Replay V2 opportunity test. Never fit weights, thresholds or a router."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from fate_oia.engine.collect_vetra_tta_outputs import checkpoint_inference_scales
from fate_oia.engine.train_aie_oia import build_model, canonical_model_state_dict, load_config, make_dataset, make_loader
from fate_oia.utils.vetra_stage_contracts import sha256_file

WEIGHT = "720cae7af5836921f16599be5d980cf5576772b29ad475b06373b11733122415"
DEPLOY = "11bf799c83750612cea1b089b548371a5c5af673af474b8a73124e80dac9d821"
ARMS = ("fixed", "counter", "uncovered", "conditional", "swapped")

def decode_action(logits, flip, d):
    alpha = d["original_weight"]
    x = alpha * logits.float().cpu() + (1-alpha) * flip
    u = (x-d["mean"]) / d["scale"]
    p = (u @ d["coefficient"].T + d["intercept"]).softmax(-1)
    bits = ((d["class_codes"][:, None] >> torch.arange(4)) & 1).float()
    return (p @ bits >= d["action_thresholds"]).numpy()

def reread(model, out, refs, sa, sr, replace_first=False, replace_second=False):
    mod=model.action_evidence
    field=out["conditioned_patch_layers"]
    b,l,_,dim=field.shape
    h,w=mod.deformable.grid_hw
    xy=(refs[...,None,None,:]+out["sampling_offsets"]).clamp(0,1)*2-1
    values=[]
    for layer in range(l):
        grid=xy[:,:,:,layer].reshape(b,-1,1,2)
        s=F.grid_sample(field[:,layer].transpose(1,2).reshape(b,dim,h,w),grid,
                        mode="bilinear",padding_mode="border",align_corners=True)
        values.append(s.squeeze(-1).transpose(1,2).reshape(b,4,4,-1,dim))
    local=(torch.stack(values,dim=3)*out["sampling_weights"][...,None]).sum((3,4))
    if replace_first:
        local = torch.cat((local[:, :, :2].roll(1, 0), local[:, :, 2:]), 2)
    if replace_second:
        local = torch.cat((local[:, :, :2], local[:, :, :2]), 2)
    fused=out["global_token"]+local
    fused=mod.fusion_norm(fused+mod.fusion_ffn(fused))
    grouped=fused.reshape(b*4,4,dim)
    evid=(grouped+mod.group_attention(grouped,grouped,grouped,need_weights=False)[0]).reshape_as(fused)
    c=model.action_contribution(evid,out["action_logits_primary"], action_scale=sa)
    r=model.reason_private(out["reason_nodes_primary"],out["patch_tokens_by_layer_raw"],evid,
        out["evidence_map"],c["bounded_contribution"],out["predicate_attention"],
        out["predicate_probs"],out["reason_logits_primary"],reason_scale=sr)
    return c["action_logits_final"],r["reason_logits_final"]

@torch.inference_mode(False)
def gate_probe(model, reason_nodes, first, second, labels):
    # Audit the feature interface using the checkpoint's existing reason query and prediction head.
    with torch.enable_grad():
        model.requires_grad_(False)
        a, b = first.detach().float().clone(), second.detach().float().clone().requires_grad_()
        nodes, truth = reason_nodes.detach().float().clone(), labels.float().detach().clone()
        norms = []
        for gate in (0., .5, 1.):
            gated = b.detach() + (1.-gate)*(b-b.detach())
            values = torch.cat((a,gated),2).flatten(1,2)
            mod = model.reason_private
            q = mod.action_query(nodes)
            logits = (q @ mod.action_key(values).transpose(1,2)) / mod.dim**.5
            reason = mod.delta_head(logits.softmax(-1) @ values).squeeze(-1)
            grad, = torch.autograd.grad(F.binary_cross_entropy_with_logits(reason,truth),b)
            norms.append(float(grad.norm()))
    return norms

def route(out, hw, swapped=False):
    # Coarse maps are available before the second local read. Never score options by their fine values.
    h,w=hw
    ref=out["reference_point"].float()
    coords=torch.stack(torch.meshgrid(torch.linspace(0,1,h,device=ref.device),
                                      torch.linspace(0,1,w,device=ref.device),indexing="ij")[::-1],-1).reshape(-1,2)
    prior=out["evidence_map"][:,:,2:].float().clamp_min(1e-12)
    first=ref[:,:,:2].roll(1,0) if swapped else ref[:,:,:2]
    dist=torch.cdist(coords.expand(*first.shape[:2],-1,-1),first).amin(-1)
    # A coarse alternative is the peak favoured by other action queries relative to this action.
    cross=(prior.sum(1,keepdim=True)-prior)/3
    counter_score=cross.clamp_min(1e-12).log()-prior.log()
    def pick(score):
        score=score.clone()
        i=score[:,:,0].argmax(-1)
        anchor=coords[i]
        gap=(coords-anchor[:,:,None,:]).square().sum(-1).sqrt()
        j=(score[:,:,1]+gap.clamp(max=.35)*2).argmax(-1)
        return torch.cat((ref[:,:,:2],coords[torch.stack((i,j),-1)]),2)
    return pick(counter_score+dist[:,:,None,:]),pick(prior.log()+4*dist[:,:,None,:])

def value_route(out, hw, first_local, counter, uncovered):
    # Choose between the SAME two coarse candidate addresses using the actual first read.
    # Only pooled 5x8 coarse descriptors enter selection; no candidate fine values or labels.
    h,w=hw
    field=out["conditioned_patch_layers"].float().mean(1)
    b,_,dim=field.shape
    coarse=F.adaptive_avg_pool2d(field.transpose(1,2).reshape(b,dim,h,w),(5,8))
    first=F.normalize(first_local.float(),dim=-1)
    def redundancy(addr):
        grid=addr[:,:,2:].float().reshape(b,-1,1,2)*2-1
        v=F.grid_sample(coarse,grid,mode="bilinear",padding_mode="border",align_corners=True)
        v=F.normalize(v.squeeze(-1).transpose(1,2).reshape(b,4,2,dim),dim=-1)
        return torch.einsum("bakd,bafd->bakf",v,first).amax(-1)
    pick_counter=redundancy(counter)<redundancy(uncovered)
    tail=torch.where(pick_counter[...,None],counter[:,:,2:],uncovered[:,:,2:])
    return torch.cat((out["reference_point"][:,:,:2].float(),tail),2)

def metrics(y,p):
    tp=(y&p).sum(0); fp=(~y&p).sum(0); fn=(y&~p).sum(0)
    num=2*tp; den=num+fp+fn
    return {"mF1":float(np.mean(num/np.maximum(den,1))),"oF1":float(num.sum()/max(den.sum(),1)),
            "TP":tp.tolist(),"FP":fp.tolist(),"FN":fn.tolist()}

def summary(y,p):
    return {"action":metrics(y[:,:4],p[:,:4]),"reason":metrics(y[:,4:],p[:,4:])}

def assess(y,arr):
    base=arr[0]; result={}
    for name,p in zip(ARMS,arr):
        wrong=base[:,:4]!=y[:,:4]
        multi=(base[:,:4]==y[:,:4]).all(1)&((y[:,4:]&~base[:,4:]).any(1))
        rng=np.random.default_rng(421)
        ds=[]
        for _ in range(500):
            ix=rng.integers(0,len(y),len(y)); aa=summary(y[ix],p[ix]); bb=summary(y[ix],base[ix])
            ds.append([aa[k]["mF1"]-bb[k]["mF1"] for k in ("action","reason")])
        result[name]=dict(scores=summary(y,p),delta_macro_ci95=np.quantile(ds,[.025,.975],axis=0).tolist(),
            action_fixes=int((wrong&(p[:,:4]==y[:,:4])).sum()),action_harms=int((~wrong&(p[:,:4]!=y[:,:4])).sum()),
            correct_actions_missed_reason_images=int(multi.sum()),
            recovered_reasons=int((y[multi,4:] & ~base[multi,4:] & p[multi,4:]).sum()),
            introduced_reason_fp=int((~y[multi,4:] & ~base[multi,4:] & p[multi,4:]).sum()),
            lost_reason_tp=int((y[multi,4:] & base[multi,4:] & ~p[multi,4:]).sum()))
    # Joint oracle uses the same candidate for both tasks. Never report as an available policy.
    errors=(arr[:3]!=y[None]).astype(float)
    idx=(errors[:,:,:4].mean(2)+errors[:,:,4:].mean(2)).argmin(0)
    result["joint_hindsight_only"]=summary(y,arr[idx,np.arange(len(y))])
    return result

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    for k in ("config","root","backbone","out"): ap.add_argument("--"+k,required=True,type=Path)
    ap.add_argument("--samples",type=int,default=512)
    ap.add_argument("--batch",type=int,default=4)
    ap.add_argument("--split",choices=("train_audit","test"),default="train_audit")
    ap.add_argument("--path-audit",action="store_true")
    ap.add_argument("--value-route",action="store_true")
    ap.add_argument("--offset",type=int,default=0)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    w=a.root/"checkpoint_stage_b_continued.pth"; dp=a.root/"stage_c/deploy_final_train_only/vetra_from_scratch_deploy.pth"
    if sha256_file(w).lower()!=WEIGHT or sha256_file(dp).lower()!=DEPLOY: raise ValueError("Replay identity mismatch")
    cfg=load_config(a.config); cfg["backbone"]["pretrained_weights"]=str(a.backbone)
    model=build_model(cfg,torch.device("cuda")); ck=torch.load(w,map_location="cpu",weights_only=False)
    model.load_state_dict(canonical_model_state_dict(ck["model"]),strict=True); model.eval()
    sa,sr=checkpoint_inference_scales(ck,cfg); del ck
    d=torch.load(dp,map_location="cpu",weights_only=False)
    cache=torch.load(a.root/"stage_c/tta_outputs.pt",map_location="cpu",weights_only=False)
    orig,fl=cache["original"][a.split],cache["flip"][a.split]
    if cache["metadata"]["stage_a_checkpoint_sha256"].lower()!=WEIGHT: raise ValueError("cache lineage mismatch")
    if orig["file_name"]!=fl["file_name"] or len(orig["file_name"])!=len(set(orig["file_name"])): raise ValueError("cache IDs")
    full_orig,full_flip=cache["original"]["test"],cache["flip"]["test"]
    if full_orig["file_name"]!=full_flip["file_name"]: raise ValueError("test cache IDs")
    cached_test=summary(torch.cat([full_orig["action_target"],full_orig["reason_target"]],1).bool().numpy(),
       np.concatenate([decode_action(full_orig["action_final"],full_flip["action_final"],d),
                       (full_orig["reason_final"].sigmoid()>=d["reason_thresholds"]).numpy()],1))
    if max(abs(cached_test[k]["mF1"]-v) for k,v in (("action",.7311010296),("reason",.4058934055)))>1e-5:
        raise RuntimeError("cached deployed baseline is not reproducible")
    ds=make_dataset(cfg,"test" if a.split=="test" else "train")
    byname={s.file_name:i for i,s in enumerate(ds.samples)}
    ix=sorted(range(len(orig["file_name"])),key=lambda i:hashlib.sha256(orig["file_name"][i].encode()).digest())[a.offset:a.offset+a.samples]
    if not ix: raise ValueError("empty diagnostic sample")
    loader=make_loader(Subset(ds,[byname[orig["file_name"][i]] for i in ix]),a.batch,False,0,cfg)
    preds=[]; ys=[]; paths=[]; cursor=0; baseline_changes=0; total_reads=0; addr_changes=0; max_replay_delta=0.
    effect_sums = np.zeros((3,2)); gate_norms = None
    guided_changes = 0
    for batch in loader:
        n=len(batch["image"]); rows=ix[cursor:cursor+n]; cursor+=n
        names=batch["file_name"]; assert list(names)==[orig["file_name"][i] for i in rows]
        y=torch.cat((batch["action"],batch["reason"]),1)
        assert torch.equal(y,torch.cat((orig["action_target"][rows],orig["reason_target"][rows]),1))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            field=model.encode_images(batch["image"].cuda())
            o=model.decode_from_field(field,action_scale=sa,reason_scale=sr)
            ref=o["reference_point"].float()
            c,u=route(o,model.action_evidence.deformable.grid_hw)
            cs,us=route(o,model.action_evidence.deformable.grid_hw,True)
            # Use per-probe first reads before group attention, not late read values.
            mod=model.action_evidence
            baseq=mod.probe_query_norm(o["action_nodes_primary"].detach()[:,:,None]+mod.role_embeddings[None,None])
            local=mod.deformable(baseq[:,:,:2],o["conditioned_patch_layers"],o["evidence_map"][:,:,:2])["local_token"]
            first=o["global_token"][:,:,:2]+local
            first=mod.fusion_norm(first+mod.fusion_ffn(first))
            head=model.action_contribution
            r=(head.norm(first)*head.weight[None,:,None,:]).sum(-1)+head.bias[None,:,:2]
            s=r.sum(-1).float()
            # Raw 0.5 operating point, global hard remaining correction range, not the deployed combo boundary.
            can_flip=(o["action_logits_primary"].float().abs()<sa*head.kappa)
            toward=can_flip & ((1-(s/head.kappa).tanh().square())>.5)
            selected=torch.where(toward[:,:,None,None],c,u)
            swapped=torch.where(toward.roll(1,0)[:,:,None,None],cs,us)
            if a.value_route:
                with torch.autocast("cuda",enabled=False):
                    selected=value_route(o,mod.deformable.grid_hw,local,c,u)
                    swapped=value_route(o,mod.deformable.grid_hw,local.roll(1,0),c,u)
            if a.path_audit:
                # Replace only the first local observations, holding image and first addresses fixed.
                other = o["global_token"][:,:,:2] + local.roll(1,0)
                other = mod.fusion_norm(other+mod.fusion_ffn(other))
                r_alt = (head.norm(other)*head.weight[None,:,None,:]).sum(-1)+head.bias[None,:,:2]
                alt_mask = can_flip & ((1-(r_alt.sum(-1).float()/head.kappa).tanh().square())>.5)
                alt = torch.where(alt_mask[:,:,None,None],c,u)
                if a.value_route:
                    alt = swapped
                actual = reread(model,o,selected,sa,sr)
                fixed = reread(model,o,selected,sa,sr,replace_first=True)
                rerouted = reread(model,o,alt,sa,sr,replace_first=True)
                guided_changes += int(((alt[:,:,2:]-selected[:,:,2:]).abs().sum(-1)>1e-5).sum())
                for idx,(lhs,rhs) in enumerate(((actual,fixed),(actual,rerouted),(fixed,rerouted))):
                    effect_sums[idx] += [float((l.float()-r.float()).abs().mean(1).sum()) for l,r in zip(lhs,rhs)]
                if gate_norms is None:
                    with torch.autocast("cuda",enabled=False):
                        gate_norms=gate_probe(model,o["reason_nodes_primary"],first,o["evidence_token"][:,:,2:],batch["reason"].cuda())
            addr_changes+=int(((selected[:,:,2:]-swapped[:,:,2:]).abs().sum(-1)>1e-5).sum())
            total_reads+=n*8
            one=[]
            for j,centres in enumerate([o["reference_point"],c,u,selected,swapped]):
                al,rl=reread(model,o,centres,sa,sr)
                if j==0:
                    # Exact original-coordinate check, not a loose F1-only identity test.
                    err=max(float((al.float()-o["action_logits_final"].float()).abs().max()),
                            float((rl.float()-o["reason_logits_final"].float()).abs().max()))
                    max_replay_delta=max(max_replay_delta,err)
                    if err>.10: raise ValueError(f"reference reread drift {err}")
                    al,rl=o["action_logits_final"],o["reason_logits_final"]
                pred=np.concatenate([decode_action(al,fl["action_final"][rows],d),
                          (rl.float().cpu().sigmoid()>=d["reason_thresholds"]).numpy()],1)
                one.append(pred)
            from_cache=np.concatenate([decode_action(orig["action_final"][rows],fl["action_final"][rows],d),
                         (orig["reason_final"][rows].sigmoid()>=d["reason_thresholds"]).numpy()],1)
            baseline_changes+=int((one[0]!=from_cache).sum())
        preds.append(np.stack(one));ys.append(y.bool().numpy());paths.extend(names)
        if cursor%64==0: print(f"evaluated {cursor}/{len(ix)}",flush=True)
    p=np.concatenate(preds,axis=1); y=np.concatenate(ys)
    np.savez_compressed(a.out/"paired.npz",names=np.array(paths),labels=y,predictions=p)
    report=dict(split=a.split,n=len(ix),offset=a.offset,value_route=a.value_route,fixed_test_replay=cached_test,trained_steps=0,
       replay_max_logit_drift=max_replay_delta,baseline_prediction_bits_changed_vs_cache=baseline_changes,
       changed_second_addresses_vs_swapped=addr_changes,second_addresses=total_reads,
       arms=assess(y,p),note="Frozen, original-view changes with a cached flip. Existing dense reason head, grouped probes and fixed evidence-map prior. Not a trained sequential router or gradient-routing test.")
    if a.path_audit:
        report["path_audit"] = dict(guide_changed_addresses=guided_changes, compared_addresses=total_reads,
            mean_abs_logit_by_action_reason=(effect_sums/len(y)).tolist(), order=["direct","total","guidance"],
            reason_input_gradient_norm_first_batch_by_gate_0_half_1=gate_norms)
    (a.out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"DONE {a.out}",flush=True)

if __name__=="__main__":
    main()

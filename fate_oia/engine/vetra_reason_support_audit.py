"""Frozen factorial audit of probe addresses and the spatial prior used by reasons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from . import vetra_evidence_e0 as e0


def sampling_maps(refs, offsets, weights, hw):
    h, w = hw
    xy = (refs[..., None, None, :] + offsets.float()).clamp(0, 1)
    x, y = xy[..., 0] * (w - 1), xy[..., 1] * (h - 1)
    x0, y0 = x.floor().long(), y.floor().long()
    mass = x.new_zeros(*x.shape[:3], h * w)
    for dx in (0, 1):
        for dy in (0, 1):
            ix, iy = (x0 + dx).clamp_max(w - 1), (y0 + dy).clamp_max(h - 1)
            wx = x - x0 if dx else 1 - (x - x0)
            wy = y - y0 if dy else 1 - (y - y0)
            mass.scatter_add_(-1, (iy * w + ix).flatten(-2), (weights.float() * wx * wy).flatten(-2))
    assert torch.allclose(mass.sum(-1), torch.ones_like(mass[..., 0]), atol=.02)
    return mass / mass.sum(-1, keepdim=True)


def local_readout(model, field, out, attention, mask, scale):
    head = model.reason_private
    scores = attention.float() * mask[:, None, None, :]
    scores /= scores.sum((2, 3), keepdim=True).clamp_min(1e-12)
    private = sum(torch.einsum("brn,bnd->brd", scores[:, :, l], layer(field[:, l]))
                  for l, layer in enumerate(head.field_values))
    private = private + head.private_attention(private, private, private, need_weights=False)[0]
    delta = head.delta_head(private).squeeze(-1)
    scale = torch.as_tensor(scale, device=delta.device)
    return out["reason_logits_primary"] + scale * head.kappa * (delta / head.kappa).tanh()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for key in ("config", "root", "backbone", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = e0.load_config(args.config)
    cfg["backbone"]["pretrained_weights"] = str(args.backbone)
    w = args.root / "checkpoint_stage_b_continued.pth"
    deploy = args.root / "stage_c/deploy_final_train_only/vetra_from_scratch_deploy.pth"
    assert e0.sha256_file(w).lower() == e0.WEIGHT and e0.sha256_file(deploy).lower() == e0.DEPLOY
    model = e0.build_model(cfg, torch.device("cuda")).eval()
    ck = torch.load(w, map_location="cpu", weights_only=False)
    model.load_state_dict(e0.canonical_model_state_dict(ck["model"]), strict=True)
    sa, sr = e0.checkpoint_inference_scales(ck, cfg)
    del ck
    d = torch.load(deploy, map_location="cpu", weights_only=False)
    cache = torch.load(args.root / "stage_c/tta_outputs.pt", map_location="cpu", weights_only=False)
    orig, flip = (cache[k]["train_audit"] for k in ("original", "flip"))
    assert cache["metadata"]["stage_a_checkpoint_sha256"].lower() == e0.WEIGHT
    assert orig["file_name"] == flip["file_name"]
    ds = e0.make_dataset(cfg, "train")
    byname = {s.file_name: i for i, s in enumerate(ds.samples)}
    ordered = sorted(range(len(orig["file_name"])), key=lambda i: hashlib.sha256(orig["file_name"][i].encode()).digest())
    indices = ordered[args.offset:args.offset + args.samples]
    if not indices:
        raise ValueError("No train_audit images in requested range")
    loader = e0.make_loader(Subset(ds, [byname[orig["file_name"][i]] for i in indices]), 4, False, 0, cfg)
    logits, actions, labels, names = [], [], [], []
    arm_names = ["fixed_original", "fixed_actual", "fixed_shuffled", "dynamic_original", "dynamic_actual", "dynamic_shuffled",
                 "dynamic_actual_erase", "dynamic_actual_sham", "local_real", "local_sham"]
    for batch in loader:
        rows = indices[len(names):len(names) + len(batch["image"])]
        assert list(batch["file_name"]) == [orig["file_name"][i] for i in rows]
        target = torch.cat((batch["action"], batch["reason"]), dim=-1)
        assert torch.equal(target, torch.cat((orig["action_target"][rows], orig["reason_target"][rows]), dim=-1))
        names.extend(batch["file_name"])
        labels.append(target.bool().numpy())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.decode_from_field(model.encode_images(batch["image"].cuda()), action_scale=sa, reason_scale=sr)
            mod = model.action_evidence
            hw = mod.deformable.grid_hw
            baseq = mod.probe_query_norm(out["action_nodes_primary"].detach()[:, :, None] + mod.role_embeddings[None, None])
            local = mod.deformable(baseq[:, :, :2], out["conditioned_patch_layers"], out["evidence_map"][:, :, :2])["local_token"]
            dynamic = e0.value_route(out, hw, local, *e0.route(out, hw))
            batch_logits, batch_actions = [], []
            for ref in (out["reference_point"], dynamic):
                actual = sampling_maps(ref.float(), out["sampling_offsets"], out["sampling_weights"], hw)
                for maps in (out["evidence_map"], actual, actual.roll(1, 0)):
                    al, rl = e0.reread(model, dict(out, evidence_map=maps), ref, sa, sr)
                    batch_actions.append(e0.decode_action(al, flip["action_final"][rows], d))
                    batch_logits.append(rl.float().cpu().numpy())
            # Only the private reason reader sees the replacement. Both arms pay for 16 cells.
            strength = actual[:, :, 2:].sum((1, 2))
            mask = torch.zeros_like(strength, dtype=torch.bool).scatter_(1, strength.topk(16, dim=-1).indices, True)
            sham = mask.reshape(-1, *hw).roll(hw[1] // 2, -1).reshape_as(mask)
            field = out["patch_tokens_by_layer_raw"]
            for region in (mask, sham):
                modified = torch.where(region[:, None, :, None], field.mean(2, keepdim=True), field)
                al, rl = e0.reread(model, dict(out, evidence_map=actual, patch_tokens_by_layer_raw=modified), dynamic, sa, sr)
                batch_logits.append(rl.float().cpu().numpy())
                batch_actions.append(e0.decode_action(al, flip["action_final"][rows], d))
            # Preserve the checkpoint's global reason query and action path for both local reads.
            captured = []
            def capture(module, inputs, outputs):
                captured.append(outputs["reason_private_attention"])
            hook = model.reason_private.register_forward_hook(capture)
            try:
                e0.reread(model, dict(out, evidence_map=actual), dynamic, sa, sr)
            finally:
                hook.remove()
            for region in (mask, sham):
                rl = local_readout(model, field, out, captured[0], region, sr)
                batch_logits.append(rl.float().cpu().numpy())
                batch_actions.append(batch_actions[4])
            np.testing.assert_array_equal(batch_logits[0], out["reason_logits_final"].float().cpu().numpy())
            assert np.array_equal(batch_actions[0], batch_actions[1]) and np.array_equal(batch_actions[3], batch_actions[4])
        logits.append(np.stack(batch_logits))
        actions.append(np.stack(batch_actions))
    z, act, y = np.concatenate(logits, 1), np.concatenate(actions, 1), np.concatenate(labels)
    threshold = torch.logit(d["reason_thresholds"].float()).numpy()
    rp = z >= threshold
    base = rp[0]
    y_reason = y[:, 4:]
    fixed_miss = y_reason & ~base
    fixed_tn = ~y_reason & ~base
    n = int(len(y))
    report = {"split": "train_audit", "offset": args.offset, "n": n, "trained_steps": 0, "arms": {}}
    for i, arm in enumerate(arm_names):
        pred = rp[i]
        delta = z[i] - z[0]
        report["arms"][arm] = {
            "metrics": e0.summary(y, np.concatenate((act[i], pred), axis=1)),
            "recovered_FN": int((fixed_miss & pred).sum()), "new_FP": int((fixed_tn & pred).sum()),
            "lost_TP": int((base & ~pred & y_reason).sum()), "removed_FP": int((base & ~pred & ~y_reason).sum()),
            "mean_delta_missed": float(delta[fixed_miss].mean()), "mean_delta_true_negative": float(delta[fixed_tn].mean()),
        }
    np.savez_compressed(args.out / "paired.npz", names=names, labels=y, arms=arm_names,
                        reason_logits=z, action_bits=act, reason_logit_threshold=threshold)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("finished", n, flush=True)


if __name__ == "__main__":
    main()

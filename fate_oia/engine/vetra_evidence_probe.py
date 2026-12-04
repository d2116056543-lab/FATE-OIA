"""Cache train-only probe inputs with a single original-view encoding per image."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from . import vetra_evidence_e0 as e0
from .vetra_reason_support_audit import sampling_maps


def deployed_margin(logits, flip, d):
    weight = d["original_weight"]
    mixed = weight * logits.float().cpu() + (1 - weight) * flip
    standardized = (mixed - d["mean"]) / d["scale"]
    joint = (standardized @ d["coefficient"].T + d["intercept"]).softmax(-1)
    bits = ((d["class_codes"][:, None] >> torch.arange(4)) & 1).float()
    margin = joint @ bits - d["action_thresholds"]
    assert np.array_equal((margin >= 0).numpy(), e0.decode_action(logits, flip, d))
    return margin


@torch.inference_mode()
def collect(args):
    cfg = e0.load_config(args.config)
    cfg["backbone"]["pretrained_weights"] = str(args.backbone)
    weight = args.root / "checkpoint_stage_b_continued.pth"
    deploy = args.root / "stage_c/deploy_final_train_only/vetra_from_scratch_deploy.pth"
    assert e0.sha256_file(weight).lower() == e0.WEIGHT and e0.sha256_file(deploy).lower() == e0.DEPLOY
    model = e0.build_model(cfg, torch.device("cuda")).eval()
    ck = torch.load(weight, map_location="cpu", weights_only=False)
    model.load_state_dict(e0.canonical_model_state_dict(ck["model"]), strict=True)
    sa, sr = e0.checkpoint_inference_scales(ck, cfg)
    del ck
    d = torch.load(deploy, map_location="cpu", weights_only=False)
    cache = torch.load(args.root / "stage_c/tta_outputs.pt", map_location="cpu", weights_only=False)
    assert cache["metadata"]["stage_a_checkpoint_sha256"].lower() == e0.WEIGHT
    train = e0.make_dataset(cfg, "train")
    train_names = {s.file_name for s in train.samples}
    reserved = {k: set(cache["original"][k]["file_name"]) for k in ("train_calib", "train_audit", "test")}
    fit = train_names - reserved["train_calib"] - reserved["train_audit"]
    assert not (fit & reserved["test"] or reserved["train_calib"] & reserved["train_audit"])
    args.out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        dest = args.out / (split + ".pt")
        if dest.exists():
            raise FileExistsError(dest)
        ds = train if split != "test" else e0.make_dataset(cfg, "test")
        byname = {s.file_name: i for i, s in enumerate(ds.samples)}
        names = sorted(fit if split == "train_fit" else reserved[split],
                       key=lambda s: hashlib.sha256(s.encode()).digest())
        if split == "train_fit":
            names = names[:args.fit_count]
        cached = None if split == "train_fit" else cache["flip"][split]
        positions = {} if cached is None else {s: i for i, s in enumerate(cached["file_name"])}
        loader = e0.make_loader(Subset(ds, [byname[s] for s in names]), 4, False, 0, cfg)
        batches = {}
        seen = []
        for batch in loader:
            ids = list(batch["file_name"])
            seen.extend(ids)
            image = batch["image"].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.decode_from_field(model.encode_images(image), action_scale=sa, reason_scale=sr)
                mod = model.action_evidence
                hw = mod.deformable.grid_hw
                query = mod.probe_query_norm(out["action_nodes_primary"][:, :, None] + mod.role_embeddings[None, None])
                first = mod.deformable(query[:, :, :2], out["conditioned_patch_layers"], out["evidence_map"][:, :, :2])["local_token"]
                with torch.autocast("cuda", enabled=False):
                    dynamic = e0.value_route(out, hw, first, *e0.route(out, hw))
                support = sampling_maps(dynamic, out["sampling_offsets"], out["sampling_weights"], hw)
                strength = support[:, :, 2:].sum((1, 2)).reshape(-1, 1, *hw)
                slots = F.adaptive_avg_pool2d(strength, (9, 16)).flatten(1).topk(6, dim=1).indices
                raw = out["patch_tokens_by_layer_raw"][:, :2]
                b, l, _, c = raw.shape
                win = F.adaptive_avg_pool2d(raw.permute(0, 1, 3, 2).reshape(b, l*c, *hw).float(), (9, 16)).flatten(2).transpose(1, 2)
                row = dict(grid=win.half().cpu(), slots=slots.cpu(), z=out["reason_logits_final"].float().cpu(),
                           y=torch.cat((batch["action"], batch["reason"]), 1).bool())
                if cached is not None:
                    idx = [positions[s] for s in ids]
                    fl = cached["action_final"][idx]
                    assert torch.equal(cached["action_target"][idx].bool(), batch["action"].bool())
                    for name, logits in (("base", out["action_logits_final"]),
                                         ("selected", e0.reread(model, out, dynamic, sa, sr)[0]),
                                         ("substituted", e0.reread(model, out, dynamic, sa, sr, replace_second=True)[0])):
                        row[name] = deployed_margin(logits, fl, d)
            for key, value in row.items():
                batches.setdefault(key, []).append(value)
            if len(seen) % 256 == 0:
                print(split, len(seen), "/", len(names), flush=True)
        assert seen == names
        tmp = dest.with_suffix(".partial")
        torch.save(dict(names=names, threshold=torch.logit(d["reason_thresholds"].float()),
                        **{k: torch.cat(v) for k, v in batches.items()}), tmp)
        tmp.replace(dest)
        print("saved", split, len(seen), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "out", "backbone", "config"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--fit-count", type=int, default=2048)
    p.add_argument("--splits", nargs="+", choices=("train_fit", "train_calib", "train_audit", "test"),
                   default=["train_fit", "train_calib", "train_audit"])
    collect(p.parse_args())

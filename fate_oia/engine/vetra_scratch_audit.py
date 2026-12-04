"""Paired pilot analysis and first-read/second-route interventions on a locked epoch."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Subset

from .train_aie_oia import build_model, compatible_checkpoint_state_dict, load_config, make_dataset, make_loader
from .train_aie_oia import attach_grammar_masks, compute_counter_confidence
from fate_oia.datasets.aie_splits import stable_split_ids
from fate_oia.datasets.aie_structured_evidence import AIEStructuredEvidenceBuilder
from fate_oia.losses.aie_losses import evidence_censored_reason_asl_loss


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def predictions(logits, thresholds):
    threshold = torch.as_tensor(thresholds).float().clamp(1e-5, 1 - 1e-5).logit()
    return ((logits.float() - threshold).sigmoid() >= 0.5).numpy()


def scores(labels, pred):
    values = []
    for cols in (slice(0, 4), slice(4, None)):
        y, p = labels[:, cols], pred[:, cols]
        numerator = 2 * (p & y).sum(0)
        denominator = p.sum(0) + y.sum(0)
        values.extend(((numerator / denominator.clip(1)).mean(), numerator.sum() / denominator.sum().clip(1)))
    return np.array(values)


def pairs(labels, a, b):
    rng = np.random.default_rng(47)
    estimates = []
    for _ in range(1000):
        ix = rng.integers(len(labels), size=len(labels))
        estimates.append(scores(labels[ix], b[ix]) - scores(labels[ix], a[ix]))
    return {"delta": (scores(labels, b) - scores(labels, a)).tolist(),
            "image_bootstrap_95": np.quantile(estimates, [0.025, 0.975], axis=0).tolist()}


def swap_first_read(module, args, result):
    return dict(result, local_token=result["local_token"].flip((2,)))


@torch.no_grad()
def intervene(model, loader, scales):
    variants = ("own", "other_route", "other_first", "other_both", "other_geometry", "other_mixture", "zero_witness", "donor_witness")
    records = {variant: [] for variant in variants}
    names = []
    offsets = []
    for batch in loader:
        names.extend(batch["file_name"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            field = model.encode_images(batch["image"].cuda())
            own_heads = {"offset_head": [], "weight_head": []}
            for variant in variants:
                first_changed = variant in ("other_first", "other_both")
                route_changed = variant in ("other_route", "other_both", "other_geometry", "other_mixture")
                # Flipping two probes is an involution. This lets the direct
                # first-read values and the values driving the next query vary independently.
                model.action_evidence.route_control = "swap" if first_changed != route_changed else "own"
                with ExitStack() as hooks:
                    if variant == "own":
                        for name, outputs in own_heads.items():
                            def save(module, args, output, dest=outputs):
                                dest.append(output)
                            handle = getattr(model.action_evidence.deformable, name).register_forward_hook(save)
                            hooks.callback(handle.remove)
                    if variant in ("other_geometry", "other_mixture"):
                        name = "weight_head" if variant == "other_geometry" else "offset_head"
                        outputs = iter(own_heads[name])
                        handle = getattr(model.action_evidence.deformable, name).register_forward_hook(
                            lambda module, args, output: next(outputs))
                        hooks.callback(handle.remove)
                    if first_changed:
                        def first_only(module, args, output):
                            handle.remove()
                            return swap_first_read(module, args, output)
                        handle = model.action_evidence.deformable.register_forward_hook(first_only)
                        hooks.callback(handle.remove)
                    if variant in ("zero_witness", "donor_witness"):
                        def replace_contrast(module, args, kwargs):
                            value = kwargs["local_contrast"]
                            replace = value.roll(1, dims=0) if variant == "donor_witness" else torch.zeros_like(value)
                            return args, dict(kwargs, local_contrast=replace)
                        handle = model.reason_private.register_forward_pre_hook(replace_contrast, with_kwargs=True)
                        hooks.callback(handle.remove)
                    out = model.decode_from_field(field, action_scale=scales["action"], reason_scale=scales["reason"])
                if variant in ("own", "other_route"):
                    coords = (out["reference_point"][..., None, None, :] + out["sampling_offsets"]).clamp(0, 1)
                    if variant == "own":
                        reference = coords
                    else:
                        offsets.append((coords[:, :, 2:] - reference[:, :, 2:]).abs().float().mean().item())
                records[variant].append(torch.cat((out["action_logits_final"], out["reason_logits_final"]), 1).float().cpu())
    return names, {k: torch.cat(v) for k, v in records.items()}, float(np.mean(offsets))


def gradient_audit(model, cfg, scales):
    ds = make_dataset(cfg, "train")
    ids = [s.file_name for s in ds.samples]
    data = cfg["data"]
    fit = stable_split_ids(ids, data["split_seed"], data["train_calib_fraction"], data["train_audit_count"])["train_fit"]
    random.Random(data["split_seed"]).shuffle(fit)
    indices = {n: i for i, n in enumerate(ids)}
    batch = next(iter(make_loader(Subset(ds, [indices[n] for n in fit[:4]]), 4, False, 0, cfg)))
    y = batch["reason"].cuda()
    structured = AIEStructuredEvidenceBuilder(cfg["primary"]["scene_predicates"], data["bdd100k_root"]).build(
        batch["file_name"], device=torch.device("cuda"))
    counter = load_config("configs/aie_reason_counter_evidence.yaml")
    model.train()
    model.action_evidence.route_control = "own"
    field = model.encode_images(batch["image"].cuda())
    result, reference = {}, None
    for mode in ("witness", "offset_supervised"):
        torch.manual_seed(19)
        model.action_evidence.sequential_mode = mode
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.decode_from_field(field, action_scale=scales["action"], reason_scale=scales["reason"])
            attach_grammar_masks(out, model)
            confidence = compute_counter_confidence(out, structured, y, counter)
            loss = evidence_censored_reason_asl_loss(out["reason_logits_final_train"], y, confidence)
        value = out["reason_logits_final_train"].detach()
        if reference is not None:
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        reference = value
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True)
        norms = {n: float(g.float().norm()) for (n, _), g in zip(named, grads) if g is not None and g.count_nonzero()}
        outside = {n: v for n, v in norms.items() if not n.startswith("reason_private.")}
        expected = {"action_evidence.deformable.offset_head." + k for k in ("weight", "bias")} if mode == "offset_supervised" else set()
        assert outside.keys() == expected, outside
        result[mode] = {"reason_loss": float(loss), "outside_reason_private": outside}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--arm", choices=("witness", "offset_supervised", "direct_witness"), default="witness")
    parser.add_argument("--paired-only", action="store_true", help="Compare only the trained arm and its fixed control.")
    args = parser.parse_args()
    epoch = f"epoch_{args.epoch:03d}"
    root = args.root
    target = root / f"audit_{args.arm}_{epoch}.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("high")
    arms = ("fixed", args.arm) if args.paired_only else tuple(dict.fromkeys(("fixed", "sequential", "witness", args.arm)))
    paired, metrics, locked = {}, {}, {}
    for arm in arms:
        d = root / arm / epoch
        ids = read_json(d / "file_names_test.json")
        truth = torch.cat([torch.load(d / f"labels_{k}_test.pt") for k in ("action", "reason")], 1).bool().numpy()
        if arm == "fixed":
            names, labels = ids, truth
        assert ids == names and np.array_equal(labels, truth)
        logits = torch.cat([torch.load(d / f"{k}_logits_final_test.pt") for k in ("action", "reason")], 1)
        threshold = read_json(d / "calibration.json")["threshold_prob"]
        if arm == "fixed":
            shared = threshold
        p = predictions(logits, shared)
        locked[arm] = {"scores": scores(labels, p).tolist(), "positive_rate": p.mean(0).tolist()}
        paired[arm] = predictions(logits, threshold)
        metrics[arm] = scores(labels, paired[arm]).tolist()
        logged = read_json(d / "metrics_summary.json")["deploy"]
        np.testing.assert_allclose(metrics[arm], [logged[k] for k in ("Act_mF1", "Act_oF1", "Exp_mF1", "Exp_oF1")], atol=1e-6)
    cfg = load_config(root / f"{args.arm}.yaml")
    ds = make_dataset(cfg, "test")
    by_name = {row.file_name: i for i, row in enumerate(ds.samples)}
    loader = make_loader(Subset(ds, [by_name[n] for n in names]), 4, False, 0, cfg)
    model = build_model(cfg, torch.device("cuda")).eval()
    checkpoint = torch.load(root / args.arm / f"checkpoint_{epoch}.pth", map_location="cpu")
    assert checkpoint["manifest"]["external_task_checkpoint"] is None
    model.load_state_dict(compatible_checkpoint_state_dict(model, checkpoint["model"]), strict=True)
    ordered, result, shift = intervene(model, loader, checkpoint["inference_scales"])
    assert ordered == names
    replay = {k: predictions(v, threshold) for k, v in result.items()}
    for key in ("zero_witness", "donor_witness"):
        torch.testing.assert_close(result[key][:, :4], result["own"][:, :4], rtol=0, atol=0)
    report = {"epoch": args.epoch, "images": len(names), "metric_order": ["Act_mF1", "Act_oF1", "Exp_mF1", "Exp_oF1"],
              "training_arms": metrics, "relative_to_fixed": {k: pairs(labels, paired["fixed"], paired[k]) for k in arms[1:]},
              "common_fixed_thresholds": locked, "tested_arm": args.arm,
              "gradient_audit": gradient_audit(model, cfg, checkpoint["inference_scales"]),
              "replay_bit_mismatch": int((paired[args.arm] != replay["own"]).sum()),
              "mean_abs_second_coordinate_change": shift, "intervention_scores": {k: scores(labels, p).tolist() for k, p in replay.items()},
              "own_minus_control": {k: pairs(labels, p, replay["own"]) for k, p in replay.items() if k != "own"},
              "first_route_interaction": (scores(labels, replay["own"]) - scores(labels, replay["other_route"])
                                          - scores(labels, replay["other_first"]) + scores(labels, replay["other_both"])).tolist()}
    target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

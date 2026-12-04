"""Summarize sample support and measure inference cost on the same single images."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .train_aie_oia import build_model, compatible_checkpoint_state_dict, load_config, make_dataset, collate, stable_split_ids


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    path = root / "support_and_timing.json"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("high")
    cfg = load_config(root / "fixed.yaml")
    ds = make_dataset(cfg, "train")
    rows = {s.file_name: s for s in ds.samples}
    data = cfg["data"]
    splits = stable_split_ids(list(rows), data["split_seed"], data["train_calib_fraction"], data["train_audit_count"])
    random.Random(data["split_seed"]).shuffle(splits["train_fit"])
    pos = {k: np.sum([rows[i].reason for i in splits[k][:n]], axis=0).tolist()
           for k, n in (("train_fit", 384), ("train_calib", 256), ("train_audit", 256))}
    test = make_dataset(cfg, "test")
    images = [collate([test[i]])["image"].cuda() for i in range(16)]
    model = build_model(cfg, torch.device("cuda")).eval()
    ckpt = torch.load(root / "witness/checkpoint_epoch_001.pth", map_location="cpu")
    model.load_state_dict(compatible_checkpoint_state_dict(model, ckpt["model"]), strict=True)
    times = {k: [] for k in ("fixed", "sequential", "witness")}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(64):
            im = images[i % len(images)]
            modes = list(times)
            random.Random(92 + i).shuffle(modes)
            for k in modes:
                model.action_evidence.sequential_mode = k
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = model(im, action_scale=ckpt["inference_scales"]["action"],
                               reason_scale=ckpt["inference_scales"]["reason"])
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                del result
                if i >= 16:
                    times[k].append(elapsed)
    report = {"gpu": torch.cuda.get_device_name(), "timing": "batch=1 image tensor already on GPU; encoder plus heads; 16 warmups and 48 timed per path",
              "reason_positive_counts": pos, "median_p90_ms": {k: np.percentile(v, [50, 90]).tolist() for k, v in times.items()}}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

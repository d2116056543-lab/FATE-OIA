"""Continue a verified Replay checkpoint, evaluating each epoch sequentially."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


METRIC_KEYS = ("Act_mF1", "Act_oF1", "Exp_mF1", "Exp_oF1", "Act_mAP", "Exp_mAP")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def append_row(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value) + "\n")


def extension_config(base, epochs):
    cfg = copy.deepcopy(base)
    cfg["experiment"]["name"] = "vetra_replay_v2_low_lr_extension"
    cfg["training"]["epochs"] = epochs
    cfg["runtime"]["print_every_optimizer_updates"] = 20
    cfg["runtime"]["max_reserved_memory_gb"] = 36.0
    return cfg


def train_command(python, config, root, source, epoch, epochs, batch, accum, workers):
    command = [python, "-u", "-m", "fate_oia.engine.train_aie_oia",
               "--config", str(config), "--output-dir", str(root / "train"),
               "--run-kind", "pilot", "--epochs", str(epochs),
               "--stop-after-epoch", str(epoch), "--batch-size", str(batch),
               "--gradient-accumulation-steps", str(accum),
               "--num-workers", str(workers), "--device", "cuda"]
    command += (["--init-model-checkpoint", str(source)] if epoch == 0
                else ["--resume", str(root / "train" / "checkpoint_latest.pth")])
    return command


def deploy_command(python, outputs, checkpoint, directory, prior):
    return [python, "-u", "-m", "fate_oia.engine.export_vetra_from_scratch_deploy",
            "--outputs", str(outputs), "--source-checkpoint", str(checkpoint),
            "--output-dir", str(directory), "--original-weight", "0.75",
            "--regularization-c", "1", "--fit-splits", "train_calib", "train_audit",
            "--reason-fit-splits", "train_calib", "train_audit", "--folds", "5",
            "--select-hyperparameters", "--candidate-original-weights", "0.75",
            "--candidate-regularization-cs", "0.1", "1", "10",
            "--reason-threshold-mode", "prior_anchored_train_oof",
            "--reason-threshold-prior", *map(str, prior),
            "--reason-prior-min-macro-gain", "0.001", "--reason-prior-alpha-step", "0.05",
            "--reason-threshold-folds", "5"]


def run_child(command, log, status, phase, epoch):
    write_json(status, {"phase": phase, "epoch": epoch, "command": command,
                        "updated_at": time.time()})
    with Path(log).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"phase": phase, "epoch": epoch, "command": command}) + "\n")
        stream.flush()
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        write_json(status, {"phase": phase, "epoch": epoch, "child_pid": child.pid,
                            "updated_at": time.time()})
        code = child.wait()
    if code:
        raise RuntimeError(f"{phase} epoch={epoch} exited {code}; inspect {log}")


def main():
    import yaml
    from fate_oia.engine.supervise_vetra_replay_from_scratch import VETRA_REASON_THRESHOLD_PRIOR

    parser = argparse.ArgumentParser()
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--baseline-metrics", required=True)
    parser.add_argument("--base-config", default="configs/fate_oia_train_360x640_vetra_replay_continuation_v2.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = Path(args.source_checkpoint).resolve()
    if not source.is_file() or args.epochs < 1 or args.batch_size * args.grad_accum != 30:
        raise ValueError("Verified source checkpoint, positive epochs and effective batch 30 required")
    if shutil.disk_usage(root).free < 6 * 2**30:
        raise RuntimeError("At least 6 GiB of output disk free space required")
    base = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8"))
    cfg = extension_config(base, args.epochs)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    baseline = json.loads(Path(args.baseline_metrics).read_text(encoding="utf-8"))
    baseline = baseline.get("metrics", baseline)
    baseline = {key: float(baseline[key]) for key in METRIC_KEYS}
    manifest = {"source_checkpoint": str(source), "source_sha256": source_hash,
                "epochs": args.epochs, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                "num_workers": args.num_workers, "baseline": baseline,
                "config": cfg, "model_logic_changed": False,
                "optimizer_reset_at_new_phase": True, "scheduler_horizon_epochs": args.epochs,
                "optimizer_preserved_between_epochs": True,
                "calibration_fit_splits": ["train_calib", "train_audit"],
                "test_selected_internal_experiment": True,
                "training_images": 16082, "test_images": 4572,
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    manifest_path = root / "extension_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not args.resume or old != manifest:
            raise RuntimeError("Existing extension requires --resume and identical experiment identity")
    else:
        write_json(manifest_path, manifest)
    config = root / "extension_config.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    log, status = root / "experiment.log", root / "status.json"
    rows_path = root / "deploy_epoch_metrics.jsonl"
    prior_rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()] if rows_path.exists() else []
    done = {int(row["epoch"]) for row in prior_rows}
    best = max([{"epoch": "baseline", "metrics": baseline}] + prior_rows,
               key=lambda row: (row["metrics"]["Act_mF1"] + row["metrics"]["Exp_mF1"]) / 2)
    write_json(root / "best_deploy.json", best)
    try:
        for epoch in range(args.epochs):
            if epoch in done:
                continue
            checkpoint = root / "train" / f"checkpoint_epoch_{epoch:03d}.pth"
            if not checkpoint.exists():
                command = train_command(sys.executable, config, root, source, epoch, args.epochs,
                                        args.batch_size, args.grad_accum, args.num_workers)
                run_child(command, log, status, "train_and_native_eval", epoch)
            if not checkpoint.is_file():
                raise RuntimeError(f"Training did not save {checkpoint}")
            outputs = root / f"tta_outputs_epoch_{epoch:03d}.pt"
            if not outputs.exists():
                collect = [sys.executable, "-u", "-m", "fate_oia.engine.collect_vetra_tta_outputs",
                           "--config", str(config), "--checkpoint", str(checkpoint),
                           "--run-root", str(root / "train"), "--output", str(outputs),
                           "--batch-size", str(args.batch_size), "--num-workers", str(args.num_workers),
                           "--device", "cuda"]
                run_child(collect, log, status, "collect_tta", epoch)
            directory = root / f"deploy_epoch_{epoch:03d}"
            run_child(deploy_command(sys.executable, outputs, checkpoint, directory,
                                    VETRA_REASON_THRESHOLD_PRIOR), log, status, "train_only_calibration", epoch)
            metrics = json.loads((directory / "metrics_summary.json").read_text(encoding="utf-8"))
            if not all(isinstance(metrics[k], (int, float)) and 0 <= metrics[k] <= 1 for k in METRIC_KEYS):
                raise RuntimeError("Deployment metrics are missing or non-finite")
            row = {"epoch": epoch, "additional_epoch": epoch + 1, "metrics": metrics,
                   "delta_vs_baseline": {k: metrics[k] - baseline[k] for k in METRIC_KEYS},
                   "checkpoint": str(checkpoint), "deploy_dir": str(directory)}
            append_row(rows_path, row)
            if metrics["Act_mF1"] + metrics["Exp_mF1"] > best["metrics"]["Act_mF1"] + best["metrics"]["Exp_mF1"]:
                best = row
                write_json(root / "best_deploy.json", best)
            print(json.dumps({"event": "vetra_extension_epoch", **row}), flush=True)
        write_json(status, {"phase": "complete", "epochs": args.epochs, "best": best})
        write_json(root / "EXTENSION_COMPLETED.json", {"complete": True, "baseline": baseline, "best": best})
    except Exception as error:
        write_json(status, {"phase": "failed", "error": str(error), "updated_at": time.time()})
        raise


if __name__ == "__main__":
    main()

"""Audit anonymous BDD-OIA bits, then construct one grammar control without relabeling any example."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .train_aie_oia import load_config, make_dataset, stable_split_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    ds = make_dataset(cfg, "train")
    rows = {s.file_name: s for s in ds.samples}
    data = cfg["data"]
    splits = stable_split_ids(list(rows), data["split_seed"], data["train_calib_fraction"], data["train_audit_count"])
    evidence = {}
    for split, ids in splits.items():
        a = np.array([rows[n].action for n in ids])
        r = np.array([rows[n].reason for n in ids])
        counts = r.sum(0)
        evidence[split] = {"n": len(ids), "reason_support": counts.tolist(), "action_prevalence": a.mean(0).tolist(),
                           "action_given_reason": ((r.T @ a) / counts[:, None].clip(1)).tolist()}
    base = Path(cfg["primary"]["reason_grammar"])
    grammar = load_config(base)
    for bit in range(9, 21):
        grammar["reasons"][bit]["positive_predicates"] = []
        grammar["reasons"][bit]["contradictory_predicates"] = []
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    grammar_path = dest / "lateral_prior_control.yaml"
    grammar_path.write_text(yaml.safe_dump(grammar, sort_keys=False), encoding="utf-8")
    cfg["primary"]["reason_grammar"] = str(grammar_path)
    (dest / "control.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (dest / "train_reason_bit_audit.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the ST-GCN training with the least-sample fixed validation split.

This is the reproducible entry point for the requested experiment.
It first generates the validation plan, then launches the existing training
script with the selected fixed video_ids.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run ST-GCN on the least-sample fixed split")
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="runs/skeleton_action_stgcn_least_sample_fixed_40ep",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq_len", type=int, default=48)
    parser.add_argument("--conf_threshold", type=float, default=0.2)
    parser.add_argument("--deduplicate", action="store_true", default=True)
    parser.add_argument("--no_deduplicate", action="store_false", dest="deduplicate")
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args()


def resolve_path(root: Path, maybe_rel: str) -> Path:
    path = Path(maybe_rel)
    return path if path.is_absolute() else root / path


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()

    selector_script = resolve_path(project_root, "scripts/select_validation_videos_least_sample.py")
    plan_path = resolve_path(project_root, "ppq_tcn_dataset/annotations/validation_least_sample_plan.json")
    output_dir = resolve_path(project_root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    select_cmd = [
        sys.executable,
        str(selector_script),
        "--project_root",
        str(project_root),
        "--output",
        str(plan_path.relative_to(project_root)),
    ]
    subprocess.run(select_cmd, cwd=str(project_root), check=True)

    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    train_script = resolve_path(project_root, "scripts/train/train_skeleton_action_classifier.py")
    command = [
        sys.executable,
        str(train_script),
        "--project_root",
        str(project_root),
        "--annotation_files",
        "ppq_tcn_dataset/annotations/dataset.json",
        "--val_plan",
        str(plan_path.relative_to(project_root)),
        "--split_method",
        "fixed_videos",
        "--model",
        "stgcn",
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--lr",
        str(args.lr),
        "--weight_decay",
        str(args.weight_decay),
        "--seed",
        str(args.seed),
        "--seq_len",
        str(args.seq_len),
        "--conf_threshold",
        str(args.conf_threshold),
        "--deduplicate",
        "--output_dir",
        str(output_dir.relative_to(project_root)),
    ]
    if args.amp:
        command.append("--amp")

    manifest = {
        "project_root": str(project_root),
        "plan_path": str(plan_path),
        "output_dir": str(output_dir),
        "selected_video_ids": plan["video_ids"],
        "command": command,
    }
    with open(output_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps({"plan_path": str(plan_path), "output_dir": str(output_dir), "selected_video_ids": plan["video_ids"]}, ensure_ascii=False, indent=2))
    subprocess.run(command, cwd=str(project_root), check=True)


if __name__ == "__main__":
    main()
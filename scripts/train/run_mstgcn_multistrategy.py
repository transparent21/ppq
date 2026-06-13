#!/usr/bin/env python3
"""Run MST-GCN across multiple data split strategies."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List

DEFAULT_PYTHON = r"D:\opt\module\software\anaconda\envs\openmmlab\python.exe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run MST-GCN multi-strategy experiments")
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument("--python_exe", type=str, default=DEFAULT_PYTHON)
    parser.add_argument(
        "--strategies",
        type=str,
        nargs="+",
        default=["stratified_group", "stratified_group_kfold", "fixed_videos", "random", "stratified", "group_random", "group_kfold"],
    )
    parser.add_argument("--val_plan", type=str, default="ppq_tcn_dataset/annotations/validation_least_sample_plan.json")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--conf_threshold", type=float, default=0.2)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--group_key", type=str, default="video_id")
    parser.add_argument("--model_kwargs", type=str, default='{"base_channels":96,"num_blocks":4,"dropout":0.2}')
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["adamw", "sgd"])
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--deduplicate", action="store_true", default=True)
    parser.add_argument("--no_deduplicate", action="store_false", dest="deduplicate")
    parser.add_argument("--output_root", type=str, default="runs")
    parser.add_argument("--name_prefix", type=str, default="skeleton_action_mstgcn")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def _run(cmd: List[str], cwd: Path) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).resolve()
    py = Path(args.python_exe)
    train_script = root / "scripts" / "train" / "train_skeleton_action_classifier.py"

    if not py.exists():
        raise FileNotFoundError(f"python_exe not found: {py}")
    if not train_script.exists():
        raise FileNotFoundError(f"training script not found: {train_script}")

    run_manifest = {
        "project_root": str(root),
        "python_exe": str(py),
        "strategies": args.strategies,
        "model": "mstgcn",
        "model_kwargs": args.model_kwargs,
        "shared_args": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "seq_len": args.seq_len,
            "conf_threshold": args.conf_threshold,
            "val_ratio": args.val_ratio,
            "n_splits": args.n_splits,
            "group_key": args.group_key,
            "deduplicate": args.deduplicate,
            "amp": args.amp,
            "optimizer": args.optimizer,
            "momentum": args.momentum,
        },
        "runs": [],
    }

    for strategy in args.strategies:
        fold_indices = [0]
        if strategy in {"group_kfold", "stratified_group_kfold"}:
            fold_indices = list(range(args.n_splits))

        for fold_index in fold_indices:
            suffix = f"{strategy}_60ep"
            if strategy in {"group_kfold", "stratified_group_kfold"}:
                suffix = f"{strategy}_fold{fold_index}_60ep"
            out_dir = Path(args.output_root) / f"{args.name_prefix}_{suffix}"

            cmd = [
                str(py),
                str(train_script),
                "--project_root", str(root),
                "--annotation_files", "ppq_tcn_dataset/annotations/dataset.json",
                "--split_method", strategy,
                "--model", "mstgcn",
                "--model_kwargs", args.model_kwargs,
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--num_workers", str(args.num_workers),
                "--lr", str(args.lr),
                "--weight_decay", str(args.weight_decay),
                "--optimizer", args.optimizer,
                "--momentum", str(args.momentum),
                "--seed", str(args.seed),
                "--seq_len", str(args.seq_len),
                "--conf_threshold", str(args.conf_threshold),
                "--val_ratio", str(args.val_ratio),
                "--n_splits", str(args.n_splits),
                "--fold_index", str(fold_index),
                "--group_key", str(args.group_key),
                "--output_dir", str(out_dir),
            ]

            if args.deduplicate:
                cmd.append("--deduplicate")
            if args.amp:
                cmd.append("--amp")
            if strategy == "fixed_videos":
                cmd.extend(["--val_plan", args.val_plan])

            run_manifest["runs"].append({
                "strategy": strategy,
                "fold_index": fold_index,
                "output_dir": str(out_dir),
                "command": cmd,
            })

            if not args.dry_run:
                _run(cmd, cwd=root)

    manifest_dir = root / args.output_root
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{args.name_prefix}_multistrategy_manifest.json"
    manifest_path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] manifest: {manifest_path}")


if __name__ == "__main__":
    main()

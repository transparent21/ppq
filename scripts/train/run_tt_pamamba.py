#!/usr/bin/env python3
"""Run the TT-PAMamba model with the recommended leakage-safe split."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run TT-PAMamba training")
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument("--python_exe", type=str, default=sys.executable)
    parser.add_argument(
        "--annotation_files",
        type=str,
        nargs="+",
        default=["ppq_hit_window_lab/artifacts/hit800ms_t48_dataset.json"],
        help="Dataset annotation JSON(s). Defaults to the generated hit-window dataset.",
    )
    parser.add_argument("--split_method", type=str, default="stratified_group")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq_len", type=int, default=48)
    parser.add_argument("--conf_threshold", type=float, default=0.2)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--n_splits", type=int, default=3)
    parser.add_argument("--fold_index", type=int, default=0)
    parser.add_argument("--group_key", type=str, default="video_id")
    parser.add_argument("--model_kwargs", type=str, default='{"d_model":192,"spatial_layers":2,"temporal_layers":3,"dropout":0.2}')
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--deduplicate", action="store_true", default=True)
    parser.add_argument("--no_deduplicate", action="store_false", dest="deduplicate")
    parser.add_argument("--output_dir", type=str, default="runs/skeleton_action_tt_pamamba")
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

    cmd = [
        str(py),
        str(train_script),
        "--project_root", str(root),
        "--annotation_files", *args.annotation_files,
        "--split_method", args.split_method,
        "--model", "tt_pamamba",
        "--model_kwargs", args.model_kwargs,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--seed", str(args.seed),
        "--seq_len", str(args.seq_len),
        "--conf_threshold", str(args.conf_threshold),
        "--val_ratio", str(args.val_ratio),
        "--n_splits", str(args.n_splits),
        "--fold_index", str(args.fold_index),
        "--group_key", args.group_key,
        "--output_dir", args.output_dir,
    ]
    if args.deduplicate:
        cmd.append("--deduplicate")
    if args.amp:
        cmd.append("--amp")

    manifest = {
        "model": "tt_pamamba",
        "command": cmd,
        "model_kwargs": json.loads(args.model_kwargs),
        "split_method": args.split_method,
        "output_dir": args.output_dir,
    }
    manifest_path = root / args.output_dir / "run_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.dry_run:
        _run(cmd, cwd=root)
    print(f"[OK] manifest: {manifest_path}")


if __name__ == "__main__":
    main()

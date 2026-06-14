#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = ROOT / "scripts" / "train" / "train_skeleton_action_classifier.py"
PREFERRED_PYTHON = Path(r"D:\opt\module\software\anaconda\envs\openmmlab\python.exe")

DATASET = "ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_6class_dataset.json"
DEFAULT_SEEDS = [42, 2024, 2025, 3407, 60614]
DEFAULT_MODELS = ["tcn", "stgcn", "mstgcn", "tskel_mamba", "tt_pamamba_v3"]
MODEL_DISPLAY = {
    "tcn": "TCN",
    "stgcn": "ST-GCN",
    "mstgcn": "MST-GCN",
    "tskel_mamba": "TSkel-Mamba",
    "tt_pamamba_v3": "TT-PAMamba",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run six-class random split supplement experiments")
    parser.add_argument("--python", default=str(PREFERRED_PYTHON if PREFERRED_PYTHON.exists() else Path(sys.executable)))
    parser.add_argument("--runs_root", default="runs")
    parser.add_argument("--suite_name", default="")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--limit_runs", type=int, default=0)
    parser.add_argument("--resume_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    return parser.parse_args()


def load_history(run_dir: Path) -> List[Dict]:
    path = run_dir / "history.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_complete(run_dir: Path, target_epochs: int) -> bool:
    rows = load_history(run_dir)
    max_epoch = max((int(row.get("epoch", 0)) for row in rows), default=0)
    return max_epoch >= target_epochs and (run_dir / "best.pt").exists() and (run_dir / "best_confusion_matrix.csv").exists()


def json_arg(payload: Dict) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def run_name(model: str, seed: int) -> str:
    display = "tt_pamamba" if model == "tt_pamamba_v3" else model
    return f"seed{seed}_{display}_stratified_group"


def experiment_meta(model: str, seed: int, run_dir: Path, args: argparse.Namespace) -> Dict:
    return {
        "name": run_dir.name,
        "group": "qc_6class_random_supplement",
        "description": f"{MODEL_DISPLAY[model]} six-class 600ms/T40 upper-body stratified-group random split, seed={seed}",
        "dataset": DATASET,
        "seq_len": 40,
        "model": model,
        "model_display": MODEL_DISPLAY[model],
        "model_kwargs": {},
        "joint_set": "upper_hips",
        "split_method": "stratified_group",
        "group_key": "video_id",
        "val_ratio": args.val_ratio,
        "seed": seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": "adamw",
        "num_workers": args.num_workers,
        "amp": bool(args.amp),
        "device": args.device,
    }


def command_for(model: str, seed: int, run_dir: Path, args: argparse.Namespace) -> List[str]:
    cmd = [
        args.python,
        str(TRAIN_SCRIPT),
        "--project_root",
        str(ROOT),
        "--annotation_files",
        DATASET,
        "--seq_len",
        "40",
        "--split_method",
        "stratified_group",
        "--group_key",
        "video_id",
        "--val_ratio",
        str(args.val_ratio),
        "--model",
        model,
        "--model_kwargs",
        json_arg({}),
        "--joint_set",
        "upper_hips",
        "--deduplicate",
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
        "--optimizer",
        "adamw",
        "--seed",
        str(seed),
        "--device",
        args.device,
        "--output_dir",
        str(run_dir),
        "--resume_auto",
    ]
    if args.amp:
        cmd.append("--amp")
    return cmd


def build_matrix(args: argparse.Namespace) -> List[Dict]:
    runs: List[Dict] = []
    for seed in args.seeds:
        for model in args.models:
            runs.append({"model": model, "seed": seed})
    if args.limit_runs and args.limit_runs > 0:
        runs = runs[: args.limit_runs]
    return runs


def main() -> int:
    args = parse_args()
    suite_name = args.suite_name or f"qc_6class_random_supplement_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    suite_dir = (ROOT / args.runs_root / suite_name).resolve()
    suite_dir.mkdir(parents=True, exist_ok=True)

    matrix = build_matrix(args)
    suite_manifest = {
        "suite_name": suite_name,
        "dataset": DATASET,
        "seq_len": 40,
        "joint_set": "upper_hips",
        "split_method": "stratified_group",
        "group_key": "video_id",
        "val_ratio": args.val_ratio,
        "seeds": args.seeds,
        "models": args.models,
        "runs": [],
    }
    with open(suite_dir / "suite_manifest.json", "w", encoding="utf-8") as f:
        json.dump(suite_manifest, f, ensure_ascii=False, indent=2)

    for index, item in enumerate(matrix, start=1):
        model = item["model"]
        seed = int(item["seed"])
        out_dir = suite_dir / run_name(model, seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = experiment_meta(model, seed, out_dir, args)
        with open(out_dir / "experiment_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        if args.resume_existing and run_complete(out_dir, args.epochs):
            print(f"[{index}/{len(matrix)}] SKIP complete: {out_dir}", flush=True)
            continue

        cmd = command_for(model, seed, out_dir, args)
        suite_manifest["runs"].append({"run_dir": str(out_dir), "model": model, "seed": seed, "command": cmd})
        with open(suite_dir / "suite_manifest.json", "w", encoding="utf-8") as f:
            json.dump(suite_manifest, f, ensure_ascii=False, indent=2)

        print(f"[{index}/{len(matrix)}] RUN {out_dir.name}: {MODEL_DISPLAY[model]}, seed={seed}", flush=True)
        print(" ".join(cmd), flush=True)
        if args.dry_run:
            continue

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        with open(out_dir / "train.log", "ab") as stdout, open(out_dir / "train.err.log", "ab") as stderr:
            process = subprocess.Popen(cmd, cwd=str(ROOT), stdout=stdout, stderr=stderr, env=env)
            (out_dir / "train.pid").write_text(str(process.pid), encoding="utf-8")
            code = process.wait()
        if code != 0:
            raise RuntimeError(f"Run failed with exit code {code}: {out_dir}")

    print(f"Done. Suite directory: {suite_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

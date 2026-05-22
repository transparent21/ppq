#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = r"D:\opt\module\software\anaconda\python.exe"


def _run(cmd: List[str]) -> None:
    print("[RUN]", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with code {proc.returncode}: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command pipeline for skeleton QC sampling + overlay + report")
    parser.add_argument("--python_exe", type=str, default=DEFAULT_PYTHON)
    parser.add_argument("--dataset_json", type=str, default=str(ROOT / "ppq_tcn_dataset" / "annotations" / "dataset.json"))
    parser.add_argument("--output_root", type=str, default=str(ROOT / "reports" / "skeleton_qc"))
    parser.add_argument("--run_id", type=str, default="")

    parser.add_argument("--all_videos", action="store_true")
    parser.add_argument("--video_ids", type=str, default="", help="Comma-separated video IDs, e.g. 001,002")
    parser.add_argument("--per_video", type=int, default=5)
    parser.add_argument("--frame_policy", type=str, default="middle", choices=["first", "middle", "last", "all"])

    parser.add_argument("--overwrite_images", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    python_exe = Path(args.python_exe)
    if not python_exe.exists():
        raise FileNotFoundError(f"python_exe not found: {python_exe}")

    run_id = args.run_id.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_root) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    samples_script = ROOT / "scripts" / "quality_check" / "build_qc_samples.py"
    render_script = ROOT / "scripts" / "quality_check" / "render_qc_overlays.py"
    report_script = ROOT / "scripts" / "quality_check" / "build_qc_report.py"

    cmd1 = [
        str(python_exe),
        str(samples_script),
        "--dataset_json",
        str(Path(args.dataset_json)),
        "--output_dir",
        str(output_dir),
        "--per_video",
        str(args.per_video),
    ]
    if args.all_videos or not args.video_ids:
        cmd1.append("--all_videos")
    if args.video_ids:
        cmd1.extend(["--video_ids", args.video_ids])

    cmd2 = [
        str(python_exe),
        str(render_script),
        "--samples_json",
        str(output_dir / "samples.json"),
        "--output_dir",
        str(output_dir),
        "--frame_policy",
        args.frame_policy,
    ]
    if args.overwrite_images:
        cmd2.append("--overwrite_images")

    cmd3 = [
        str(python_exe),
        str(report_script),
        "--samples_json",
        str(output_dir / "samples.json"),
        "--render_manifest_json",
        str(output_dir / "render_manifest.json"),
        "--output_dir",
        str(output_dir),
    ]
    if args.resume:
        cmd3.append("--resume")

    _run(cmd1)
    _run(cmd2)
    _run(cmd3)

    print(f"[DONE] QC output directory: {output_dir}")
    print(f"[DONE] Open report: {output_dir / 'index.html'}")


if __name__ == "__main__":
    main()

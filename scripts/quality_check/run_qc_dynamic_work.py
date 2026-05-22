#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = r"D:\opt\module\software\anaconda\envs\openmmlab\python.exe"


def _run(cmd: List[str]) -> None:
    print("[RUN]", " ".join(cmd))
    p = subprocess.run(cmd, cwd=str(ROOT))
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a new dynamic QC work with all-frame overlays and animated HTML")
    parser.add_argument("--python_exe", type=str, default=DEFAULT_PYTHON)
    parser.add_argument("--run_id", type=str, default="")
    parser.add_argument("--output_root", type=str, default=str(ROOT / "reports" / "skeleton_qc"))
    parser.add_argument("--per_video", type=int, default=5)
    parser.add_argument("--all_videos", action="store_true")
    parser.add_argument("--video_ids", type=str, default="")
    parser.add_argument("--max_frames_per_action", type=int, default=10)
    parser.add_argument("--overwrite_images", action="store_true")
    args = parser.parse_args()

    py = Path(args.python_exe)
    if not py.exists():
        raise FileNotFoundError(f"python_exe not found: {py}")

    run_id = args.run_id.strip() or f"dynamic_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(args.output_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    s1 = ROOT / "scripts" / "quality_check" / "build_qc_samples.py"
    s2 = ROOT / "scripts" / "quality_check" / "render_qc_overlays.py"
    s3 = ROOT / "scripts" / "quality_check" / "build_qc_dynamic_report.py"

    cmd1 = [str(py), str(s1), "--dataset_json", str(ROOT / "ppq_tcn_dataset" / "annotations" / "dataset.json"), "--output_dir", str(out_dir), "--per_video", str(args.per_video)]
    if args.all_videos or not args.video_ids:
        cmd1.append("--all_videos")
    if args.video_ids:
        cmd1.extend(["--video_ids", args.video_ids])

    cmd2 = [str(py), str(s2), "--samples_json", str(out_dir / "samples.json"), "--output_dir", str(out_dir), "--frame_policy", "all"]
    if args.overwrite_images:
        cmd2.append("--overwrite_images")

    cmd3 = [str(py), str(s3), "--samples_json", str(out_dir / "samples.json"), "--render_manifest_json", str(out_dir / "render_manifest.json"), "--output_dir", str(out_dir), "--html_name", "index_dynamic.html", "--max_frames_per_action", str(args.max_frames_per_action)]

    _run(cmd1)
    _run(cmd2)
    _run(cmd3)

    print(f"[DONE] dynamic work: {out_dir}")
    print(f"[DONE] open: {out_dir / 'index_dynamic.html'}")


if __name__ == "__main__":
    main()

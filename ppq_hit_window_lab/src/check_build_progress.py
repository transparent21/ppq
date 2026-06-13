#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Sequence

from common import DEFAULT_CONFIG_PATH, load_config, load_json, resolve_lab_path, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Check hit-window training dataset build progress")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--write_report", action="store_true")
    return parser.parse_args()


def required_frames_by_video(manifest_rows: Sequence[Dict]) -> Dict[str, set]:
    required: Dict[str, set] = defaultdict(set)
    for row in manifest_rows:
        video_id = str(row["video_id"]).zfill(3)
        start = int(row["clipped_window_start_frame"])
        end = int(row["clipped_window_end_frame"])
        if end >= start:
            required[video_id].update(range(start, end + 1))
    return required


def count_json_files(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for _ in path.glob("*.json"))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_dir = resolve_lab_path(config["artifact_dir"])
    manifest_path = args.manifest or artifact_dir / f"{config['name']}_manifest.json"
    manifest = load_json(manifest_path)

    required = required_frames_by_video(manifest)
    cache_root = resolve_lab_path(config["pose_cache_dir"])
    window_root = resolve_lab_path(config["skeleton_window_dir"]) / config["name"]

    videos = []
    total_required = 0
    total_cached = 0
    completed = 0
    for video_id in sorted(required.keys()):
        required_count = len(required[video_id])
        cached_count = count_json_files(cache_root / video_id)
        total_required += required_count
        total_cached += min(cached_count, required_count)
        if cached_count >= required_count:
            completed += 1
        videos.append(
            {
                "video_id": video_id,
                "cached_frames": cached_count,
                "required_frames": required_count,
                "complete": cached_count >= required_count,
                "progress": round(cached_count / required_count, 4) if required_count else 1.0,
            }
        )

    full_dataset = artifact_dir / f"{config['name']}_full_dataset.json"
    clean_dataset = artifact_dir / f"{config['name']}_clean_dataset.json"
    default_dataset = artifact_dir / f"{config['name']}_dataset.json"
    skeleton_windows = list(window_root.rglob("skeleton_sequence.json")) if window_root.exists() else []

    report = {
        "manifest": str(manifest_path),
        "pose_cache": {
            "cached_frames": total_cached,
            "required_frames": total_required,
            "progress": round(total_cached / total_required, 4) if total_required else 1.0,
            "completed_videos": completed,
            "total_videos": len(required),
            "first_incomplete": next((row for row in videos if not row["complete"]), None),
        },
        "dataset_ready": full_dataset.exists() and clean_dataset.exists() and default_dataset.exists(),
        "dataset_files": {
            "full": str(full_dataset),
            "clean": str(clean_dataset),
            "default": str(default_dataset),
        },
        "skeleton_window_files": len(skeleton_windows),
        "videos": videos,
    }
    if args.write_report:
        write_json(artifact_dir / f"{config['name']}_build_progress.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

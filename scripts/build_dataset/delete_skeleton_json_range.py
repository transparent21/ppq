#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_ROOT = ROOT / "ppq_tcn_dataset"
SEGMENTS_DIR = DATASET_ROOT / "raw_data" / "frames" / "segments"


def _normalize_video_id(token: str) -> str:
    return token.zfill(3) if token.isdigit() else token


def _parse_segment_suffix(segment_name: str, video_id: str) -> Optional[int]:
    prefix = f"{video_id}_"
    if not segment_name.startswith(prefix):
        return None
    suffix = segment_name[len(prefix):]
    if not suffix.isdigit():
        return None
    return int(suffix)


def _collect_targets(video_id: str, start: int, end: Optional[int]) -> List[Path]:
    video_dir = SEGMENTS_DIR / video_id
    if not video_dir.exists():
        return []
    targets: List[Path] = []
    for seg_dir in sorted([p for p in video_dir.iterdir() if p.is_dir()], key=lambda p: p.name):
        idx = _parse_segment_suffix(seg_dir.name, video_id)
        if idx is None:
            continue
        if idx < start:
            continue
        if end is not None and idx > end:
            continue
        targets.append(seg_dir / "skeleton_sequence.json")
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete skeleton_sequence.json in a range for a video ID")
    parser.add_argument("--video_id", type=str, required=True)
    parser.add_argument("--start", type=int, required=True, help="Start segment index, e.g. 1 for 001_0001")
    parser.add_argument("--end", type=int, default=None, help="End segment index (inclusive). If omitted, delete to end.")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    video_id = _normalize_video_id(args.video_id)
    targets = _collect_targets(video_id, args.start, args.end)

    deleted = 0
    missing = 0

    if not targets:
        print(f"[INFO] no targets found for video_id={video_id}")
        return

    for json_path in targets:
        if not json_path.exists():
            missing += 1
            if args.dry_run:
                print(f"[DRY] missing: {json_path}")
            continue
        if args.dry_run:
            print(f"[DRY] delete: {json_path}")
            deleted += 1
            continue
        json_path.unlink()
        deleted += 1
        print(f"[DEL] {json_path}")

    print(f"[DONE] delete skeleton json: deleted={deleted}, missing={missing}")


if __name__ == "__main__":
    main()

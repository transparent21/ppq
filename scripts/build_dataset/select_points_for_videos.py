#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from generate_skeleton_sequences import get_point_xy_interactive

ROOT = Path(__file__).resolve().parents[2]
SEGMENTS_ROOT_DEFAULT = ROOT / "ppq_tcn_dataset" / "raw_data" / "frames" / "segments"
POINTS_JSON_DEFAULT = ROOT / "ppq_tcn_dataset" / "annotations" / "datatemp_points_used.json"


def _iter_video_ids(segments_root: Path, video_ids: Optional[List[str]]) -> List[str]:
    if video_ids:
        return [str(v).zfill(3) for v in video_ids]

    vids = [p.name for p in segments_root.iterdir() if p.is_dir() and p.name.isdigit()]
    return sorted(vids)


def _first_frame_for_video(segments_root: Path, video_id: str) -> Path:
    vdir = segments_root / video_id
    if not vdir.exists():
        raise FileNotFoundError(f"Video segment dir not found: {vdir}")

    seg_dirs = sorted([p for p in vdir.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not seg_dirs:
        raise RuntimeError(f"No segment folders under: {vdir}")

    frame_files = sorted([p for p in seg_dirs[0].iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}], key=lambda p: p.name)
    if not frame_files:
        raise RuntimeError(f"No frames under first segment: {seg_dirs[0]}")

    return frame_files[0]


def _load_points(path: Path) -> Dict[str, Tuple[float, float]]:
    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    out: Dict[str, Tuple[float, float]] = {}
    for k, v in payload.items():
        if isinstance(v, list) and len(v) == 2:
            out[str(k)] = (float(v[0]), float(v[1]))
    return out


def _save_points(path: Path, points: Dict[str, Tuple[float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: [v[0], v[1]] for k, v in sorted(points.items())}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Select one point per video from existing segment frames and write point_map JSON")
    parser.add_argument("--segments_root", type=str, default=str(SEGMENTS_ROOT_DEFAULT))
    parser.add_argument("--points_json", type=str, default=str(POINTS_JSON_DEFAULT))
    parser.add_argument("--video_ids", type=str, nargs="*", default=None, help="Target video IDs, e.g. 027 028 029")
    parser.add_argument("--overwrite", action="store_true", help="Re-pick points even if video already exists in points_json")
    args = parser.parse_args()

    segments_root = Path(args.segments_root)
    if not segments_root.exists():
        raise FileNotFoundError(f"segments_root not found: {segments_root}")

    points_path = Path(args.points_json)
    points = _load_points(points_path)

    target_video_ids = _iter_video_ids(segments_root, args.video_ids)
    if not target_video_ids:
        raise RuntimeError("No target video IDs found")

    for video_id in target_video_ids:
        if video_id in points and not args.overwrite:
            print(f"[SKIP] point exists for {video_id}: {points[video_id]}")
            continue

        first_frame = _first_frame_for_video(segments_root, video_id)
        print(f"[POINT] click target for {video_id}: {first_frame}")
        points[video_id] = get_point_xy_interactive(str(first_frame))

    _save_points(points_path, points)
    print(f"[DONE] saved points: {points_path}")


if __name__ == "__main__":
    main()

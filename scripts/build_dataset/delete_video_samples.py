#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_dataset_annotations as bda

DATASET_ROOT = ROOT / "ppq_tcn_dataset"
RAW_ROOT = DATASET_ROOT / "raw_data"
VIDEOS_DIR = RAW_ROOT / "videos"
HIT_DOCS_DIR = RAW_ROOT / "hit_docs"
SEGMENTS_DIR = RAW_ROOT / "frames" / "segments"
ANNOTATIONS_DIR = DATASET_ROOT / "annotations"
SEGMENT_LABEL_MAP_PATH = ANNOTATIONS_DIR / "segment_label_map.json"
POINTS_USED_PATH = ANNOTATIONS_DIR / "datatemp_points_used.json"

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".m4v"}


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _parse_video_ids(raw: str) -> List[str]:
    if not raw:
        return []
    out: List[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        out.append(token.zfill(3) if token.isdigit() else token)
    return sorted(set(out))


def _find_video_files(video_id: str) -> List[Path]:
    matches: List[Path] = []
    if not VIDEOS_DIR.exists():
        return matches
    for label_dir in VIDEOS_DIR.iterdir():
        if not label_dir.is_dir():
            continue
        for file_path in label_dir.iterdir():
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in ALLOWED_VIDEO_EXTS:
                continue
            if file_path.stem == video_id:
                matches.append(file_path)
    return matches


def _find_hit_docs(video_id: str) -> List[Path]:
    candidates = [
        HIT_DOCS_DIR / f"{video_id}_hits.txt",
        HIT_DOCS_DIR / f"{video_id}.txt",
    ]
    return [p for p in candidates if p.exists()]


def _remove_path(path: Path, dry_run: bool) -> None:
    if not path.exists():
        return
    if dry_run:
        print(f"[DRY] remove: {path}")
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    print(f"[DEL] {path}")


def _update_segment_label_map(video_ids: Sequence[str], dry_run: bool) -> Tuple[int, int]:
    if not SEGMENT_LABEL_MAP_PATH.exists():
        print(f"[WARN] segment_label_map.json not found: {SEGMENT_LABEL_MAP_PATH}")
        return 0, 0

    payload: Dict[str, int] = _load_json(SEGMENT_LABEL_MAP_PATH)
    removed = 0
    for vid in video_ids:
        if vid in payload:
            removed += 1
            if dry_run:
                print(f"[DRY] remove map entry: {vid}")
            else:
                payload.pop(vid, None)
    if removed and not dry_run:
        _write_json(SEGMENT_LABEL_MAP_PATH, payload)
    return removed, len(payload)


def _cleanup_points_used(video_ids: Sequence[str], dry_run: bool) -> int:
    if not POINTS_USED_PATH.exists():
        return 0
    payload = _load_json(POINTS_USED_PATH)
    if not isinstance(payload, dict):
        return 0
    removed = 0
    for vid in video_ids:
        if vid in payload:
            removed += 1
            if dry_run:
                print(f"[DRY] remove points entry: {vid}")
            else:
                payload.pop(vid, None)
    if removed and not dry_run:
        _write_json(POINTS_USED_PATH, payload)
    return removed


def _rebuild_dataset(output: Path, summary: Path, include_missing: bool) -> None:
    bda.ensure_annotations_dir()
    bda.ensure_label_maps()
    samples, missing_vids, missing_files = bda.collect_samples()
    bda.write_json(str(output), samples)
    payload = {"summary": bda.summarize(samples)}
    if include_missing:
        payload["missing_video_ids_in_map"] = sorted(missing_vids)
        payload["missing_skeleton_files"] = sorted(missing_files)
    bda.write_json(str(summary), payload)
    print(f"[DATASET] refreshed: samples={len(samples)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete all assets for one or more video IDs")
    parser.add_argument("--video_ids", type=str, required=True, help="Comma-separated video IDs, e.g. 001,002")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_dataset", action="store_true")
    parser.add_argument("--include_missing", action="store_true")
    parser.add_argument("--keep_points", action="store_true", help="Do not remove entries from datatemp_points_used.json")
    parser.add_argument("--output_dataset", type=str, default=str(ANNOTATIONS_DIR / "dataset.json"))
    parser.add_argument("--output_summary", type=str, default=str(ANNOTATIONS_DIR / "dataset_summary.json"))
    args = parser.parse_args()

    video_ids = _parse_video_ids(args.video_ids)
    if not video_ids:
        raise ValueError("--video_ids is required")

    for vid in video_ids:
        print(f"[VIDEO] {vid}")
        for file_path in _find_video_files(vid):
            _remove_path(file_path, args.dry_run)
        for hit_path in _find_hit_docs(vid):
            _remove_path(hit_path, args.dry_run)
        seg_dir = SEGMENTS_DIR / vid
        _remove_path(seg_dir, args.dry_run)

    removed, remaining = _update_segment_label_map(video_ids, args.dry_run)
    if removed:
        print(f"[MAP] removed={removed}, remaining={remaining}")
    if not args.keep_points:
        removed_points = _cleanup_points_used(video_ids, args.dry_run)
        if removed_points:
            print(f"[POINTS] removed entries: {removed_points}")

    if not args.skip_dataset:
        _rebuild_dataset(
            output=Path(args.output_dataset),
            summary=Path(args.output_summary),
            include_missing=args.include_missing,
        )


if __name__ == "__main__":
    main()

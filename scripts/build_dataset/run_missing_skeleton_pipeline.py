#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_dataset_annotations as bda
from generate_skeleton_sequences import Body, Hand, get_point_xy_interactive, process_segment


PointXY = Tuple[float, float]

DATASET_ROOT = ROOT / "ppq_tcn_dataset"
RAW_ROOT = DATASET_ROOT / "raw_data"
ANNOTATIONS_DIR = DATASET_ROOT / "annotations"
SEGMENTS_DIR = RAW_ROOT / "frames" / "segments"
DATATEMP_POINTS_JSON = ANNOTATIONS_DIR / "datatemp_points_used.json"
MISSING_POINTS_JSON = ANNOTATIONS_DIR / "missing_skeleton_points_used.json"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def normalize_video_ids(video_ids: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not video_ids:
        return None
    out: List[str] = []
    for v in video_ids:
        s = str(v).strip()
        if not s:
            continue
        out.append(s.zfill(3) if s.isdigit() else s)
    return sorted(set(out))


def _iter_video_dirs(segments_root: Path, only_video_ids: Optional[Sequence[str]]) -> List[Path]:
    all_dirs = sorted([p for p in segments_root.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: p.name)
    if not only_video_ids:
        return all_dirs
    allow = set(only_video_ids)
    return [p for p in all_dirs if p.name in allow]


def _iter_segment_dirs(video_dir: Path) -> List[Path]:
    return sorted([p for p in video_dir.iterdir() if p.is_dir()], key=lambda p: p.name)


def _iter_frame_files(seg_dir: Path) -> List[Path]:
    return sorted([p for p in seg_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}], key=lambda p: p.name)


def _json_missing_or_broken(json_path: Path) -> Tuple[bool, str]:
    if not json_path.exists():
        return True, "missing"

    try:
        if os.path.getsize(json_path) == 0:
            return True, "empty"
    except OSError:
        return True, "unreadable"

    try:
        payload = load_json(json_path)
    except Exception:
        return True, "corrupted"

    if not isinstance(payload, dict):
        return True, "invalid_root"

    frames = payload.get("frames")
    if not isinstance(frames, list):
        return True, "invalid_frames"
    if len(frames) == 0:
        return True, "empty_frames"

    return False, "ok"


def discover_missing_segments(
    segments_root: Path,
    video_ids: Optional[List[str]],
    rebuild_broken: bool,
) -> Tuple[Dict[str, List[Path]], List[str], List[Tuple[str, str, str]]]:
    targets: Dict[str, List[Path]] = {}
    no_frame_segments: List[str] = []
    reasons: List[Tuple[str, str, str]] = []

    for vdir in _iter_video_dirs(segments_root, video_ids):
        vid = vdir.name
        segs = _iter_segment_dirs(vdir)
        if not segs:
            continue

        pending: List[Path] = []
        for seg_dir in segs:
            frame_files = _iter_frame_files(seg_dir)
            if not frame_files:
                no_frame_segments.append(str(seg_dir))
                continue

            json_path = seg_dir / "skeleton_sequence.json"
            missing_or_broken, reason = _json_missing_or_broken(json_path)
            if missing_or_broken:
                if reason in {"missing", "empty"} or rebuild_broken:
                    pending.append(seg_dir)
                    reasons.append((vid, seg_dir.name, reason))

        if pending:
            targets[vid] = pending

    return targets, no_frame_segments, reasons


def _first_frame_for_video(target_segments: List[Path]) -> Path:
    for seg_dir in sorted(target_segments, key=lambda p: p.name):
        frame_files = _iter_frame_files(seg_dir)
        if frame_files:
            return frame_files[0]
    raise RuntimeError("No frame found for target segments")


def _load_point_map(path: Path) -> Dict[str, PointXY]:
    if not path.exists():
        return {}
    payload = load_json(path)
    out: Dict[str, PointXY] = {}
    if not isinstance(payload, dict):
        return out
    for k, v in payload.items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            out[str(k)] = (float(v[0]), float(v[1]))
    return out


def resolve_points_for_videos(
    video_ids: Sequence[str],
    target_segments: Dict[str, List[Path]],
    strategy: str,
    point_map_path: Path,
    global_point: Optional[PointXY],
    interactive_point: bool,
) -> Dict[str, PointXY]:
    if strategy != "point_first":
        return {}

    existing = _load_point_map(point_map_path)
    resolved: Dict[str, PointXY] = {}

    for vid in video_ids:
        if vid in existing:
            resolved[vid] = existing[vid]
            continue

        if global_point is not None:
            resolved[vid] = global_point
            continue

        if not interactive_point:
            raise ValueError("strategy=point_first requires --point, --point_map existing entries, or --interactive_point")

        first_frame = _first_frame_for_video(target_segments[vid])
        print(f"[POINT] click target for video {vid}: {first_frame}")
        resolved[vid] = get_point_xy_interactive(str(first_frame))
        existing[vid] = resolved[vid]
        write_json(point_map_path, {k: [v[0], v[1]] for k, v in sorted(existing.items())})

    # Persist merged points (existing + newly resolved) once more for stable ordering.
    merged = dict(existing)
    for k, v in resolved.items():
        merged[k] = v
    write_json(point_map_path, {k: [v[0], v[1]] for k, v in sorted(merged.items())})

    return resolved


def _resolve_point_map_path(mode: str, override: Optional[str]) -> Path:
    if override:
        return Path(override)
    if mode == "datatemp":
        return DATATEMP_POINTS_JSON
    return MISSING_POINTS_JSON


def generate_missing_skeletons(
    target_segments: Dict[str, List[Path]],
    strategy: str,
    fixed_index: Optional[int],
    include_hands: bool,
    points_by_video: Dict[str, PointXY],
) -> Tuple[int, List[str]]:
    body_estimation = Body(str(ROOT / "model" / "body_pose_model.pth"))
    hand_estimation = Hand(str(ROOT / "model" / "hand_pose_model.pth")) if include_hands else None

    success = 0
    failed: List[str] = []

    for vid in sorted(target_segments.keys()):
        point_xy = points_by_video.get(vid)
        for seg_dir in sorted(target_segments[vid], key=lambda p: p.name):
            try:
                out_json = process_segment(
                    seg_dir=seg_dir,
                    body_estimation=body_estimation,
                    hand_estimation=hand_estimation,
                    strategy=strategy,
                    fixed_index=fixed_index,
                    point_xy=point_xy,
                    include_hands=include_hands,
                )
                success += 1
                print(f"[OK] skeleton: {out_json}")
            except Exception as ex:
                failed.append(f"{seg_dir}: {ex}")
                print(f"[ERR] skeleton failed: {seg_dir} -> {ex}")

    return success, failed


def refresh_dataset_index(output: Path, summary: Path, include_missing: bool) -> Dict[str, int]:
    bda.ensure_annotations_dir()
    bda.ensure_label_maps()
    samples, missing_vids, missing_files = bda.collect_samples()

    bda.write_json(str(output), samples)
    payload = {"summary": bda.summarize(samples)}
    if include_missing:
        payload["missing_video_ids_in_map"] = sorted(missing_vids)
        payload["missing_skeleton_files"] = sorted(missing_files)
    bda.write_json(str(summary), payload)

    return {
        "samples": len(samples),
        "missing_video_ids": len(missing_vids),
        "missing_skeleton_files": len(missing_files),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair missing/broken skeleton_sequence.json under frames/segments")
    parser.add_argument("--segments_root", type=str, default=str(SEGMENTS_DIR))
    parser.add_argument("--video_ids", type=str, nargs="*", default=None, help="Optional subset of video IDs, e.g. 027 028")

    parser.add_argument("--strategy", type=str, default="point_first", choices=["largest_first", "center_first", "fixed_index", "point_first"])
    parser.add_argument("--fixed_index", type=int, default=None)
    parser.add_argument("--point", type=float, nargs=2, default=None)
    parser.add_argument("--point_map_mode", type=str, default="datatemp", choices=["datatemp", "local"], help="Select point map source (datatemp_points_used.json or a local file for this script)")
    parser.add_argument("--point_map", type=str, default="", help="Override point map path; default depends on --point_map_mode")
    parser.add_argument("--interactive_point", dest="interactive_point", action="store_true")
    parser.add_argument("--no_interactive_point", dest="interactive_point", action="store_false")
    parser.set_defaults(interactive_point=True)

    parser.add_argument("--include_hands", action="store_true")
    parser.add_argument("--keep_corrupted", action="store_true", help="Do not rebuild broken/invalid JSON files")

    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_dataset", action="store_true")
    parser.add_argument("--output_dataset", type=str, default=str(ANNOTATIONS_DIR / "dataset.json"))
    parser.add_argument("--output_summary", type=str, default=str(ANNOTATIONS_DIR / "dataset_summary.json"))
    parser.add_argument("--include_missing", action="store_true")
    args = parser.parse_args()

    segments_root = Path(args.segments_root)
    if not segments_root.exists():
        raise FileNotFoundError(f"segments_root not found: {segments_root}")

    requested_video_ids = normalize_video_ids(args.video_ids)
    rebuild_broken = not args.keep_corrupted

    targets, no_frame_segments, reasons = discover_missing_segments(
        segments_root=segments_root,
        video_ids=requested_video_ids,
        rebuild_broken=rebuild_broken,
    )

    total_targets = sum(len(v) for v in targets.values())
    print(f"[SCAN] videos with pending segments: {len(targets)}")
    print(f"[SCAN] pending segments: {total_targets}")
    if no_frame_segments:
        print(f"[WARN] empty segment folders skipped: {len(no_frame_segments)}")
    if reasons:
        reason_stat: Dict[str, int] = {}
        for _, _, r in reasons:
            reason_stat[r] = reason_stat.get(r, 0) + 1
        print(f"[SCAN] pending reasons: {reason_stat}")

    if not targets:
        print("[DONE] no missing/broken segments found")
        if not args.skip_dataset:
            stats = refresh_dataset_index(
                output=Path(args.output_dataset),
                summary=Path(args.output_summary),
                include_missing=args.include_missing,
            )
            print(f"[DATASET] refreshed: {stats}")
        return

    if args.dry_run:
        return

    point_map_path = _resolve_point_map_path(args.point_map_mode, args.point_map or None)
    global_point = tuple(args.point) if args.point is not None else None
    points_by_video = resolve_points_for_videos(
        video_ids=sorted(targets.keys()),
        target_segments=targets,
        strategy=args.strategy,
        point_map_path=point_map_path,
        global_point=global_point,
        interactive_point=args.interactive_point,
    )

    success, failed = generate_missing_skeletons(
        target_segments=targets,
        strategy=args.strategy,
        fixed_index=args.fixed_index,
        include_hands=args.include_hands,
        points_by_video=points_by_video,
    )

    print(f"[SKELETON] generated: {success}")
    if failed:
        print(f"[SKELETON] failed: {len(failed)}")
        for item in failed:
            print(f"  - {item}")

    if not args.skip_dataset:
        stats = refresh_dataset_index(
            output=Path(args.output_dataset),
            summary=Path(args.output_summary),
            include_missing=args.include_missing,
        )
        print(f"[DATASET] refreshed: {stats}")


if __name__ == "__main__":
    main()

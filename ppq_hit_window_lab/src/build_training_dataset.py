#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from common import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    label_hist,
    label_name_map,
    load_annotations,
    load_config,
    load_json,
    markdown_table,
    now_iso,
    parse_frame_number,
    rel_to_project,
    resolve_lab_path,
    resolve_project_path,
    video_counts,
    write_json,
    write_text,
)


BODY_JOINTS = 18
PointXY = Tuple[float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build trainable hit-window skeleton dataset")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output_name", type=str, default="")
    parser.add_argument("--video_ids", nargs="*", default=None, help="Optional video_id filter for partial runs")
    parser.add_argument("--limit_samples", type=int, default=0, help="Optional sample limit for smoke runs")
    parser.add_argument("--dry_run", action="store_true", help="Only report required frames; do not run pose or write windows")
    parser.add_argument("--overwrite_cache", action="store_true")
    parser.add_argument("--overwrite_windows", action="store_true")
    parser.add_argument("--body_model", type=str, default="")
    return parser.parse_args()


def zero_hand_points() -> List[List[float]]:
    return [[0.0, 0.0, 1.0] for _ in range(21)]


def zero_body() -> List[List[float]]:
    return [[0.0, 0.0, 0.0] for _ in range(BODY_JOINTS)]


def person_keypoints_from_subset_row(candidate: np.ndarray, subset_row: np.ndarray) -> List[List[float]]:
    body_points: List[List[float]] = []
    for joint_idx in range(BODY_JOINTS):
        idx = int(subset_row[joint_idx])
        if idx < 0 or idx >= len(candidate):
            body_points.append([0.0, 0.0, 0.0])
            continue
        x, y, score = candidate[idx][0], candidate[idx][1], candidate[idx][2]
        body_points.append([float(x), float(y), float(score)])
    return body_points


def bbox_from_body(body_points: Sequence[Sequence[float]]) -> List[int]:
    valid = [(float(p[0]), float(p[1])) for p in body_points if len(p) >= 3 and float(p[2]) > 0 and (float(p[0]) != 0.0 or float(p[1]) != 0.0)]
    if not valid:
        return [0, 0, 0, 0]
    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    x1, x2 = int(min(xs)), int(max(xs))
    y1, y2 = int(min(ys)), int(max(ys))
    return [x1, y1, max(0, x2 - x1), max(0, y2 - y1)]


def bbox_area(bbox: Sequence[int]) -> float:
    return float(max(0, int(bbox[2])) * max(0, int(bbox[3])))


def bbox_center(bbox: Sequence[int]) -> PointXY:
    return float(bbox[0]) + float(bbox[2]) / 2.0, float(bbox[1]) + float(bbox[3]) / 2.0


def bbox_iou(a: Sequence[int], b: Sequence[int]) -> float:
    ax1, ay1, aw, ah = [float(x) for x in a]
    bx1, by1, bw, bh = [float(x) for x in b]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 1e-6 else 0.0


def body_distance(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Optional[float]:
    distances: List[float] = []
    for ja, jb in zip(a[:BODY_JOINTS], b[:BODY_JOINTS]):
        if len(ja) < 3 or len(jb) < 3:
            continue
        if float(ja[2]) <= 0 or float(jb[2]) <= 0:
            continue
        if (float(ja[0]) == 0.0 and float(ja[1]) == 0.0) or (float(jb[0]) == 0.0 and float(jb[1]) == 0.0):
            continue
        distances.append(math.hypot(float(ja[0]) - float(jb[0]), float(ja[1]) - float(jb[1])))
    if not distances:
        return None
    return float(sum(distances) / len(distances))


def valid_joint_count(body: Sequence[Sequence[float]], conf_threshold: float = 0.05) -> int:
    count = 0
    for point in body[:BODY_JOINTS]:
        if len(point) >= 3 and float(point[2]) >= conf_threshold and (float(point[0]) != 0.0 or float(point[1]) != 0.0):
            count += 1
    return count


def load_body_estimator(model_path: Path):
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.body import Body

    return Body(str(model_path))


def load_legacy_anchor_lookup(samples: Sequence[Dict], video_filter: Optional[set] = None) -> Tuple[Dict[str, Dict[int, List[Dict]]], Dict[str, str]]:
    lookup: Dict[str, Dict[int, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    skeleton_by_segment: Dict[str, str] = {}
    for sample in samples:
        video_id = str(sample["video_id"]).zfill(3)
        if video_filter and video_id not in video_filter:
            continue
        skeleton_by_segment[str(sample["segment_id"])] = str(sample["skeleton_path"])
        path = resolve_project_path(str(sample["skeleton_path"]))
        if not path.exists():
            continue
        try:
            payload = load_json(path)
        except Exception:
            continue
        for frame in payload.get("frames", []):
            frame_num = parse_frame_number(str(frame.get("filename", "")))
            if frame_num is None:
                continue
            body = frame.get("body", [])
            if not body:
                continue
            lookup[video_id][frame_num].append(
                {
                    "bbox": frame.get("person_bbox", bbox_from_body(body)),
                    "body": body,
                    "segment_id": sample["segment_id"],
                }
            )
    return lookup, skeleton_by_segment


def nearest_anchors(
    anchor_lookup: Dict[int, List[Dict]],
    sorted_anchor_frames: Sequence[int],
    frame_index: int,
    max_gap: int,
) -> Tuple[List[Dict], Optional[int]]:
    if frame_index in anchor_lookup:
        return anchor_lookup[frame_index], 0
    if not sorted_anchor_frames:
        return [], None

    pos = bisect.bisect_left(sorted_anchor_frames, frame_index)
    candidates: List[Tuple[int, int]] = []
    if pos < len(sorted_anchor_frames):
        key = sorted_anchor_frames[pos]
        candidates.append((abs(key - frame_index), key))
    if pos > 0:
        key = sorted_anchor_frames[pos - 1]
        candidates.append((abs(key - frame_index), key))
    if not candidates:
        return [], None
    gap, key = min(candidates)
    if gap <= max_gap:
        return anchor_lookup[key], gap
    return [], gap


def choose_person(
    candidate: np.ndarray,
    subset: np.ndarray,
    frame_index: int,
    frame_shape: Tuple[int, int],
    anchors: List[Dict],
    anchor_gap: Optional[int],
) -> Tuple[Optional[List[List[float]]], List[int], str, List[str]]:
    flags: List[str] = []
    if subset is None or len(subset) == 0:
        return None, [0, 0, 0, 0], "missing_pose", ["pose_missing"]

    persons: List[Dict] = []
    for idx in range(len(subset)):
        body = person_keypoints_from_subset_row(candidate, subset[idx])
        bbox = bbox_from_body(body)
        persons.append({"body": body, "bbox": bbox, "area": bbox_area(bbox)})

    if not persons:
        return None, [0, 0, 0, 0], "missing_pose", ["pose_missing"]

    if anchors:
        h, w = frame_shape
        diag = max(1.0, math.hypot(float(w), float(h)))
        scored: List[Tuple[float, int]] = []
        for person_idx, person in enumerate(persons):
            best = -1e9
            for anchor in anchors:
                score = bbox_iou(person["bbox"], anchor.get("bbox", [0, 0, 0, 0])) * 3.0
                dist = body_distance(person["body"], anchor.get("body", []))
                if dist is not None:
                    score -= dist / diag
                else:
                    pc = bbox_center(person["bbox"])
                    ac = bbox_center(anchor.get("bbox", [0, 0, 0, 0]))
                    score -= math.hypot(pc[0] - ac[0], pc[1] - ac[1]) / diag
                best = max(best, score)
            scored.append((best, person_idx))
        _, chosen_idx = max(scored, key=lambda item: item[0])
        strategy = "legacy_anchor_exact" if anchor_gap == 0 else "legacy_anchor_nearest"
        if anchor_gap and anchor_gap > 0:
            flags.append("weak_anchor")
        chosen = persons[chosen_idx]
        return chosen["body"], chosen["bbox"], strategy, flags

    chosen_idx = int(np.argmax([person["area"] for person in persons]))
    chosen = persons[chosen_idx]
    return chosen["body"], chosen["bbox"], "largest_first_fallback", ["weak_anchor"]


def cache_pose_for_video(
    video_id: str,
    video_path: Path,
    frame_indices: Sequence[int],
    cache_dir: Path,
    body_estimator,
    anchors_by_frame: Dict[int, List[Dict]],
    max_anchor_gap: int,
    overwrite_cache: bool,
) -> Dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sorted_anchor_frames = sorted(anchors_by_frame.keys())
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    wrote = 0
    skipped = 0
    failed = 0
    for frame_index in sorted(set(int(x) for x in frame_indices)):
        out_path = cache_dir / f"frame_{frame_index:06d}.json"
        if out_path.exists() and not overwrite_cache:
            skipped += 1
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = cap.read()
        payload = {
            "video_id": video_id,
            "frame_index": int(frame_index),
            "ok": False,
            "quality_flags": ["frame_read_failed"],
            "selection_strategy": "none",
            "person_bbox": [0, 0, 0, 0],
            "body": zero_body(),
            "hands": {"left": zero_hand_points(), "right": zero_hand_points()},
        }
        if ok and frame is not None:
            anchors, anchor_gap = nearest_anchors(anchors_by_frame, sorted_anchor_frames, int(frame_index), max_anchor_gap)
            candidate, subset = body_estimator(frame)
            body, bbox, strategy, flags = choose_person(
                candidate=candidate,
                subset=subset,
                frame_index=int(frame_index),
                frame_shape=frame.shape[:2],
                anchors=anchors,
                anchor_gap=anchor_gap,
            )
            payload.update(
                {
                    "ok": body is not None,
                    "quality_flags": sorted(set(flags)),
                    "selection_strategy": strategy,
                    "anchor_gap_frames": anchor_gap,
                    "person_bbox": bbox,
                    "body": body if body is not None else zero_body(),
                    "hands": {"left": zero_hand_points(), "right": zero_hand_points()},
                    "frame_width": int(frame.shape[1]),
                    "frame_height": int(frame.shape[0]),
                }
            )
        else:
            failed += 1

        write_json(out_path, payload)
        wrote += 1

    cap.release()
    return {"video_id": video_id, "wrote": wrote, "skipped": skipped, "failed_reads": failed}


def target_positions(row: Dict, target_len: int) -> List[float]:
    raw_start = float(row["raw_window_start_frame"])
    raw_end = float(row["raw_window_end_frame"])
    if target_len == 1:
        return [(raw_start + raw_end) / 2.0]
    step = (raw_end - raw_start) / float(target_len - 1)
    total_frames = int(row.get("total_frames") or 0)
    out: List[float] = []
    for i in range(target_len):
        pos = raw_start + step * i
        if total_frames > 0:
            pos = min(max(pos, 0.0), float(total_frames - 1))
        out.append(float(pos))
    return out


def interpolate_joint(pa: Sequence[float], pb: Sequence[float], weight: float) -> List[float]:
    ca = float(pa[2]) if len(pa) >= 3 else 0.0
    cb = float(pb[2]) if len(pb) >= 3 else 0.0
    if ca > 0 and cb > 0:
        return [
            float(pa[0]) * (1.0 - weight) + float(pb[0]) * weight,
            float(pa[1]) * (1.0 - weight) + float(pb[1]) * weight,
            ca * (1.0 - weight) + cb * weight,
        ]
    if ca > 0:
        return [float(pa[0]), float(pa[1]), ca]
    if cb > 0:
        return [float(pb[0]), float(pb[1]), cb]
    return [0.0, 0.0, 0.0]


def interpolate_body_from_cache(valid_frames: Sequence[Tuple[int, Dict]], pos: float) -> Tuple[List[List[float]], Dict]:
    if not valid_frames:
        return zero_body(), {"from": [], "weight": None}
    frame_ids = [item[0] for item in valid_frames]
    idx = bisect.bisect_left(frame_ids, pos)
    if idx <= 0:
        lower_idx = upper_idx = 0
    elif idx >= len(frame_ids):
        lower_idx = upper_idx = len(frame_ids) - 1
    else:
        lower_idx, upper_idx = idx - 1, idx

    lower_frame, lower_payload = valid_frames[lower_idx]
    upper_frame, upper_payload = valid_frames[upper_idx]
    if lower_frame == upper_frame:
        return lower_payload.get("body", zero_body()), {"from": [int(lower_frame)], "weight": 0.0}

    weight = float((pos - lower_frame) / max(upper_frame - lower_frame, 1e-6))
    weight = min(max(weight, 0.0), 1.0)
    lower_body = lower_payload.get("body", zero_body())
    upper_body = upper_payload.get("body", zero_body())
    body = [interpolate_joint(lower_body[j], upper_body[j], weight) for j in range(BODY_JOINTS)]
    return body, {"from": [int(lower_frame), int(upper_frame)], "weight": round(weight, 6)}


def load_cached_frames(cache_dir: Path, frame_indices: Sequence[int]) -> Tuple[List[Tuple[int, Dict]], Counter]:
    valid: List[Tuple[int, Dict]] = []
    flag_counts: Counter = Counter()
    for frame_index in sorted(set(int(x) for x in frame_indices)):
        path = cache_dir / f"frame_{frame_index:06d}.json"
        if not path.exists():
            flag_counts["pose_missing"] += 1
            continue
        payload = load_json(path)
        for flag in payload.get("quality_flags", []):
            flag_counts[flag] += 1
        if payload.get("ok"):
            valid.append((frame_index, payload))
        else:
            flag_counts["pose_missing"] += 1
    return valid, flag_counts


def build_window_sequence(row: Dict, cache_root: Path, out_root: Path, config: Dict, overwrite_windows: bool) -> Tuple[Dict, Dict]:
    video_id = str(row["video_id"]).zfill(3)
    segment_id = str(row["segment_id"])
    target_len = int(row["target_len"])
    start = int(row["clipped_window_start_frame"])
    end = int(row["clipped_window_end_frame"])
    anchor_indices = list(range(start, end + 1)) if end >= start else []
    cache_dir = cache_root / video_id
    valid_frames, cache_flag_counts = load_cached_frames(cache_dir, anchor_indices)

    positions = target_positions(row, target_len)
    frames_payload: List[Dict] = []
    low_conf_frames = 0
    for out_idx, pos in enumerate(positions):
        body, interp = interpolate_body_from_cache(valid_frames, pos)
        if valid_joint_count(body) < int(config.get("min_valid_joints", 6)):
            low_conf_frames += 1
        nearest_source = int(math.floor(pos + 0.5))
        frames_payload.append(
            {
                "filename": f"interp_{out_idx:03d}_frame_{nearest_source:06d}.png",
                "source_frame_pos": round(pos, 6),
                "source_frame_index": nearest_source,
                "interpolation": interp,
                "person_bbox": bbox_from_body(body),
                "body": body,
                "hands": {"left": zero_hand_points(), "right": zero_hand_points()},
            }
        )

    flags = set(row.get("quality_flags", []))
    flags.update(cache_flag_counts.keys())
    if cache_flag_counts.get("pose_missing", 0) > 0:
        flags.add("pose_missing")
    weak_anchor_count = cache_flag_counts.get("weak_anchor", 0)
    weak_ratio = weak_anchor_count / max(len(anchor_indices), 1)
    if weak_ratio >= float(config.get("weak_anchor_frame_ratio", 0.25)):
        flags.add("weak_anchor")
    low_conf_ratio = low_conf_frames / max(target_len, 1)
    if low_conf_ratio >= float(config.get("low_confidence_frame_ratio", 0.25)):
        flags.add("low_confidence")
    unique_valid = len(valid_frames)
    if unique_valid < target_len * float(config.get("interpolated_heavy_min_unique_ratio", 0.5)):
        flags.add("interpolated_heavy")

    out_path = out_root / video_id / segment_id / "skeleton_sequence.json"
    payload = {
        "segment_id": segment_id,
        "video_id": video_id,
        "strategy": "hit_window_time_resampled",
        "source_video": row.get("source_video", ""),
        "source_hit_doc": row.get("source_hit_doc", ""),
        "hit_frame": row.get("hit_frame"),
        "hit_time_sec": row.get("hit_time_sec"),
        "fps": row.get("fps"),
        "pre_ms": row.get("pre_ms"),
        "post_ms": row.get("post_ms"),
        "target_len": target_len,
        "raw_window_start_frame": row.get("raw_window_start_frame"),
        "raw_window_end_frame": row.get("raw_window_end_frame"),
        "clipped_window_start_frame": row.get("clipped_window_start_frame"),
        "clipped_window_end_frame": row.get("clipped_window_end_frame"),
        "unique_valid_pose_frames": unique_valid,
        "quality_flags": sorted(flags),
        "frames": frames_payload,
    }
    if overwrite_windows or not out_path.exists():
        write_json(out_path, payload)

    dataset_row = {
        "video_id": video_id,
        "segment_id": segment_id,
        "skeleton_path": rel_to_project(out_path),
        "label": int(row["label"]),
        "label_name": str(row["label_name"]),
        "hit_frame": int(row["hit_frame"]),
        "fps": float(row["fps"]),
        "pre_ms": int(row["pre_ms"]),
        "post_ms": int(row["post_ms"]),
        "target_len": target_len,
        "quality_flags": sorted(flags),
        "source_video": row.get("source_video", ""),
        "legacy_manifest_flags": row.get("quality_flags", []),
    }
    stats = {
        "quality_flags": sorted(flags),
        "unique_valid_pose_frames": unique_valid,
        "low_confidence_frames": low_conf_frames,
        "weak_anchor_cache_frames": weak_anchor_count,
    }
    return dataset_row, stats


def required_anchor_frames(rows: Sequence[Dict]) -> Dict[str, List[int]]:
    by_video: Dict[str, set] = defaultdict(set)
    for row in rows:
        video_id = str(row["video_id"]).zfill(3)
        start = int(row["clipped_window_start_frame"])
        end = int(row["clipped_window_end_frame"])
        if end >= start:
            by_video[video_id].update(range(start, end + 1))
    return {video_id: sorted(values) for video_id, values in by_video.items()}


def filter_manifest(rows: Sequence[Dict], video_ids: Optional[Sequence[str]], limit_samples: int) -> List[Dict]:
    filtered = list(rows)
    if video_ids:
        allowed = {str(video_id).zfill(3) for video_id in video_ids}
        filtered = [row for row in filtered if str(row["video_id"]).zfill(3) in allowed]
    if limit_samples and limit_samples > 0:
        filtered = filtered[:limit_samples]
    return filtered


def infer_output_name(config_name: str, args: argparse.Namespace) -> str:
    if args.output_name:
        return args.output_name
    if args.limit_samples or args.video_ids:
        return f"{config_name}_subset"
    return config_name


def summarize_dataset(name: str, rows: Sequence[Dict], stats_rows: Sequence[Dict], config: Dict, view: str) -> Dict:
    flag_counts = Counter(flag for row in rows for flag in row.get("quality_flags", []))
    unique_counts = [int(stat.get("unique_valid_pose_frames", 0)) for stat in stats_rows]
    return {
        "name": name,
        "view": view,
        "generated_at": now_iso(),
        "total_samples": len(rows),
        "video_count": len({row["video_id"] for row in rows}),
        "label_names": label_name_map(rows),
        "label_counts": label_hist(rows),
        "video_counts": video_counts(rows),
        "quality_flag_counts": {key: flag_counts[key] for key in sorted(flag_counts.keys())},
        "unique_valid_pose_frames": {
            "min": min(unique_counts) if unique_counts else 0,
            "max": max(unique_counts) if unique_counts else 0,
            "mean": round(float(sum(unique_counts)) / max(len(unique_counts), 1), 3),
        },
        "config": config,
    }


def build_quality_markdown(name: str, full_summary: Dict, clean_summary: Dict, clean_exclude_flags: Sequence[str]) -> str:
    lines = [
        f"# {name} Training Dataset Quality Report",
        "",
        "## Views",
        "",
        markdown_table(
            ["view", "samples", "videos", "flags"],
            [
                ("full", full_summary["total_samples"], full_summary["video_count"], json.dumps(full_summary["quality_flag_counts"], ensure_ascii=False)),
                ("clean", clean_summary["total_samples"], clean_summary["video_count"], json.dumps(clean_summary["quality_flag_counts"], ensure_ascii=False)),
            ],
        ),
        "",
        "## Clean Exclude Flags",
        "",
        ", ".join(f"`{flag}`" for flag in clean_exclude_flags) or "None",
        "",
        "## Label Counts",
        "",
        markdown_table(
            ["label", "label_name", "full", "clean"],
            [
                (
                    label,
                    full_summary["label_names"].get(label, ""),
                    full_summary["label_counts"].get(label, 0),
                    clean_summary["label_counts"].get(label, 0),
                )
                for label in sorted(full_summary["label_names"].keys(), key=int)
            ],
        ),
        "",
        "## Unique Valid Pose Frames",
        "",
        markdown_table(
            ["view", "min", "mean", "max"],
            [
                ("full", full_summary["unique_valid_pose_frames"]["min"], full_summary["unique_valid_pose_frames"]["mean"], full_summary["unique_valid_pose_frames"]["max"]),
                ("clean", clean_summary["unique_valid_pose_frames"]["min"], clean_summary["unique_valid_pose_frames"]["mean"], clean_summary["unique_valid_pose_frames"]["max"]),
            ],
        ),
    ]
    return "\n".join(lines) + "\n"


def build_training_dataset(config: Dict, args: argparse.Namespace) -> Dict:
    artifact_dir = resolve_lab_path(config["artifact_dir"])
    manifest_path = args.manifest or artifact_dir / f"{config['name']}_manifest.json"
    manifest = load_json(manifest_path)
    rows = filter_manifest(manifest, args.video_ids, args.limit_samples)
    output_name = infer_output_name(config["name"], args)

    frames_by_video = required_anchor_frames(rows)
    dry_summary = {
        "manifest_rows": len(manifest),
        "selected_rows": len(rows),
        "video_count": len(frames_by_video),
        "required_pose_frames": sum(len(v) for v in frames_by_video.values()),
        "required_pose_frames_by_video": {key: len(value) for key, value in sorted(frames_by_video.items())},
    }
    if args.dry_run:
        return {"dry_run": dry_summary}

    annotation_samples = load_annotations(resolve_project_path(config["annotation_file"]))
    video_filter = set(frames_by_video.keys())
    anchor_lookup, _ = load_legacy_anchor_lookup(annotation_samples, video_filter=video_filter)

    cache_root = resolve_lab_path(config["pose_cache_dir"])
    windows_root = resolve_lab_path(config["skeleton_window_dir"]) / output_name
    model_path = resolve_project_path(args.body_model or config.get("body_model", "model/body_pose_model.pth"))
    body_estimator = load_body_estimator(model_path)

    video_paths: Dict[str, Path] = {}
    for row in rows:
        video_id = str(row["video_id"]).zfill(3)
        if video_id not in video_paths:
            video_paths[video_id] = resolve_project_path(str(row["source_video"]))

    cache_reports: List[Dict] = []
    for video_id, frame_indices in sorted(frames_by_video.items()):
        report = cache_pose_for_video(
            video_id=video_id,
            video_path=video_paths[video_id],
            frame_indices=frame_indices,
            cache_dir=cache_root / video_id,
            body_estimator=body_estimator,
            anchors_by_frame=anchor_lookup.get(video_id, {}),
            max_anchor_gap=int(config.get("max_anchor_gap_frames", 15)),
            overwrite_cache=args.overwrite_cache,
        )
        cache_reports.append(report)
        print(f"[CACHE] {video_id}: wrote={report['wrote']} skipped={report['skipped']} failed_reads={report['failed_reads']}")

    full_rows: List[Dict] = []
    stats_rows: List[Dict] = []
    for row in rows:
        dataset_row, stats = build_window_sequence(
            row=row,
            cache_root=cache_root,
            out_root=windows_root,
            config=config,
            overwrite_windows=args.overwrite_windows,
        )
        full_rows.append(dataset_row)
        stats_rows.append(stats)

    clean_exclude_flags = set(str(flag) for flag in config.get("clean_exclude_flags", []))
    clean_pairs = [(row, stat) for row, stat in zip(full_rows, stats_rows) if not (set(row.get("quality_flags", [])) & clean_exclude_flags)]
    clean_rows = [row for row, _ in clean_pairs]
    clean_stats = [stat for _, stat in clean_pairs]

    full_summary = summarize_dataset(output_name, full_rows, stats_rows, config, view="full")
    clean_summary = summarize_dataset(output_name, clean_rows, clean_stats, config, view="clean")

    write_json(artifact_dir / f"{output_name}_full_dataset.json", full_rows)
    write_json(artifact_dir / f"{output_name}_clean_dataset.json", clean_rows)
    write_json(artifact_dir / f"{output_name}_dataset.json", clean_rows)
    write_json(artifact_dir / f"{output_name}_full_dataset_summary.json", full_summary)
    write_json(artifact_dir / f"{output_name}_clean_dataset_summary.json", clean_summary)
    write_json(
        artifact_dir / f"{output_name}_build_report.json",
        {
            "output_name": output_name,
            "dry_summary": dry_summary,
            "cache_reports": cache_reports,
            "full_summary": full_summary,
            "clean_summary": clean_summary,
        },
    )
    write_text(
        artifact_dir / f"{output_name}_training_quality_report.md",
        build_quality_markdown(output_name, full_summary, clean_summary, sorted(clean_exclude_flags)),
    )
    return {
        "output_name": output_name,
        "full_samples": len(full_rows),
        "clean_samples": len(clean_rows),
        "required_pose_frames": dry_summary["required_pose_frames"],
        "cache_reports": cache_reports,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    result = build_training_dataset(config, args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

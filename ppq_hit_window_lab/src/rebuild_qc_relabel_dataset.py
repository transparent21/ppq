#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from common import DEFAULT_CONFIG_PATH, label_hist, label_name_map, load_config, load_json, rel_to_project, resolve_lab_path, resolve_project_path, write_json, write_text
from build_training_dataset import (
    BODY_JOINTS,
    bbox_center,
    bbox_from_body,
    body_distance,
    build_window_sequence,
    load_body_estimator,
    person_keypoints_from_subset_row,
    required_anchor_frames,
    valid_joint_count,
    zero_body,
    zero_hand_points,
)
from qc_sliding_window import now_iso


POSTPROCESS_NAME = "hit800ms_t48_qc"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Rebuild QC relabel dataset from manual hit-frame points")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--postprocess_name", default=POSTPROCESS_NAME)
    parser.add_argument("--output_name", default="hit800ms_t48_qc_final")
    parser.add_argument("--body_model", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def person_candidates(candidate: np.ndarray, subset: np.ndarray) -> List[Dict]:
    persons: List[Dict] = []
    if subset is None or len(subset) == 0:
        return persons
    for idx in range(len(subset)):
        body = person_keypoints_from_subset_row(candidate, subset[idx])
        bbox = bbox_from_body(body)
        center = body_center(body) or bbox_center(bbox)
        persons.append({"body": body, "bbox": bbox, "center": center, "valid_joints": valid_joint_count(body)})
    return persons


def body_center(body: Sequence[Sequence[float]]) -> Optional[Tuple[float, float]]:
    pts = [(float(p[0]), float(p[1])) for p in body[:BODY_JOINTS] if len(p) >= 3 and float(p[2]) > 0 and (float(p[0]) != 0.0 or float(p[1]) != 0.0)]
    if not pts:
        return None
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def choose_nearest_point(persons: Sequence[Dict], x: float, y: float) -> Optional[Dict]:
    if not persons:
        return None
    return min(persons, key=lambda person: math.hypot(float(person["center"][0]) - x, float(person["center"][1]) - y))


def choose_by_anchor(persons: Sequence[Dict], anchor_body: Sequence[Sequence[float]], anchor_bbox: Sequence[int]) -> Optional[Dict]:
    if not persons:
        return None
    ac = bbox_center(anchor_bbox)
    scored = []
    for person in persons:
        dist = body_distance(person["body"], anchor_body)
        if dist is None:
            pc = bbox_center(person["bbox"])
            dist = math.hypot(pc[0] - ac[0], pc[1] - ac[1])
        scored.append((float(dist), -int(person.get("valid_joints", 0)), person))
    return min(scored, key=lambda item: (item[0], item[1]))[2]


def read_video_frame(video_path: Path, frame_index: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def detect_persons(body_estimator, video_path: Path, frame_index: int) -> Tuple[List[Dict], Optional[Tuple[int, int]]]:
    frame = read_video_frame(video_path, frame_index)
    if frame is None:
        return [], None
    candidate, subset = body_estimator(frame)
    return person_candidates(candidate, subset), frame.shape[:2]


def cache_segment_pose(row: Dict, point: Dict, cache_root: Path, body_estimator, overwrite: bool) -> Dict:
    video_id = str(row["video_id"]).zfill(3)
    segment_id = str(row["segment_id"])
    video_path = resolve_project_path(str(row["source_video"]))
    frame_indices = required_anchor_frames([row]).get(video_id, [])
    cache_dir = cache_root / segment_id / video_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    hit_frame = int(row["hit_frame"])

    hit_persons, frame_shape = detect_persons(body_estimator, video_path, hit_frame)
    anchor = choose_nearest_point(hit_persons, float(point["x"]), float(point["y"]))
    if anchor is None:
        return {"segment_id": segment_id, "ok": False, "error": "no_person_at_hit_frame"}
    anchor_body = anchor["body"]
    anchor_bbox = anchor["bbox"]

    wrote = 0
    skipped = 0
    failed = 0
    for frame_index in frame_indices:
        out_path = cache_dir / f"frame_{int(frame_index):06d}.json"
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        persons, shape = detect_persons(body_estimator, video_path, int(frame_index))
        chosen = choose_by_anchor(persons, anchor_body, anchor_bbox)
        if chosen is None:
            failed += 1
            payload = {
                "video_id": video_id,
                "segment_id": segment_id,
                "frame_index": int(frame_index),
                "ok": False,
                "quality_flags": ["pose_missing"],
                "selection_strategy": "manual_hit_point_anchor",
                "manual_hit_point": point,
                "person_bbox": [0, 0, 0, 0],
                "body": zero_body(),
                "hands": {"left": zero_hand_points(), "right": zero_hand_points()},
            }
        else:
            payload = {
                "video_id": video_id,
                "segment_id": segment_id,
                "frame_index": int(frame_index),
                "ok": True,
                "quality_flags": ["manual_relabel"],
                "selection_strategy": "manual_hit_point_anchor",
                "manual_hit_point": point,
                "manual_anchor_bbox": anchor_bbox,
                "person_bbox": chosen["bbox"],
                "body": chosen["body"],
                "hands": {"left": zero_hand_points(), "right": zero_hand_points()},
                "frame_width": int(shape[1]) if shape else None,
                "frame_height": int(shape[0]) if shape else None,
            }
        write_json(out_path, payload)
        wrote += 1
    return {
        "segment_id": segment_id,
        "video_id": video_id,
        "ok": True,
        "cache_root": rel_to_project(cache_root / segment_id),
        "frames": len(frame_indices),
        "wrote": wrote,
        "skipped": skipped,
        "failed": failed,
        "anchor_bbox": anchor_bbox,
    }


def summarize(rows: Sequence[Dict], name: str) -> Dict:
    return {
        "name": name,
        "generated_at": now_iso(),
        "total_samples": len(rows),
        "video_count": len({row["video_id"] for row in rows}),
        "label_names": label_name_map(rows),
        "label_counts": label_hist(rows),
        "video_counts": dict(Counter(str(row["video_id"]).zfill(3) for row in rows)),
        "quality_flag_counts": dict(Counter(flag for row in rows for flag in row.get("quality_flags", []))),
    }


def validate_dataset(rows: Sequence[Dict]) -> Dict:
    missing = []
    bad_shape = []
    for row in rows:
        path = resolve_project_path(str(row["skeleton_path"]))
        if not path.exists():
            missing.append(str(row["segment_id"]))
            continue
        payload = load_json(path)
        frames = payload.get("frames", [])
        if len(frames) != 48:
            bad_shape.append({"segment_id": row["segment_id"], "frames": len(frames)})
            continue
        for idx, frame in enumerate(frames):
            body = frame.get("body", [])
            if len(body) != 18 or any(len(point) < 3 for point in body):
                bad_shape.append({"segment_id": row["segment_id"], "frame": idx})
                break
    return {"missing_skeleton_files": missing, "bad_shape": bad_shape}


def build_markdown(report: Dict) -> str:
    return "\n".join(
        [
            "# QC Final Dataset Report",
            "",
            f"- Generated at: {report['generated_at']}",
            f"- Filtered source samples: {report['filtered_source_samples']}",
            f"- Relabel requested: {report['relabel_requested']}",
            f"- Manual points: {report['manual_points']}",
            f"- Rebuilt samples: {report['rebuilt_samples']}",
            f"- Final samples: {report['final_samples']}",
            f"- Missing skeleton files: {len(report['validation']['missing_skeleton_files'])}",
            f"- Bad shape rows: {len(report['validation']['bad_shape'])}",
            "",
            "## Label Counts",
            "",
            json.dumps(report["summary"]["label_counts"], ensure_ascii=False, indent=2),
            "",
            "## Video Counts",
            "",
            json.dumps(report["summary"]["video_counts"], ensure_ascii=False, indent=2),
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_dir = resolve_lab_path(config["artifact_dir"])
    post_dir = artifact_dir / "qc_postprocess" / args.postprocess_name
    manifest_rows = load_json(artifact_dir / f"{config['name']}_manifest.json")
    filtered_rows = load_json(artifact_dir / f"{args.postprocess_name}_filtered_dataset.json")
    relabel_rows = load_json(post_dir / "relabel_segments.json")
    points = load_json(post_dir / "relabel_points.json")
    relabel_ids = {str(row["segment_id"]) for row in relabel_rows}
    pointed_ids = set(points.keys()) & relabel_ids
    if args.limit > 0:
        pointed_ids = set(sorted(pointed_ids)[: args.limit])

    row_by_segment = {str(row["segment_id"]): row for row in manifest_rows}
    cache_root = resolve_lab_path(config["data_dir"]) / "pose_cache_qc_relabel" / args.output_name
    windows_root = resolve_lab_path(config["skeleton_window_dir"]) / args.output_name
    cache_reports = []
    rebuilt_rows: Dict[str, Dict] = {}
    if pointed_ids:
        model_path = resolve_project_path(args.body_model or config.get("body_model", "model/body_pose_model.pth"))
        body_estimator = load_body_estimator(model_path)
        for segment_id in sorted(pointed_ids):
            row = row_by_segment.get(segment_id)
            if row is None:
                continue
            report = cache_segment_pose(row, points[segment_id], cache_root, body_estimator, args.overwrite)
            cache_reports.append(report)
            if report.get("ok"):
                dataset_row, _ = build_window_sequence(row, cache_root / segment_id, windows_root, config, overwrite_windows=True)
                flags = set(dataset_row.get("quality_flags", []))
                flags.add("manual_relabel")
                dataset_row["quality_flags"] = sorted(flags)
                dataset_row["manual_relabel_point"] = points[segment_id]
                rebuilt_rows[segment_id] = dataset_row
            print(json.dumps(report, ensure_ascii=False), flush=True)

    final_rows = []
    for row in filtered_rows:
        segment_id = str(row["segment_id"])
        if segment_id in rebuilt_rows:
            final_rows.append(rebuilt_rows[segment_id])
        elif segment_id in relabel_ids:
            continue
        else:
            final_rows.append(row)

    summary = summarize(final_rows, args.output_name)
    validation = validate_dataset(final_rows)
    report = {
        "generated_at": now_iso(),
        "filtered_source_samples": len(filtered_rows),
        "relabel_requested": len(relabel_ids),
        "manual_points": len(points),
        "rebuilt_samples": len(rebuilt_rows),
        "final_samples": len(final_rows),
        "cache_reports": cache_reports,
        "summary": summary,
        "validation": validation,
    }
    write_json(artifact_dir / f"{args.output_name}_dataset.json", final_rows)
    write_json(artifact_dir / f"{args.output_name}_summary.json", summary)
    write_json(artifact_dir / f"{args.output_name}_build_report.json", report)
    write_text(artifact_dir / f"{args.output_name}_report.md", build_markdown(report))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

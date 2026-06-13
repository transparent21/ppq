#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Set

from common import DEFAULT_CONFIG_PATH, label_hist, label_name_map, load_config, load_json, resolve_lab_path, write_json, write_text
from qc_sliding_window import default_paths, now_iso


DELETE_TYPES = {"其他", "骨架错位"}
CORRECT_TYPES = {"跳到别人", "非击球者"}
DELETE_VIDEO_IDS = {"074", "076", "101", "102", "103"}
RELABEL_VIDEO_IDS = {"088", "100", "104"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Prepare QC postprocess manifests")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--state_path", type=Path, default=None)
    parser.add_argument("--output_name", default="hit800ms_t48_qc")
    return parser.parse_args()


def by_segment(rows: Sequence[Dict]) -> Dict[str, Dict]:
    return {str(row["segment_id"]): row for row in rows}


def video_id(row: Dict) -> str:
    return str(row["video_id"]).zfill(3)


def segment_rows(rows_by_segment: Dict[str, Dict], segment_ids: Set[str], reason_by_segment: Dict[str, str]) -> List[Dict]:
    out: List[Dict] = []
    for segment_id in sorted(segment_ids):
        row = rows_by_segment.get(segment_id)
        if not row:
            continue
        out.append(
            {
                "video_id": video_id(row),
                "segment_id": segment_id,
                "label": int(row["label"]),
                "label_name": str(row["label_name"]),
                "hit_frame": int(row["hit_frame"]),
                "source_video": row.get("source_video", ""),
                "skeleton_path": row.get("skeleton_path", ""),
                "reason": reason_by_segment.get(segment_id, ""),
            }
        )
    return out


def build_markdown(report: Dict) -> str:
    lines = [
        "# QC Postprocess Snapshot",
        "",
        f"- Generated at: {report['generated_at']}",
        f"- Source samples: {report['source_samples']}",
        f"- Deleted segments: {report['deleted_count']}",
        f"- Relabel segments: {report['relabel_count']}",
        f"- Filtered dataset samples: {report['filtered_samples']}",
        "",
        "## Rules",
        "",
        "- Delete problem types: `其他`, `骨架错位`.",
        "- Delete full videos: `074`, `076`, `101`, `102`, `103`.",
        "- Relabel problem types: `跳到别人`, `非击球者`.",
        "- Relabel full videos: `088`, `100`, `104`.",
        "- Delete wins if a segment appears in both sets.",
        "",
        "## Problem Type Counts",
        "",
        json.dumps(report["problem_type_counts"], ensure_ascii=False, indent=2),
        "",
        "## Deleted By Video",
        "",
        json.dumps(report["deleted_by_video"], ensure_ascii=False, indent=2),
        "",
        "## Relabel By Video",
        "",
        json.dumps(report["relabel_by_video"], ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = default_paths(config, args.dataset, args.state_path)
    dataset_path = paths["dataset"]
    state_path = paths["state"]
    rows = load_json(dataset_path)
    state = load_json(state_path)
    rows_by_segment = by_segment(rows)
    problems = state.get("problem_segments", {})

    delete_segments: Set[str] = set()
    delete_reasons: Dict[str, str] = {}
    relabel_segments: Set[str] = set()
    relabel_reasons: Dict[str, str] = {}

    for segment_id, problem in problems.items():
        problem_type = str(problem.get("problem_type", ""))
        if problem_type in DELETE_TYPES:
            delete_segments.add(segment_id)
            delete_reasons[segment_id] = f"problem_type:{problem_type}"
        if problem_type in CORRECT_TYPES:
            relabel_segments.add(segment_id)
            relabel_reasons[segment_id] = f"problem_type:{problem_type}"

    for row in rows:
        segment_id = str(row["segment_id"])
        vid = video_id(row)
        if vid in DELETE_VIDEO_IDS:
            delete_segments.add(segment_id)
            delete_reasons[segment_id] = f"delete_video:{vid}"
        if vid in RELABEL_VIDEO_IDS:
            relabel_segments.add(segment_id)
            relabel_reasons[segment_id] = f"relabel_video:{vid}"

    overlap = delete_segments & relabel_segments
    relabel_segments -= delete_segments
    for segment_id in overlap:
        relabel_reasons.pop(segment_id, None)

    filtered_rows = [row for row in rows if str(row["segment_id"]) not in delete_segments]
    deleted_rows = segment_rows(rows_by_segment, delete_segments, delete_reasons)
    relabel_rows = segment_rows(rows_by_segment, relabel_segments, relabel_reasons)
    problem_type_counts = Counter(str(item.get("problem_type", "")) for item in problems.values())
    report = {
        "generated_at": now_iso(),
        "source_dataset": str(dataset_path),
        "state_path": str(state_path),
        "source_samples": len(rows),
        "problem_segments": len(problems),
        "problem_type_counts": dict(problem_type_counts),
        "delete_types": sorted(DELETE_TYPES),
        "correct_types": sorted(CORRECT_TYPES),
        "delete_video_ids": sorted(DELETE_VIDEO_IDS),
        "relabel_video_ids": sorted(RELABEL_VIDEO_IDS),
        "overlap_delete_wins": sorted(overlap),
        "deleted_count": len(deleted_rows),
        "relabel_count": len(relabel_rows),
        "filtered_samples": len(filtered_rows),
        "deleted_by_video": dict(Counter(row["video_id"] for row in deleted_rows)),
        "relabel_by_video": dict(Counter(row["video_id"] for row in relabel_rows)),
        "filtered_label_counts": label_hist(filtered_rows),
        "filtered_label_names": label_name_map(filtered_rows),
    }

    artifact_dir = resolve_lab_path(config["artifact_dir"])
    out_dir = artifact_dir / "qc_postprocess" / args.output_name
    write_json(out_dir / "state_snapshot.json", state)
    write_json(out_dir / "qc_postprocess_report.json", report)
    write_text(out_dir / "qc_postprocess_report.md", build_markdown(report))
    write_json(out_dir / "deleted_segments.json", deleted_rows)
    write_json(out_dir / "relabel_segments.json", relabel_rows)
    write_json(out_dir / "relabel_points.json", {})
    write_json(artifact_dir / f"{args.output_name}_filtered_dataset.json", filtered_rows)
    write_json(artifact_dir / f"{args.output_name}_deleted_segments.json", deleted_rows)
    write_json(artifact_dir / f"{args.output_name}_relabel_segments.json", relabel_rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

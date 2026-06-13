#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List

from common import (
    DEFAULT_CONFIG_PATH,
    label_hist,
    label_name_map,
    load_annotations,
    load_config,
    load_json,
    markdown_table,
    rel_to_project,
    resolve_lab_path,
    resolve_project_path,
    video_counts,
    write_json,
    write_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Quality check hit-window manifest")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--skip_skeleton_scan", action="store_true")
    return parser.parse_args()


def scan_skeleton_lengths(samples: List[Dict]) -> Dict:
    length_counts = Counter()
    empty_samples: List[Dict] = []
    missing_files: List[str] = []
    for row in samples:
        path = resolve_project_path(row["skeleton_path"])
        if not path.exists():
            missing_files.append(rel_to_project(path))
            continue
        try:
            payload = load_json(path)
            frames = payload.get("frames", []) if isinstance(payload, dict) else []
        except Exception:
            frames = []
        length_counts[len(frames)] += 1
        if len(frames) == 0:
            empty_samples.append(
                {
                    "video_id": row["video_id"],
                    "segment_id": row["segment_id"],
                    "label": row["label"],
                    "label_name": row["label_name"],
                    "skeleton_path": row["skeleton_path"],
                }
            )
    return {
        "sequence_length_counts": {str(k): length_counts[k] for k in sorted(length_counts.keys())},
        "empty_sequence_count": len(empty_samples),
        "empty_sequences": empty_samples,
        "missing_skeleton_files": missing_files,
    }


def build_markdown(report: Dict) -> str:
    flag_rows = [(key, value) for key, value in report["quality_flag_counts"].items()]
    label_rows = []
    names = report["label_names"]
    for label, count in report["label_counts"].items():
        label_rows.append((label, names.get(label, ""), count))
    fps_rows = [(key, value) for key, value in report["fps_counts"].items()]

    lines = [
        "# Hit-Window Manifest Quality Report",
        "",
        "## Summary",
        "",
        f"- Manifest samples: {report['manifest_samples']}",
        f"- Source annotation samples: {report['source_annotation_samples']}",
        f"- Videos in manifest: {report['video_count']}",
        f"- Missing source files: {len(report['missing_source_files'])}",
        f"- Invalid frame-index rows: {len(report['invalid_frame_index_rows'])}",
        f"- Train-ready shape check: each row should have target_len={report['target_len']}",
        "",
        "## Label Counts",
        "",
        markdown_table(["label", "label_name", "count"], label_rows),
        "",
        "## FPS Counts",
        "",
        markdown_table(["fps", "count"], fps_rows),
        "",
        "## Quality Flags",
        "",
        markdown_table(["flag", "count"], flag_rows) if flag_rows else "No quality flags.",
        "",
        "## Skeleton Sequence Scan",
        "",
        f"- Empty skeleton sequences: {report['skeleton_scan'].get('empty_sequence_count', 'skipped')}",
    ]
    empty = report["skeleton_scan"].get("empty_sequences", [])
    if empty:
        lines.extend(["", markdown_table(["video_id", "segment_id", "label_name"], [(x["video_id"], x["segment_id"], x["label_name"]) for x in empty])])
    return "\n".join(lines) + "\n"


def quality_check(config: Dict, manifest_path: Path, skip_skeleton_scan: bool) -> Dict:
    manifest = load_json(manifest_path)
    annotation_file = resolve_project_path(config["annotation_file"])
    source_samples = load_annotations(annotation_file)
    target_len = int(config["target_len"])

    missing_source_files: List[str] = []
    invalid_hit_rows: List[Dict] = []
    invalid_frame_index_rows: List[Dict] = []
    source_video_ids = set()
    flag_counts = Counter()
    fps_counts = Counter()

    for row in manifest:
        source_video = resolve_project_path(row["source_video"]) if row.get("source_video") else None
        source_hit_doc = resolve_project_path(row["source_hit_doc"]) if row.get("source_hit_doc") else None
        if source_video is None or not source_video.exists():
            missing_source_files.append(row.get("source_video", ""))
        if source_hit_doc is None or not source_hit_doc.exists():
            missing_source_files.append(row.get("source_hit_doc", ""))

        source_video_ids.add(row["video_id"])
        for flag in row.get("quality_flags", []):
            flag_counts[flag] += 1
        fps_counts[f"{float(row['fps']):.2f}"] += 1

        hit_frame = int(row["hit_frame"])
        total_frames = int(row.get("total_frames") or 0)
        if total_frames > 0 and not (0 <= hit_frame < total_frames):
            invalid_hit_rows.append({"video_id": row["video_id"], "segment_id": row["segment_id"], "hit_frame": hit_frame})

        indices = row.get("source_frame_indices", [])
        bad_len = len(indices) != target_len
        bad_bounds = total_frames > 0 and any((idx < 0 or idx >= total_frames) for idx in indices)
        if bad_len or bad_bounds:
            invalid_frame_index_rows.append(
                {
                    "video_id": row["video_id"],
                    "segment_id": row["segment_id"],
                    "len": len(indices),
                    "bad_bounds": bool(bad_bounds),
                }
            )

    skeleton_scan = {} if skip_skeleton_scan else scan_skeleton_lengths(source_samples)

    report = {
        "config_name": config["name"],
        "manifest_path": rel_to_project(manifest_path),
        "manifest_samples": len(manifest),
        "source_annotation_samples": len(source_samples),
        "sample_count_matches_annotation": len(manifest) == len(source_samples),
        "video_count": len(source_video_ids),
        "target_len": target_len,
        "label_names": label_name_map(manifest),
        "label_counts": label_hist(manifest),
        "video_counts": video_counts(manifest),
        "fps_counts": {key: fps_counts[key] for key in sorted(fps_counts.keys(), key=float)},
        "quality_flag_counts": {key: flag_counts[key] for key in sorted(flag_counts.keys())},
        "missing_source_files": sorted(set(missing_source_files)),
        "invalid_hit_rows": invalid_hit_rows,
        "invalid_frame_index_rows": invalid_frame_index_rows,
        "skeleton_scan": skeleton_scan,
    }
    return report


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_dir = resolve_lab_path(config["artifact_dir"])
    manifest_path = args.manifest or artifact_dir / f"{config['name']}_manifest.json"
    report = quality_check(config, manifest_path=manifest_path, skip_skeleton_scan=args.skip_skeleton_scan)

    json_path = artifact_dir / f"{config['name']}_quality_report.json"
    md_path = artifact_dir / f"{config['name']}_quality_report.md"
    write_json(json_path, report)
    write_text(md_path, build_markdown(report))
    print(
        {
            "quality_report": str(json_path),
            "markdown": str(md_path),
            "sample_count_matches_annotation": report["sample_count_matches_annotation"],
            "missing_source_files": len(report["missing_source_files"]),
            "invalid_frame_index_rows": len(report["invalid_frame_index_rows"]),
        }
    )


if __name__ == "__main__":
    main()

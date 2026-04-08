#!/usr/bin/env python3
"""Select validation video_ids by choosing the least-sample video per label.

This script reads the current dataset summary, segment->label map and dataset
annotations, then writes a reproducible fixed validation plan that can be fed
directly into the training entry via --val_plan.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Select least-sample validation videos")
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument(
        "--dataset_summary",
        type=str,
        default="ppq_tcn_dataset/annotations/dataset_summary.json",
    )
    parser.add_argument(
        "--segment_label_map",
        type=str,
        default="ppq_tcn_dataset/annotations/segment_label_map.json",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="ppq_tcn_dataset/annotations/dataset.json",
    )
    parser.add_argument(
        "--label_map",
        type=str,
        default="ppq_tcn_dataset/annotations/label_map.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="ppq_tcn_dataset/annotations/validation_least_sample_plan.json",
    )
    return parser.parse_args()


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(root: Path, maybe_rel: str) -> Path:
    path = Path(maybe_rel)
    return path if path.is_absolute() else root / path


def build_selection(
    project_root: Path,
    dataset_summary_path: Path,
    segment_label_map_path: Path,
    dataset_path: Path,
    label_map_path: Path,
) -> Dict:
    summary_payload = load_json(dataset_summary_path)
    summary = summary_payload.get("summary", summary_payload)
    per_video = {str(k): int(v) for k, v in summary.get("per_video", {}).items()}
    dataset_rows = load_json(dataset_path)
    segment_label_map = {str(k): int(v) for k, v in load_json(segment_label_map_path).items()}
    label_map_raw = load_json(label_map_path)

    video_to_label = defaultdict(set)
    for row in dataset_rows:
        video_id = str(row["video_id"])
        label_id = int(row["label"])
        video_to_label[video_id].add(label_id)

    label_to_videos: Dict[int, List[str]] = defaultdict(list)
    for video_id, label_id in segment_label_map.items():
        if video_id in per_video and video_id in video_to_label and label_id in video_to_label[video_id]:
            label_to_videos[label_id].append(video_id)

    per_class: Dict[str, Dict] = {}
    selected_video_ids: List[str] = []

    for label_id in sorted(label_to_videos.keys()):
        candidate_ids = sorted(set(label_to_videos[label_id]))
        if not candidate_ids:
            raise ValueError(f"No candidate video_ids found for label {label_id}")

        ranked: List[Tuple[int, str]] = sorted((per_video[video_id], video_id) for video_id in candidate_ids)
        min_count, selected_video = ranked[0]
        selected_video_ids.append(selected_video)

        label_name = None
        for name, idx in label_map_raw.items():
            if int(idx) == label_id:
                label_name = str(name)
                break

        per_class[str(label_id)] = {
            "label_name": label_name,
            "selected_video_id": selected_video,
            "selected_sample_count": int(min_count),
            "candidate_video_ids": candidate_ids,
            "candidate_sample_counts": {vid: int(per_video[vid]) for vid in candidate_ids},
        }

    validation_plan = {
        "method": "least_sample_per_label",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "source_files": {
            "dataset_summary": str(dataset_summary_path),
            "segment_label_map": str(segment_label_map_path),
            "dataset": str(dataset_path),
            "label_map": str(label_map_path),
        },
        "video_ids": selected_video_ids,
        "per_class": per_class,
    }
    return validation_plan


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()

    dataset_summary_path = resolve_path(project_root, args.dataset_summary)
    segment_label_map_path = resolve_path(project_root, args.segment_label_map)
    dataset_path = resolve_path(project_root, args.dataset)
    label_map_path = resolve_path(project_root, args.label_map)
    output_path = resolve_path(project_root, args.output)

    plan = build_selection(
        project_root=project_root,
        dataset_summary_path=dataset_summary_path,
        segment_label_map_path=segment_label_map_path,
        dataset_path=dataset_path,
        label_map_path=label_map_path,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    print(json.dumps({"output": str(output_path), "video_ids": plan["video_ids"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
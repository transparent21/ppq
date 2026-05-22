#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_JSON = ROOT / "ppq_tcn_dataset" / "annotations" / "dataset.json"


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _parse_video_ids(video_ids_arg: str) -> List[str]:
    if not video_ids_arg:
        return []
    out: List[str] = []
    for part in video_ids_arg.split(","):
        token = part.strip()
        if not token:
            continue
        out.append(token.zfill(3) if token.isdigit() else token)
    return sorted(set(out))


def _segment_sort_key(segment_id: str):
    try:
        if "_" in segment_id:
            a, b = segment_id.split("_", 1)
            return int(a), int(b)
        return 0, int(segment_id)
    except Exception:
        return 0, segment_id


def _sample_indices(n: int, k: int) -> List[int]:
    if n <= 0:
        return []
    if k <= 0:
        return []
    if n <= k:
        return list(range(n))
    if k == 1:
        return [0]

    picked: List[int] = []
    for i in range(k):
        idx = round(i * (n - 1) / (k - 1))
        if idx not in picked:
            picked.append(idx)

    # Fill rare duplicate gaps from left to right.
    if len(picked) < k:
        remaining = [i for i in range(n) if i not in set(picked)]
        needed = k - len(picked)
        picked.extend(remaining[:needed])
        picked = sorted(set(picked))

    if len(picked) > k:
        picked = picked[:k]
    return picked


def build_samples(dataset_rows: Sequence[Dict], per_video: int, selected_video_ids: Sequence[str]) -> Dict:
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for row in dataset_rows:
        video_id = str(row.get("video_id", "")).zfill(3)
        if selected_video_ids and video_id not in selected_video_ids:
            continue
        grouped[video_id].append(row)

    samples: List[Dict] = []
    video_summaries: List[Dict] = []

    for video_id in sorted(grouped.keys()):
        rows = sorted(grouped[video_id], key=lambda r: _segment_sort_key(str(r.get("segment_id", ""))))
        n = len(rows)
        indices = _sample_indices(n, per_video)
        selected = [rows[i] for i in indices]

        for rank, row in enumerate(selected, start=1):
            segment_id = str(row.get("segment_id", ""))
            sample_key = f"{video_id}::{segment_id}"
            samples.append(
                {
                    "sample_key": sample_key,
                    "video_id": video_id,
                    "segment_id": segment_id,
                    "skeleton_path": row.get("skeleton_path"),
                    "label": row.get("label"),
                    "label_name": row.get("label_name"),
                    "sample_rank": rank,
                    "source_index": indices[rank - 1] + 1,
                    "source_total": n,
                    "sample_reason": f"uniform_{per_video}_bins",
                    "status": "todo",
                }
            )

        video_summaries.append(
            {
                "video_id": video_id,
                "total_segments": n,
                "requested_per_video": per_video,
                "picked": len(selected),
                "insufficient_segments": n < per_video,
                "picked_source_indices_1based": [i + 1 for i in indices],
            }
        )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "per_video": per_video,
        "selected_video_ids": list(selected_video_ids),
        "total_samples": len(samples),
        "samples": samples,
        "video_summary": video_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build evenly sampled skeleton QC checklist from dataset.json")
    parser.add_argument("--dataset_json", type=str, default=str(DEFAULT_DATASET_JSON))
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--per_video", type=int, default=5)
    parser.add_argument("--video_ids", type=str, default="", help="Comma-separated video IDs, e.g. 001,002")
    parser.add_argument("--all_videos", action="store_true", help="Use all video IDs in dataset")
    args = parser.parse_args()

    dataset_path = Path(args.dataset_json)
    if not dataset_path.exists():
        raise FileNotFoundError(f"dataset_json not found: {dataset_path}")
    if args.per_video <= 0:
        raise ValueError("--per_video must be > 0")

    rows = _load_json(dataset_path)
    if not isinstance(rows, list):
        raise ValueError("dataset_json must be a list")

    parsed_video_ids = _parse_video_ids(args.video_ids)
    if args.all_videos or not parsed_video_ids:
        selected_video_ids = []
    else:
        selected_video_ids = parsed_video_ids

    payload = build_samples(rows, per_video=args.per_video, selected_video_ids=selected_video_ids)

    output_dir = Path(args.output_dir)
    samples_path = output_dir / "samples.json"
    summary_path = output_dir / "sampling_summary.json"

    _write_json(samples_path, payload)
    _write_json(
        summary_path,
        {
            "generated_at": payload["generated_at"],
            "per_video": payload["per_video"],
            "total_samples": payload["total_samples"],
            "videos": payload["video_summary"],
        },
    )

    print(f"[OK] samples: {samples_path}")
    print(f"[OK] summary: {summary_path}")
    print(f"[INFO] total_samples={payload['total_samples']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import DEFAULT_CONFIG_PATH, load_config, load_json, resolve_lab_path, write_json
from qc_review_app import browser_clip_path, clip_path, ensure_browser_clip
from qc_sliding_window import video_cache_dir
from render_window_qc import render_sample_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Cache overlay QC videos for rebuilt relabel samples")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--postprocess_name", default="hit800ms_t48_qc")
    parser.add_argument("--cache_name", default="hit800ms_t48_qc_relabel_review")
    parser.add_argument("--video_fps", type=float, default=8.0)
    parser.add_argument("--max_width", type=int, default=960)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_dir = resolve_lab_path(config["artifact_dir"])
    dataset_path = args.dataset or artifact_dir / "hit800ms_t48_qc_final_dataset.json"
    rows = load_json(dataset_path)
    relabel_rows = load_json(artifact_dir / "qc_postprocess" / args.postprocess_name / "relabel_segments.json")
    relabel_ids = {str(row["segment_id"]) for row in relabel_rows}
    selected = [row for row in rows if str(row["segment_id"]) in relabel_ids]
    cache_dir = artifact_dir / "qc_relabel_review" / args.cache_name / "cache"

    results = []
    for idx, sample in enumerate(selected, start=1):
        video_id = str(sample["video_id"]).zfill(3)
        clip_dir = video_cache_dir(cache_dir, video_id) / "videos"
        result = render_sample_video(sample, clip_dir, args.video_fps, args.max_width, args.overwrite)
        if result.get("ok"):
            segment_id = str(sample["segment_id"])
            source = clip_path(cache_dir, segment_id, video_id)
            browser = browser_clip_path(cache_dir, segment_id, video_id)
            if source.exists() and source.stat().st_size > 1024:
                ensure_browser_clip(source, browser)
        results.append(result)
        if idx % 10 == 0 or idx == len(selected):
            print(json.dumps({"done": idx, "total": len(selected), "ok": sum(1 for r in results if r.get("ok"))}, ensure_ascii=False), flush=True)

    manifest = {
        "dataset": str(dataset_path),
        "cache_dir": str(cache_dir),
        "sample_count": len(selected),
        "ok": sum(1 for row in results if row.get("ok")),
        "results": results,
    }
    write_json(artifact_dir / "qc_relabel_review" / args.cache_name / "render_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

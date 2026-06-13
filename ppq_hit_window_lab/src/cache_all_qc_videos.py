#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from common import DEFAULT_CONFIG_PATH, load_config, load_json
from qc_review_app import browser_clip_path, clip_path, default_paths, ensure_browser_clip
from qc_sliding_window import samples_by_video, unique_video_ids, video_cache_dir
from render_window_qc import render_sample_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Cache QC overlay videos for the full dataset")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--state_path", type=Path, default=None)
    parser.add_argument("--video_fps", type=float, default=8.0)
    parser.add_argument("--max_width", type=int, default=960)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--progress_every", type=int, default=25)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def flatten_samples(by_video: Dict[str, List[Dict]], video_ids: List[str], limit: int) -> List[Tuple[str, Dict]]:
    rows: List[Tuple[str, Dict]] = []
    for video_id in video_ids:
        for sample in by_video.get(video_id, []):
            rows.append((video_id, sample))
            if limit > 0 and len(rows) >= limit:
                return rows
    return rows


def process_sample(paths: Dict[str, Path], sample: Dict, video_fps: float, max_width: int, overwrite: bool) -> Dict:
    video_id = str(sample["video_id"]).zfill(3)
    segment_id = str(sample["segment_id"])
    clip_dir = video_cache_dir(paths["cache"], video_id) / "videos"
    source = clip_path(paths["cache"], segment_id, video_id)
    browser = browser_clip_path(paths["cache"], segment_id, video_id)
    rendered = False
    converted = False

    if overwrite or not source.exists() or source.stat().st_size <= 1024:
        result = render_sample_video(sample, clip_dir, video_fps, max_width, overwrite)
        if not result.get("ok"):
            return {"ok": False, "segment_id": segment_id, "error": result.get("error", "render failed")}
        rendered = not bool(result.get("skipped"))

    if source.exists() and source.stat().st_size > 1024:
        before = browser.exists() and browser.stat().st_size > 1024
        ensure_browser_clip(source, browser)
        converted = not before
    else:
        return {"ok": False, "segment_id": segment_id, "error": "source video missing after render"}

    return {"ok": True, "segment_id": segment_id, "rendered": rendered, "converted": converted}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = default_paths(config, args.dataset, args.state_path)
    samples = load_json(paths["dataset"])
    by_video = samples_by_video(samples)
    video_ids = unique_video_ids(samples)

    tasks = flatten_samples(by_video, video_ids, args.limit)
    total = len(tasks)
    done = 0
    rendered = 0
    converted = 0
    failures = []

    workers = max(1, int(args.workers))
    if workers == 1:
        iterator = (process_sample(paths, sample, args.video_fps, args.max_width, args.overwrite) for _, sample in tasks)
        for result in iterator:
            done += 1
            segment_id = str(result.get("segment_id", ""))
            if result.get("ok"):
                rendered += int(bool(result.get("rendered")))
                converted += int(bool(result.get("converted")))
            else:
                failures.append({"segment_id": segment_id, "error": result.get("error", "failed")})
            if args.progress_every > 0 and (done % args.progress_every == 0 or done == total):
                print(
                    json.dumps(
                        {
                            "done": done,
                            "total": total,
                            "rendered": rendered,
                            "converted": converted,
                            "failures": len(failures),
                            "last_segment": segment_id,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_sample, paths, sample, args.video_fps, args.max_width, args.overwrite) for _, sample in tasks]
            for future in as_completed(futures):
                done += 1
                try:
                    result = future.result()
                except Exception as exc:
                    result = {"ok": False, "segment_id": "", "error": str(exc)}
                segment_id = str(result.get("segment_id", ""))
                if result.get("ok"):
                    rendered += int(bool(result.get("rendered")))
                    converted += int(bool(result.get("converted")))
                else:
                    failures.append({"segment_id": segment_id, "error": result.get("error", "failed")})
                if args.progress_every > 0 and (done % args.progress_every == 0 or done == total):
                    print(
                        json.dumps(
                            {
                                "done": done,
                                "total": total,
                                "workers": workers,
                                "rendered": rendered,
                                "converted": converted,
                                "failures": len(failures),
                                "last_segment": segment_id,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )

    report = {
        "dataset": str(paths["dataset"]),
        "cache_dir": str(paths["cache"]),
        "done": done,
        "total": total,
        "rendered": rendered,
        "converted": converted,
        "workers": workers,
        "failures": failures,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

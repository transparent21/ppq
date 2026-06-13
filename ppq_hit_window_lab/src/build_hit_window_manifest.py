#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from common import (
    DEFAULT_CONFIG_PATH,
    fps_bucket,
    label_hist,
    label_name_map,
    linspace_indices,
    load_annotations,
    load_config,
    parse_hit_doc,
    rel_to_project,
    resolve_lab_path,
    resolve_project_path,
    segment_ordinal,
    video_counts,
    video_metadata,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build hit-centered time-window manifest")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--allow_missing", action="store_true", help="Keep going when source data is missing")
    return parser.parse_args()


def frame_window(
    hit_frame: int,
    fps: float,
    total_frames: int,
    pre_ms: int,
    post_ms: int,
    target_len: int,
) -> Dict:
    raw_start = hit_frame - fps * pre_ms / 1000.0
    raw_end = hit_frame + fps * post_ms / 1000.0
    raw_indices = linspace_indices(raw_start, raw_end, target_len)

    if total_frames > 0:
        max_frame = total_frames - 1
        source_indices = [min(max(idx, 0), max_frame) for idx in raw_indices]
        clipped_start = min(max(int(raw_start), 0), max_frame)
        clipped_end = min(max(int(raw_end + 0.999999), 0), max_frame)
    else:
        source_indices = raw_indices
        clipped_start = int(raw_start)
        clipped_end = int(raw_end + 0.999999)

    expected_frames = max(1, int(round(fps * (pre_ms + post_ms) / 1000.0)) + 1)
    available_span = max(0, clipped_end - clipped_start + 1)
    flags: List[str] = []
    if total_frames > 0 and (raw_start < 0 or raw_end > total_frames - 1):
        flags.append("boundary_clipped")
    if total_frames > 0 and available_span < max(1, expected_frames // 2):
        flags.append("short_window")

    return {
        "raw_window_start_frame": round(raw_start, 3),
        "raw_window_end_frame": round(raw_end, 3),
        "clipped_window_start_frame": int(clipped_start),
        "clipped_window_end_frame": int(clipped_end),
        "expected_raw_frame_count": int(expected_frames),
        "unique_source_frame_count": int(len(set(source_indices))),
        "source_frame_indices": source_indices,
        "flags": flags,
    }


def nearest_hit_gap_ms(hits: List[Dict], index: int, fps: float) -> Optional[float]:
    gaps: List[float] = []
    hit_frame = int(hits[index]["frame"])
    if index > 0:
        gaps.append((hit_frame - int(hits[index - 1]["frame"])) / fps * 1000.0)
    if index + 1 < len(hits):
        gaps.append((int(hits[index + 1]["frame"]) - hit_frame) / fps * 1000.0)
    valid = [gap for gap in gaps if gap >= 0]
    return min(valid) if valid else None


def build_manifest(config: Dict, allow_missing: bool = False) -> Dict:
    annotation_file = resolve_project_path(config["annotation_file"])
    video_root = resolve_project_path(config["video_root"])
    hit_doc_root = resolve_project_path(config["hit_doc_root"])
    artifact_dir = resolve_lab_path(config["artifact_dir"])

    pre_ms = int(config["pre_ms"])
    post_ms = int(config["post_ms"])
    target_len = int(config["target_len"])
    overlap_ms = float(config.get("nearby_hit_overlap_ms", pre_ms + post_ms))
    strict = bool(config.get("strict_source_checks", True)) and not allow_missing

    samples = load_annotations(annotation_file)
    videos_by_id, duplicate_videos = __import__("common").find_videos(video_root)

    hit_cache: Dict[str, Dict] = {}
    meta_cache: Dict[str, Dict] = {}
    errors: List[str] = []
    manifest: List[Dict] = []

    for row in samples:
        video_id = row["video_id"]
        hit_doc = hit_doc_root / f"{video_id}_hits.txt"
        video_path = videos_by_id.get(video_id)
        flags: List[str] = []

        if video_path is None:
            message = f"Missing video for video_id={video_id}"
            errors.append(message)
            flags.append("missing_video")
            if strict:
                continue

        if not hit_doc.exists():
            message = f"Missing hit doc for video_id={video_id}: {hit_doc}"
            errors.append(message)
            flags.append("missing_hit_doc")
            if strict:
                continue

        if video_id not in hit_cache and hit_doc.exists():
            header, hits = parse_hit_doc(hit_doc)
            hit_cache[video_id] = {"header": header, "hits": hits}
        hit_payload = hit_cache.get(video_id, {"header": {}, "hits": []})

        if video_id not in meta_cache and video_path is not None:
            meta_cache[video_id] = video_metadata(video_path, hit_header=hit_payload["header"])
        meta = meta_cache.get(video_id, {"fps": 0.0, "total_frames": 0})
        fps = float(meta.get("fps", 0.0))
        total_frames = int(meta.get("total_frames", 0))
        if fps <= 0:
            errors.append(f"Invalid FPS for video_id={video_id}")
            flags.append("invalid_fps")
            if strict:
                continue

        ordinal = segment_ordinal(row["segment_id"])
        hit_index = ordinal - 1
        hits = hit_payload["hits"]
        if hit_index < 0 or hit_index >= len(hits):
            errors.append(f"Missing hit line for segment_id={row['segment_id']} video_id={video_id}")
            flags.append("missing_hit_line")
            if strict:
                continue
            hit = {"frame": -1, "time_sec": None, "timecode": ""}
        else:
            hit = hits[hit_index]

        hit_frame = int(hit["frame"])
        if total_frames > 0 and (hit_frame < 0 or hit_frame >= total_frames):
            flags.append("hit_frame_out_of_bounds")

        window = frame_window(
            hit_frame=hit_frame,
            fps=fps,
            total_frames=total_frames,
            pre_ms=pre_ms,
            post_ms=post_ms,
            target_len=target_len,
        )
        flags.extend(window["flags"])

        nearest_gap = None
        if 0 <= hit_index < len(hits):
            nearest_gap = nearest_hit_gap_ms(hits, hit_index, fps=fps)
            if nearest_gap is not None and nearest_gap <= overlap_ms:
                flags.append("nearby_hit_overlap")

        manifest.append(
            {
                "video_id": video_id,
                "segment_id": row["segment_id"],
                "label": row["label"],
                "label_name": row["label_name"],
                "source_video": rel_to_project(video_path) if video_path else "",
                "source_hit_doc": rel_to_project(hit_doc),
                "hit_frame": hit_frame,
                "hit_time_sec": hit.get("time_sec"),
                "fps": round(fps, 6),
                "total_frames": total_frames,
                "pre_ms": pre_ms,
                "post_ms": post_ms,
                "target_len": target_len,
                "source_frame_indices": window["source_frame_indices"],
                "quality_flags": sorted(set(flags)),
                "raw_window_start_frame": window["raw_window_start_frame"],
                "raw_window_end_frame": window["raw_window_end_frame"],
                "clipped_window_start_frame": window["clipped_window_start_frame"],
                "clipped_window_end_frame": window["clipped_window_end_frame"],
                "expected_raw_frame_count": window["expected_raw_frame_count"],
                "unique_source_frame_count": window["unique_source_frame_count"],
                "nearest_hit_gap_ms": round(nearest_gap, 3) if nearest_gap is not None else None,
            }
        )

    if strict and errors:
        error_preview = "\n".join(errors[:20])
        raise SystemExit(f"Source checks failed with {len(errors)} error(s):\n{error_preview}")

    flag_counts = Counter(flag for row in manifest for flag in row["quality_flags"])
    fps_counts = Counter(fps_bucket(row["fps"]) for row in manifest)
    samples_by_video = video_counts(manifest)
    large_videos = sorted(samples_by_video.items(), key=lambda item: item[1], reverse=True)[:20]

    summary = {
        "name": config["name"],
        "generated_at": __import__("common").now_iso(),
        "config": config,
        "annotation_file": rel_to_project(annotation_file),
        "video_root": rel_to_project(video_root),
        "hit_doc_root": rel_to_project(hit_doc_root),
        "total_samples": len(manifest),
        "source_annotation_samples": len(samples),
        "video_count": len(set(row["video_id"] for row in manifest)),
        "label_names": label_name_map(manifest),
        "label_counts": label_hist(manifest),
        "fps_counts": {key: fps_counts[key] for key in sorted(fps_counts.keys(), key=float)},
        "quality_flag_counts": {key: flag_counts[key] for key in sorted(flag_counts.keys())},
        "largest_videos_by_samples": large_videos,
        "duplicate_video_ids": {key: [rel_to_project(p) for p in paths] for key, paths in duplicate_videos.items()},
        "errors": errors,
    }

    manifest_path = artifact_dir / f"{config['name']}_manifest.json"
    summary_path = artifact_dir / f"{config['name']}_summary.json"
    write_json(manifest_path, manifest)
    write_json(summary_path, summary)
    return {"manifest_path": manifest_path, "summary_path": summary_path, "summary": summary}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    result = build_manifest(config, allow_missing=args.allow_missing)
    summary = result["summary"]
    print(
        {
            "manifest": str(result["manifest_path"]),
            "summary": str(result["summary_path"]),
            "total_samples": summary["total_samples"],
            "video_count": summary["video_count"],
            "quality_flag_counts": summary["quality_flag_counts"],
        }
    )


if __name__ == "__main__":
    main()

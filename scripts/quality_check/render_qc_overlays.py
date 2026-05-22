#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import util


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _choose_frame_rows(frames: Sequence[Dict], policy: str) -> List[Tuple[int, Dict]]:
    if not frames:
        return []
    if policy == "first":
        return [(0, frames[0])]
    if policy == "middle":
        mid = len(frames) // 2
        return [(mid, frames[mid])]
    if policy == "last":
        idx = len(frames) - 1
        return [(idx, frames[idx])]
    if policy == "all":
        return list(enumerate(frames))
    raise ValueError(f"Unknown frame policy: {policy}")


def _body_to_candidate_subset(body: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
    candidate_rows: List[List[float]] = []
    subset = np.full((1, 18), -1, dtype=np.int32)

    for joint_idx in range(min(18, len(body))):
        pt = body[joint_idx]
        if not isinstance(pt, (list, tuple)) or len(pt) < 3:
            continue
        x, y, c = float(pt[0]), float(pt[1]), float(pt[2])
        if c <= 0.0:
            continue
        if x == 0.0 and y == 0.0:
            continue
        subset[0, joint_idx] = len(candidate_rows)
        candidate_rows.append([x, y, c])

    if not candidate_rows:
        return np.zeros((0, 3), dtype=np.float32), subset
    return np.asarray(candidate_rows, dtype=np.float32), subset


def _resolve_frame_path(skeleton_path: Path, frame_filename: str) -> Path:
    return skeleton_path.parent / frame_filename


def _safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


def render_one(
    sample: Dict,
    frame_idx: int,
    frame_row: Dict,
    output_images_dir: Path,
    overwrite_images: bool,
) -> Dict:
    skeleton_rel_path = sample.get("skeleton_path")
    if not skeleton_rel_path:
        return {"ok": False, "error": "missing skeleton_path"}

    skeleton_path = ROOT / str(skeleton_rel_path)
    if not skeleton_path.exists():
        return {"ok": False, "error": f"skeleton json missing: {skeleton_path}"}

    frame_filename = str(frame_row.get("filename", ""))
    if not frame_filename:
        return {"ok": False, "error": "missing frame filename"}

    image_path = _resolve_frame_path(skeleton_path, frame_filename)
    if not image_path.exists():
        return {"ok": False, "error": f"frame image missing: {image_path}"}

    image = cv2.imread(str(image_path))
    if image is None:
        return {"ok": False, "error": f"failed to read image: {image_path}"}

    body = frame_row.get("body", [])
    candidate, subset = _body_to_candidate_subset(body)
    canvas = copy.deepcopy(image)
    if len(candidate) > 0:
        canvas = util.draw_bodypose(canvas, candidate, subset)

    video_id = str(sample.get("video_id", "")).zfill(3)
    segment_id = str(sample.get("segment_id", ""))
    stem = Path(frame_filename).stem
    out_name = f"{_safe_name(video_id)}_{_safe_name(segment_id)}_{frame_idx:03d}_{_safe_name(stem)}.jpg"
    out_path = output_images_dir / out_name

    if out_path.exists() and not overwrite_images:
        return {
            "ok": True,
            "image_path": out_path,
            "source_image_path": image_path,
            "frame_filename": frame_filename,
            "frame_index": frame_idx,
            "skipped_write": True,
        }

    output_images_dir.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(out_path), canvas)
    if not success:
        return {"ok": False, "error": f"failed to write output image: {out_path}"}

    return {
        "ok": True,
        "image_path": out_path,
        "source_image_path": image_path,
        "frame_filename": frame_filename,
        "frame_index": frame_idx,
        "skipped_write": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render skeleton overlays for sampled QC segments")
    parser.add_argument("--samples_json", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--frame_policy", type=str, default="middle", choices=["first", "middle", "last", "all"])
    parser.add_argument("--overwrite_images", action="store_true")
    args = parser.parse_args()

    samples_path = Path(args.samples_json)
    if not samples_path.exists():
        raise FileNotFoundError(f"samples_json not found: {samples_path}")

    payload = _load_json(samples_path)
    samples = payload.get("samples", [])
    if not isinstance(samples, list):
        raise ValueError("samples_json is invalid: samples must be a list")

    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"

    manifest_items: List[Dict] = []
    ok_count = 0

    for sample in samples:
        skeleton_rel_path = sample.get("skeleton_path")
        skeleton_path = ROOT / str(skeleton_rel_path)
        sample_key = str(sample.get("sample_key", ""))

        if not skeleton_rel_path or not skeleton_path.exists():
            manifest_items.append(
                {
                    "sample_key": sample_key,
                    "video_id": sample.get("video_id"),
                    "segment_id": sample.get("segment_id"),
                    "ok": False,
                    "error": f"missing skeleton json: {skeleton_path}",
                }
            )
            continue

        skel_payload = _load_json(skeleton_path)
        frames = skel_payload.get("frames", [])
        if not isinstance(frames, list) or not frames:
            manifest_items.append(
                {
                    "sample_key": sample_key,
                    "video_id": sample.get("video_id"),
                    "segment_id": sample.get("segment_id"),
                    "ok": False,
                    "error": "no frames in skeleton_sequence.json",
                }
            )
            continue

        for frame_idx, frame_row in _choose_frame_rows(frames, args.frame_policy):
            res = render_one(sample, frame_idx, frame_row, images_dir, args.overwrite_images)
            item = {
                "sample_key": sample_key,
                "video_id": sample.get("video_id"),
                "segment_id": sample.get("segment_id"),
                "label": sample.get("label"),
                "label_name": sample.get("label_name"),
                "frame_policy": args.frame_policy,
                "rendered_at": datetime.now().isoformat(timespec="seconds"),
            }
            if res.get("ok"):
                ok_count += 1
                item.update(
                    {
                        "ok": True,
                        "frame_index": res.get("frame_index"),
                        "frame_filename": res.get("frame_filename"),
                        "image_path": Path(res["image_path"]).relative_to(output_dir).as_posix(),
                        "source_image_path": Path(res["source_image_path"]).relative_to(ROOT).as_posix(),
                        "skipped_write": bool(res.get("skipped_write", False)),
                    }
                )
            else:
                item.update({"ok": False, "error": res.get("error", "unknown")})
            manifest_items.append(item)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "samples_json": str(samples_path),
        "frame_policy": args.frame_policy,
        "total_manifest_rows": len(manifest_items),
        "ok_rows": ok_count,
        "items": manifest_items,
    }

    manifest_path = output_dir / "render_manifest.json"
    _write_json(manifest_path, manifest)

    print(f"[OK] render manifest: {manifest_path}")
    print(f"[INFO] ok_rows={ok_count} / total_rows={len(manifest_items)}")


if __name__ == "__main__":
    main()

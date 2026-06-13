#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from common import DEFAULT_CONFIG_PATH, load_config, load_json, resolve_lab_path, resolve_project_path, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src import util


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Render QC overlays for generated hit-window skeletons")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--num_samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frame_policy", choices=["middle", "first", "last"], default="middle")
    parser.add_argument("--render_mode", choices=["images", "videos", "both"], default="images")
    parser.add_argument("--video_fps", type=float, default=8.0)
    parser.add_argument("--max_width", type=int, default=1280)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def body_to_candidate_subset(body: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
    candidate_rows: List[List[float]] = []
    subset = np.full((1, 18), -1, dtype=np.int32)
    for joint_idx in range(min(18, len(body))):
        point = body[joint_idx]
        if len(point) < 3:
            continue
        x, y, conf = float(point[0]), float(point[1]), float(point[2])
        if conf <= 0 or (x == 0.0 and y == 0.0):
            continue
        subset[0, joint_idx] = len(candidate_rows)
        candidate_rows.append([x, y, conf])
    if not candidate_rows:
        return np.zeros((0, 3), dtype=np.float32), subset
    return np.asarray(candidate_rows, dtype=np.float32), subset


def read_video_frame(video_path: Path, frame_index: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return frame


def resize_for_qc(image: np.ndarray, max_width: int) -> np.ndarray:
    if max_width <= 0 or image.shape[1] <= max_width:
        return image
    scale = max_width / float(image.shape[1])
    height = max(1, int(round(image.shape[0] * scale)))
    return cv2.resize(image, (max_width, height), interpolation=cv2.INTER_AREA)


def scale_body(body: Sequence[Sequence[float]], scale_x: float, scale_y: float) -> List[List[float]]:
    scaled: List[List[float]] = []
    for point in body:
        if len(point) < 3:
            scaled.append([0.0, 0.0, 0.0])
            continue
        scaled.append([float(point[0]) * scale_x, float(point[1]) * scale_y, float(point[2])])
    return scaled


def frame_quality(body: Sequence[Sequence[float]]) -> Dict:
    valid = []
    for point in body:
        if len(point) < 3:
            continue
        x, y, conf = float(point[0]), float(point[1]), float(point[2])
        if conf > 0 and not (x == 0.0 and y == 0.0):
            valid.append((x, y, conf))
    if not valid:
        return {"valid_joints": 0, "mean_conf": 0.0, "bbox": None, "center": None}
    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    confs = [p[2] for p in valid]
    bbox = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    center = [sum(xs) / len(xs), sum(ys) / len(ys)]
    return {
        "valid_joints": len(valid),
        "mean_conf": float(sum(confs) / len(confs)),
        "bbox": bbox,
        "center": center,
    }


def summarize_sequence_quality(frames: Sequence[Dict]) -> Dict:
    qualities = [frame_quality(frame.get("body", [])) for frame in frames]
    valid_counts = [int(q["valid_joints"]) for q in qualities]
    mean_confs = [float(q["mean_conf"]) for q in qualities]
    centers = [q.get("center") for q in qualities]
    center_jumps: List[float] = []
    prev = None
    for center in centers:
        if center is not None and prev is not None:
            center_jumps.append(float(np.linalg.norm(np.asarray(center) - np.asarray(prev))))
        if center is not None:
            prev = center
    return {
        "min_valid_joints": min(valid_counts) if valid_counts else 0,
        "mean_valid_joints": float(sum(valid_counts) / len(valid_counts)) if valid_counts else 0.0,
        "low_joint_frame_count": sum(1 for value in valid_counts if value < 9),
        "empty_frame_count": sum(1 for value in valid_counts if value == 0),
        "mean_conf": float(sum(mean_confs) / len(mean_confs)) if mean_confs else 0.0,
        "max_center_jump_px": max(center_jumps) if center_jumps else 0.0,
    }


def draw_hud(canvas: np.ndarray, lines: Sequence[str], warn: bool = False) -> np.ndarray:
    overlay = canvas.copy()
    panel_height = 28 + 24 * len(lines)
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], min(canvas.shape[0], panel_height)), (0, 0, 0), -1)
    canvas = cv2.addWeighted(overlay, 0.58, canvas, 0.42, 0)
    color = (40, 220, 255) if warn else (255, 255, 255)
    for idx, line in enumerate(lines):
        cv2.putText(canvas, line, (16, 28 + idx * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.64, color, 2, cv2.LINE_AA)
    return canvas


def make_browser_mp4(path: Path) -> None:
    tmp_path = path.with_name(path.stem + "_h264_tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    try:
        subprocess.run(cmd, check=True)
        if tmp_path.exists() and tmp_path.stat().st_size > 1024:
            tmp_path.replace(path)
        elif tmp_path.exists():
            tmp_path.unlink()
    except (FileNotFoundError, subprocess.CalledProcessError):
        if tmp_path.exists():
            tmp_path.unlink()


def choose_frame_index(frames: Sequence[Dict], policy: str) -> int:
    if not frames:
        return 0
    if policy == "first":
        return 0
    if policy == "last":
        return len(frames) - 1
    return len(frames) // 2


def render_overlay_frame(image: np.ndarray, frame_row: Dict, sample: Dict, payload: Dict, frame_idx: int, max_width: int) -> Tuple[np.ndarray, Dict]:
    original_h, original_w = image.shape[:2]
    canvas = resize_for_qc(image.copy(), max_width)
    scale_x = canvas.shape[1] / float(original_w)
    scale_y = canvas.shape[0] / float(original_h)
    body = scale_body(frame_row.get("body", []), scale_x, scale_y)
    quality = frame_quality(frame_row.get("body", []))
    candidate, subset = body_to_candidate_subset(body)
    if len(candidate) > 0:
        canvas = util.draw_bodypose(canvas, candidate, subset)

    source_frame_index = int(frame_row.get("source_frame_index", payload.get("hit_frame", 0)))
    hit_frame = int(payload.get("hit_frame", sample.get("hit_frame", 0)))
    is_hit = abs(source_frame_index - hit_frame) <= 1
    warn = quality["valid_joints"] < 9 or quality["mean_conf"] < 0.35
    lines = [
        f"{sample['video_id']} {sample['segment_id']} | {sample.get('label_name', '')}",
        f"window frame {frame_idx + 1}/{payload.get('target_len', '?')} | source frame {source_frame_index} | hit {hit_frame}{'  HIT' if is_hit else ''}",
        f"valid joints {quality['valid_joints']}/18 | mean conf {quality['mean_conf']:.2f}",
    ]
    return draw_hud(canvas, lines, warn=warn), quality


def render_sample_image(sample: Dict, output_dir: Path, frame_policy: str, max_width: int, overwrite: bool) -> Dict:
    skeleton_path = resolve_project_path(sample["skeleton_path"])
    payload = load_json(skeleton_path)
    frames = payload.get("frames", [])
    frame_idx = choose_frame_index(frames, frame_policy)
    frame_row = frames[frame_idx]
    source_video = resolve_project_path(payload.get("source_video") or sample.get("source_video", ""))
    source_frame_index = int(frame_row.get("source_frame_index", payload.get("hit_frame", 0)))
    image = read_video_frame(source_video, source_frame_index)
    if image is None:
        return {"ok": False, "sample": sample.get("segment_id"), "error": f"failed to read frame {source_frame_index}"}

    canvas, quality = render_overlay_frame(image, frame_row, sample, payload, frame_idx, max_width)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"{sample['video_id']}_{sample['segment_id']}_{frame_idx:03d}_frame_{source_frame_index:06d}.jpg"
    out_path = output_dir / out_name
    if out_path.exists() and not overwrite:
        return {"ok": True, "image_path": str(out_path), "skipped": True}
    ok = cv2.imwrite(str(out_path), canvas)
    return {
        "ok": bool(ok),
        "image_path": str(out_path),
        "video_id": sample["video_id"],
        "segment_id": sample["segment_id"],
        "frame_idx": frame_idx,
        "source_frame_index": source_frame_index,
        "quality": quality,
    }


def render_sample_video(sample: Dict, output_dir: Path, video_fps: float, max_width: int, overwrite: bool) -> Dict:
    skeleton_path = resolve_project_path(sample["skeleton_path"])
    payload = load_json(skeleton_path)
    frames = payload.get("frames", [])
    source_video = resolve_project_path(payload.get("source_video") or sample.get("source_video", ""))
    if not frames:
        return {"ok": False, "sample": sample.get("segment_id"), "error": "empty skeleton window"}

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{sample['video_id']}_{sample['segment_id']}_overlay.mp4"
    if out_path.exists() and not overwrite:
        return {"ok": True, "video_path": str(out_path), "skipped": True}

    writer = None
    qualities: List[Dict] = []
    written = 0
    try:
        for frame_idx, frame_row in enumerate(frames):
            source_frame_index = int(frame_row.get("source_frame_index", payload.get("hit_frame", 0)))
            image = read_video_frame(source_video, source_frame_index)
            if image is None:
                continue
            canvas, quality = render_overlay_frame(image, frame_row, sample, payload, frame_idx, max_width)
            qualities.append(quality)
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, float(video_fps), (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)
            written += 1
    finally:
        if writer is not None:
            writer.release()

    if written == 0:
        return {"ok": False, "sample": sample.get("segment_id"), "error": "failed to read any source frame"}
    make_browser_mp4(out_path)
    summary = summarize_sequence_quality(frames)
    return {
        "ok": True,
        "video_path": str(out_path),
        "video_id": sample["video_id"],
        "segment_id": sample["segment_id"],
        "written_frames": written,
        "target_len": len(frames),
        "quality_summary": summary,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_dir = resolve_lab_path(config["artifact_dir"])
    dataset_path = args.dataset or artifact_dir / f"{config['name']}_dataset.json"
    output_dir = args.output_dir or artifact_dir / "qc_overlays" / dataset_path.stem
    samples = load_json(dataset_path)
    rng = random.Random(args.seed)
    selected = list(samples)
    rng.shuffle(selected)
    selected = selected[: max(0, args.num_samples)]
    results: Dict[str, List[Dict]] = {}
    if args.render_mode in {"images", "both"}:
        image_dir = output_dir / "images"
        results["images"] = [render_sample_image(sample, image_dir, args.frame_policy, args.max_width, args.overwrite) for sample in selected]
    if args.render_mode in {"videos", "both"}:
        video_dir = output_dir / "videos"
        results["videos"] = [render_sample_video(sample, video_dir, args.video_fps, args.max_width, args.overwrite) for sample in selected]
    manifest_path = output_dir / "render_manifest.json"
    write_json(
        manifest_path,
        {
            "dataset": str(dataset_path),
            "output_dir": str(output_dir),
            "render_mode": args.render_mode,
            "video_fps": args.video_fps,
            "max_width": args.max_width,
            "results": results,
        },
    )
    flat_results = [row for rows in results.values() for row in rows]
    print(json.dumps({"manifest": str(manifest_path), "ok": sum(1 for r in flat_results if r.get("ok")), "total": len(flat_results)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

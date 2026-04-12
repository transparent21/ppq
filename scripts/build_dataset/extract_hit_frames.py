#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import cv2

ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = ROOT / "ppq_tcn_dataset"
RAW_ROOT = DATASET_ROOT / "raw_data"
VIDEOS_DIR = RAW_ROOT / "videos"
HIT_DOCS_DIR = RAW_ROOT / "hit_docs"
SEGMENTS_DIR = RAW_ROOT / "frames" / "segments"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".m4v"}


def _read_text_fallback(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "gbk", "gb2312", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _is_video(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS


def _video_id_from_stem(stem: str) -> Optional[str]:
    if not stem.isdigit():
        return None
    return stem.zfill(3)


def find_video_files(videos_dir: Optional[str] = None) -> Dict[str, str]:
    root = Path(videos_dir) if videos_dir else VIDEOS_DIR
    result: Dict[str, str] = {}
    if not root.exists():
        return result

    for label_dir in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name):
        for video_path in sorted([p for p in label_dir.iterdir() if _is_video(p)], key=lambda p: p.name):
            video_id = _video_id_from_stem(video_path.stem)
            if video_id is None:
                continue
            result[video_id] = str(video_path)
    return result


def parse_hit_frames(doc_path: str) -> List[int]:
    path = Path(doc_path)
    text = _read_text_fallback(path)

    frames: List[int] = []
    seen: Set[int] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        first_token = line.split(",", 1)[0].strip()
        if not first_token:
            continue

        try:
            frame_idx = int(first_token)
        except ValueError:
            continue

        if frame_idx < 0:
            continue
        if frame_idx in seen:
            continue

        seen.add(frame_idx)
        frames.append(frame_idx)

    frames.sort()
    return frames


def _safe_window(center_frame: int, max_frame_idx: int, pre_frames: int, post_frames: int) -> List[int]:
    start = max(0, center_frame - pre_frames)
    end = min(max_frame_idx, center_frame + post_frames)
    return list(range(start, end + 1))


def _extract_frame_indices(
    cap: cv2.VideoCapture,
    frame_indices: Sequence[int],
    out_dir: Path,
    image_ext: str,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        out_name = f"frame_{int(frame_idx):06d}{image_ext}"
        out_path = out_dir / out_name
        cv2.imwrite(str(out_path), frame)
        written += 1
    return written


def process_video(
    video_path: str,
    hit_frames: Sequence[int],
    output_dir: str,
    video_id: Optional[str] = None,
    pre_frames: int = 5,
    post_frames: int = 4,
    image_ext: str = ".png",
) -> Dict[str, int]:
    if pre_frames < 0 or post_frames < 0:
        raise ValueError("pre_frames and post_frames must be >= 0")

    hit_frames_sorted = sorted({int(x) for x in hit_frames if int(x) >= 0})
    if not hit_frames_sorted:
        return {"segments": 0, "frames_written": 0, "hits": 0}

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise RuntimeError(f"Invalid frame count from video: {video_path}")
        max_frame_idx = total_frames - 1

        seg_prefix = video_id if video_id else Path(video_path).stem
        total_written = 0

        for i, hit in enumerate(hit_frames_sorted, start=1):
            seg_id = f"{seg_prefix}_{i:04d}"
            seg_dir = output_root / seg_id

            frame_indices = _safe_window(hit, max_frame_idx, pre_frames=pre_frames, post_frames=post_frames)
            if not frame_indices:
                continue

            written = _extract_frame_indices(cap, frame_indices, seg_dir, image_ext=image_ext)
            total_written += written

    finally:
        cap.release()

    return {
        "segments": len(hit_frames_sorted),
        "frames_written": total_written,
        "hits": len(hit_frames_sorted),
    }


def _default_doc_path(video_id: str) -> Path:
    return HIT_DOCS_DIR / f"{video_id}_hits.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse hit docs and extract fixed windows into segment frame folders")
    parser.add_argument("--video_id", type=str, default=None, help="Single video id (e.g., 027)")
    parser.add_argument("--video_path", type=str, default=None, help="Explicit video path (overrides lookup by video_id)")
    parser.add_argument("--doc_path", type=str, default=None, help="Explicit hit doc path")
    parser.add_argument("--output_dir", type=str, default=None, help="Explicit segment output dir")
    parser.add_argument("--pre_frames", type=int, default=5, help="Frames before hit (inclusive window)")
    parser.add_argument("--post_frames", type=int, default=4, help="Frames after hit (inclusive window)")
    parser.add_argument("--image_ext", type=str, default=".png", choices=[".png", ".jpg", ".jpeg"])
    args = parser.parse_args()

    if args.video_path is None and args.video_id is None:
        raise ValueError("Provide --video_id or --video_path")

    video_id = args.video_id.zfill(3) if args.video_id else None

    video_path = args.video_path
    if video_path is None:
        video_map = find_video_files()
        if video_id not in video_map:
            raise FileNotFoundError(f"video_id not found under videos/: {video_id}")
        video_path = video_map[video_id]

    doc_path = Path(args.doc_path) if args.doc_path else _default_doc_path(video_id if video_id else Path(video_path).stem)
    if not doc_path.exists():
        raise FileNotFoundError(f"hit doc not found: {doc_path}")

    output_dir = args.output_dir
    if output_dir is None:
        vid = video_id if video_id else Path(video_path).stem
        output_dir = str(SEGMENTS_DIR / vid)

    hits = parse_hit_frames(str(doc_path))
    stats = process_video(
        video_path=video_path,
        hit_frames=hits,
        output_dir=output_dir,
        video_id=video_id,
        pre_frames=args.pre_frames,
        post_frames=args.post_frames,
        image_ext=args.image_ext,
    )
    print(json.dumps({"video_path": video_path, "doc_path": str(doc_path), **stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

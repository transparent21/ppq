#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import extract_hit_frames as ehf

DATASET_ROOT = ROOT / "ppq_tcn_dataset"
RAW_ROOT = DATASET_ROOT / "raw_data"
SRC_DIR_DEFAULT = RAW_ROOT / "2026-3-6_video_data"
VIDEOS_DIR = RAW_ROOT / "videos"
HIT_DOCS_DIR = RAW_ROOT / "hit_docs"
SEGMENTS_DIR = RAW_ROOT / "frames" / "segments"
ANNOTATIONS_DIR = DATASET_ROOT / "annotations"
LABEL_MAP_PATH = ANNOTATIONS_DIR / "label_map.json"
SEGMENT_LABEL_MAP_PATH = ANNOTATIONS_DIR / "segment_label_map.json"

# Chinese file stem -> existing label name
CN_TO_LABEL_NAME = {
    "反手上旋": "backhand-topspin",
    "反手挑球": "backhand-flick",
    "反手推挡": "backhand-block",
    "反手推挡2": "backhand-block",
    "正手上旋": "forehand-topspin",
    "正手平击球": "forehand-drive",
    "正手挑球": "forehand-flick",
    "正手放高球": "forehand-lob",
}

# Stable order for deterministic ID assignment
ORDERED_CN_STEMS = [
    "反手上旋",
    "反手挑球",
    "反手推挡",
    "反手推挡2",
    "正手上旋",
    "正手平击球",
    "正手挑球",
    "正手放高球",
]


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_text_fallback(path: Path) -> str:
    # Some hand-labeled hit files are encoded in GBK/GB2312 on Windows.
    for enc in ("utf-8", "utf-8-sig", "gbk", "gb2312", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    # Final fallback with replacement so the parser can still consume numeric lines.
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def next_id(existing_ids: List[str]) -> int:
    if not existing_ids:
        return 1
    return max(int(x) for x in existing_ids) + 1


def gather_source_pairs(source_dir: Path) -> List[Tuple[str, Path, Path]]:
    pairs: List[Tuple[str, Path, Path]] = []
    for stem in ORDERED_CN_STEMS:
        video = source_dir / f"{stem}.mp4"
        hits = source_dir / f"{stem}_hits.txt"
        if video.exists() and hits.exists():
            pairs.append((stem, video, hits))

    # Include any extra files not in ORDERED_CN_STEMS but still mappable.
    known = {x[0] for x in pairs}
    for video in sorted(source_dir.glob("*.mp4"), key=lambda p: p.name):
        stem = video.stem
        if stem in known:
            continue
        hits = source_dir / f"{stem}_hits.txt"
        if hits.exists() and stem in CN_TO_LABEL_NAME:
            pairs.append((stem, video, hits))
    return pairs


def prepare_assets(source_dir: Path, dry_run: bool = False) -> Tuple[List[str], List[Dict]]:
    label_map = load_json(LABEL_MAP_PATH)
    segment_label_map = load_json(SEGMENT_LABEL_MAP_PATH)

    source_pairs = gather_source_pairs(source_dir)
    if not source_pairs:
        raise RuntimeError(f"No valid video/hits pairs found in {source_dir}")

    existing_ids = list(segment_label_map.keys())
    cur_id = next_id(existing_ids)

    created_ids: List[str] = []
    assignment_rows: List[Dict] = []

    for stem, video_src, hits_src in source_pairs:
        if stem not in CN_TO_LABEL_NAME:
            continue

        label_name = CN_TO_LABEL_NAME[stem]
        if label_name not in label_map:
            raise KeyError(f"label_map.json does not contain label: {label_name}")

        video_id = f"{cur_id:03d}"
        cur_id += 1

        video_dst = VIDEOS_DIR / label_name / f"{video_id}.mp4"
        hit_dst = HIT_DOCS_DIR / f"{video_id}_hits.txt"

        assignment_rows.append({
            "video_id": video_id,
            "source_stem": stem,
            "label_name": label_name,
            "label_id": int(label_map[label_name]),
            "video_src": str(video_src),
            "video_dst": str(video_dst),
            "hits_src": str(hits_src),
            "hits_dst": str(hit_dst),
        })

        if dry_run:
            created_ids.append(video_id)
            continue

        video_dst.parent.mkdir(parents=True, exist_ok=True)
        HIT_DOCS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(video_src, video_dst)
        hit_text = read_text_fallback(hits_src)
        with open(hit_dst, "w", encoding="utf-8") as f:
            f.write(hit_text)

        segment_label_map[video_id] = int(label_map[label_name])
        created_ids.append(video_id)

    if not dry_run:
        write_json(SEGMENT_LABEL_MAP_PATH, segment_label_map)

    return created_ids, assignment_rows


def extract_segments_for_video_ids(video_ids: List[str], pre_frames: int = 5, post_frames: int = 4) -> None:
    video_dict = ehf.find_video_files()
    for video_id in video_ids:
        doc_path = HIT_DOCS_DIR / f"{video_id}_hits.txt"
        if not doc_path.exists():
            print(f"[WARN] Missing hit doc: {doc_path}")
            continue
        if video_id not in video_dict:
            print(f"[WARN] Missing video in videos/ for id={video_id}")
            continue

        hit_frames = ehf.parse_hit_frames(str(doc_path))
        if not hit_frames:
            print(f"[WARN] No valid hit frames: {doc_path}")
            continue

        output_dir = SEGMENTS_DIR / video_id
        ehf.process_video(
            video_dict[video_id],
            hit_frames,
            str(output_dir),
            video_id=video_id,
            pre_frames=pre_frames,
            post_frames=post_frames,
        )


def normalize_hit_docs_from_plan(assignments: List[Dict]) -> None:
    for row in assignments:
        src = Path(row.get("hits_src", ""))
        dst = Path(row.get("hits_dst", ""))
        if not src.exists() or not dst.exists():
            continue
        text = read_text_fallback(src)
        with open(dst, "w", encoding="utf-8") as f:
            f.write(text)


def _read_point_map(path: Optional[str]) -> Dict[str, Tuple[float, float]]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_absolute():
        p = ANNOTATIONS_DIR / p
    payload = load_json(p)
    out: Dict[str, Tuple[float, float]] = {}
    for k, v in payload.items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"point_map entry for {k} must be [x, y]")
        out[str(k)] = (float(v[0]), float(v[1]))
    return out


def _pick_point_interactive_for_video(video_id: str) -> Tuple[float, float]:
    from generate_skeleton_sequences import get_point_xy_interactive

    video_dir = SEGMENTS_DIR / video_id
    if not video_dir.exists():
        raise RuntimeError(f"Segment dir not found for interactive point selection: {video_dir}")

    seg_dirs = sorted([p for p in video_dir.iterdir() if p.is_dir()])
    if not seg_dirs:
        raise RuntimeError(f"No segment folders for video_id={video_id}")

    first_seg = seg_dirs[0]
    frame_files = sorted([p for p in first_seg.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    if not frame_files:
        raise RuntimeError(f"No frame images found in {first_seg}")

    print(f"[POINT] Select center point for video_id={video_id} on image: {frame_files[0]}")
    return get_point_xy_interactive(str(frame_files[0]))


def generate_skeleton_for_video_ids(
    video_ids: List[str],
    include_hands: bool,
    overwrite: bool,
    strategy: str,
    fixed_index: Optional[int],
    global_point: Optional[Tuple[float, float]],
    point_map: Dict[str, Tuple[float, float]],
    interactive_point: bool,
) -> None:
    # Delay heavy imports so dry-run and extraction-only workflows do not require torch.
    from generate_skeleton_sequences import Body, Hand, process_segment

    body_estimation = Body(str(ROOT / "model" / "body_pose_model.pth"))
    hand_estimation = Hand(str(ROOT / "model" / "hand_pose_model.pth"))

    resolved_points: Dict[str, Tuple[float, float]] = {}

    for video_id in video_ids:
        video_dir = SEGMENTS_DIR / video_id
        if not video_dir.exists():
            print(f"[WARN] Segment dir not found: {video_dir}")
            continue

        point_xy = None
        if strategy == "point_first":
            if video_id in point_map:
                point_xy = point_map[video_id]
            elif global_point is not None:
                point_xy = global_point
            elif interactive_point:
                point_xy = _pick_point_interactive_for_video(video_id)
            else:
                raise ValueError(
                    "strategy=point_first requires one of: --point x y, --point_map <json>, or --interactive_point"
                )
            resolved_points[video_id] = point_xy
            print(f"[POINT] video_id={video_id}, point={point_xy}")

        for seg_dir in sorted([p for p in video_dir.iterdir() if p.is_dir()]):
            out_json = seg_dir / "skeleton_sequence.json"
            if out_json.exists() and not overwrite:
                continue
            try:
                process_segment(
                    seg_dir,
                    body_estimation,
                    hand_estimation,
                    strategy=strategy,
                    fixed_index=fixed_index,
                    point_xy=point_xy,
                    include_hands=include_hands,
                )
                print(f"[OK] Skeleton: {out_json}")
            except Exception as e:
                print(f"[WARN] Failed skeleton for {seg_dir}: {e}")

    if strategy == "point_first" and resolved_points:
        points_out = ANNOTATIONS_DIR / "validation_20260306_points_used.json"
        write_json(points_out, {k: [v[0], v[1]] for k, v in sorted(resolved_points.items())})
        print(f"[POINT] Saved used points: {points_out}")


def build_validation_annotations(video_ids: List[str], output_name: str, summary_name: str) -> Tuple[int, Dict]:
    label_map = load_json(LABEL_MAP_PATH)
    segment_label_map = load_json(SEGMENT_LABEL_MAP_PATH)
    id_to_label = {int(v): k for k, v in label_map.items()}

    samples = []
    for video_id in sorted(video_ids):
        video_path = SEGMENTS_DIR / video_id
        if not video_path.exists():
            continue
        if video_id not in segment_label_map:
            continue

        label_id = int(segment_label_map[video_id])
        label_name = id_to_label.get(label_id)

        for seg_dir in sorted([p for p in video_path.iterdir() if p.is_dir()]):
            skel_path = seg_dir / "skeleton_sequence.json"
            if not skel_path.exists():
                continue
            rel_path = skel_path.relative_to(ROOT).as_posix()
            samples.append({
                "video_id": video_id,
                "segment_id": seg_dir.name,
                "skeleton_path": rel_path,
                "label": label_id,
                "label_name": label_name,
            })

    out_dataset = ANNOTATIONS_DIR / output_name
    write_json(out_dataset, samples)

    per_label = Counter(str(s["label"]) for s in samples)
    per_video = Counter(s["video_id"] for s in samples)
    summary = {
        "summary": {
            "total_samples": len(samples),
            "per_label": dict(sorted(per_label.items())),
            "per_video": dict(sorted(per_video.items())),
        }
    }

    out_summary = ANNOTATIONS_DIR / summary_name
    write_json(out_summary, summary)
    return len(samples), summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build validation dataset from raw_data/2026-3-6_video_data using existing pipeline."
    )
    parser.add_argument(
        "--source_dir",
        type=str,
        default=str(SRC_DIR_DEFAULT),
        help="Source directory containing Chinese-named *.mp4 and *_hits.txt files",
    )
    parser.add_argument("--dry_run", action="store_true", help="Only plan ID assignments, no writes")
    parser.add_argument("--skip_extract", action="store_true", help="Skip frame segment extraction")
    parser.add_argument("--skip_skeleton", action="store_true", help="Skip skeleton generation")
    parser.add_argument("--include_hands", action="store_true", help="Include hand keypoints in skeleton output")
    parser.add_argument("--overwrite_skeleton", action="store_true", help="Overwrite existing skeleton_sequence.json")
    parser.add_argument(
        "--strategy",
        type=str,
        default="largest_first",
        choices=["largest_first", "center_first", "fixed_index", "point_first"],
        help="Person selection strategy for skeleton generation",
    )
    parser.add_argument("--fixed_index", type=int, default=None, help="Used when --strategy=fixed_index")
    parser.add_argument(
        "--point",
        type=float,
        nargs=2,
        default=None,
        help="Global point (x y) for --strategy=point_first, applied to all videos unless overridden by point_map",
    )
    parser.add_argument(
        "--point_map",
        type=str,
        default=None,
        help="JSON file (under annotations/ or absolute path) mapping video_id -> [x, y] for --strategy=point_first",
    )
    parser.add_argument(
        "--interactive_point",
        action="store_true",
        help="When --strategy=point_first and no point for a video, open image window to click point per video",
    )
    parser.add_argument(
        "--output_dataset",
        type=str,
        default="dataset_val_20260306.json",
        help="Validation dataset json under annotations/",
    )
    parser.add_argument(
        "--pre_frames",
        type=int,
        default=5,
        help="Frames before each hit frame when extracting segment windows (default: 5)",
    )
    parser.add_argument(
        "--post_frames",
        type=int,
        default=4,
        help="Frames after each hit frame when extracting segment windows (default: 4)",
    )
    parser.add_argument(
        "--output_summary",
        type=str,
        default="dataset_val_20260306_summary.json",
        help="Validation summary json under annotations/",
    )
    parser.add_argument(
        "--output_plan",
        type=str,
        default="validation_20260306_plan.json",
        help="Plan/assignment report under annotations/",
    )
    parser.add_argument(
        "--from_plan",
        type=str,
        default=None,
        help="Resume from an existing plan JSON in annotations/ and skip new ID allocation",
    )
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"source_dir not found: {source_dir}")

    if args.from_plan:
        plan_path = Path(args.from_plan)
        if not plan_path.is_absolute():
            plan_path = ANNOTATIONS_DIR / plan_path
        plan = load_json(plan_path)
        video_ids = [str(x) for x in plan.get("video_ids", [])]
        assignment_rows = plan.get("assignments", [])
        if not video_ids:
            raise RuntimeError(f"No video_ids found in plan: {plan_path}")
    else:
        video_ids, assignment_rows = prepare_assets(source_dir, dry_run=args.dry_run)
        write_json(ANNOTATIONS_DIR / args.output_plan, {
            "source_dir": str(source_dir),
            "video_ids": video_ids,
            "assignments": assignment_rows,
            "dry_run": args.dry_run,
        })

    print(f"Prepared {len(video_ids)} videos. IDs: {', '.join(video_ids)}")

    if args.dry_run:
        return

    if args.from_plan:
        normalize_hit_docs_from_plan(assignment_rows)

    if not args.skip_extract:
        print("[STEP] Extracting hit frame segments...")
        extract_segments_for_video_ids(
            video_ids,
            pre_frames=args.pre_frames,
            post_frames=args.post_frames,
        )

    if not args.skip_skeleton:
        print("[STEP] Generating skeleton sequences...")
        point_map = _read_point_map(args.point_map)
        global_point = tuple(args.point) if args.point is not None else None
        generate_skeleton_for_video_ids(
            video_ids,
            include_hands=args.include_hands,
            overwrite=args.overwrite_skeleton,
            strategy=args.strategy,
            fixed_index=args.fixed_index,
            global_point=global_point,
            point_map=point_map,
            interactive_point=args.interactive_point,
        )

    total, summary = build_validation_annotations(
        video_ids,
        output_name=args.output_dataset,
        summary_name=args.output_summary,
    )

    print(f"[DONE] Validation dataset created with {total} samples")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import extract_hit_frames as ehf

import build_dataset_annotations as bda

DATASET_ROOT = ROOT / "ppq_tcn_dataset"
RAW_ROOT = DATASET_ROOT / "raw_data"
ANNOTATIONS_DIR = DATASET_ROOT / "annotations"

DATATEMP_DEFAULT = ROOT / "Datatemp"
VIDEOS_DIR = RAW_ROOT / "videos"
HIT_DOCS_DIR = RAW_ROOT / "hit_docs"
SEGMENTS_DIR = RAW_ROOT / "frames" / "segments"

LABEL_MAP_PATH = ANNOTATIONS_DIR / "label_map.json"
SEGMENT_LABEL_MAP_PATH = ANNOTATIONS_DIR / "segment_label_map.json"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_text_fallback(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "gbk", "gb2312", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _normalize_video_id(token: str) -> Optional[str]:
    s = str(token).strip()
    if not s or not s.isdigit():
        return None
    return s.zfill(3)


def _collect_ids_from_videos_dir(videos_dir: Path) -> List[str]:
    ids: List[str] = []
    allowed = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".m4v"}
    if not videos_dir.exists():
        return ids
    for label_dir in videos_dir.iterdir():
        if not label_dir.is_dir():
            continue
        for file_path in label_dir.iterdir():
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in allowed:
                continue
            vid = _normalize_video_id(file_path.stem)
            if vid:
                ids.append(vid)
    return ids


def _collect_ids_from_hit_docs(hit_docs_dir: Path) -> List[str]:
    ids: List[str] = []
    if not hit_docs_dir.exists():
        return ids
    for file_path in hit_docs_dir.iterdir():
        if not file_path.is_file() or file_path.suffix.lower() != ".txt":
            continue
        stem = file_path.stem
        if stem.endswith("_hits"):
            stem = stem[:-5]
        vid = _normalize_video_id(stem)
        if vid:
            ids.append(vid)
    return ids


def _collect_ids_from_segments(segments_dir: Path) -> List[str]:
    ids: List[str] = []
    if not segments_dir.exists():
        return ids
    for p in segments_dir.iterdir():
        if not p.is_dir():
            continue
        vid = _normalize_video_id(p.name)
        if vid:
            ids.append(vid)
    return ids


def _collect_used_ids_from_fs() -> List[str]:
    ids = set()
    ids.update(_collect_ids_from_videos_dir(VIDEOS_DIR))
    ids.update(_collect_ids_from_hit_docs(HIT_DOCS_DIR))
    ids.update(_collect_ids_from_segments(SEGMENTS_DIR))
    return sorted(ids)


class IdAllocator:
    def __init__(self, used_ids: Sequence[str]) -> None:
        self.used = set(used_ids)
        self.cursor = 1

    def next_id(self) -> str:
        while True:
            cand = f"{self.cursor:03d}"
            self.cursor += 1
            if cand in self.used:
                continue
            self.used.add(cand)
            return cand


@dataclass
class IngestRow:
    video_id: str
    label_name: str
    source_video: str
    target_video: str
    source_hits: Optional[str]
    target_hits: Optional[str]
    has_hits: bool


def _iter_videos_in_label_dir(label_dir: Path) -> List[Path]:
    allowed = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".m4v"}
    return sorted([p for p in label_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed], key=lambda p: p.name)


def _find_hits_for_video(source_video: Path, datatemp_root: Path) -> Optional[Path]:
    stem = source_video.stem

    candidates = [
        source_video.with_name(f"{stem}_hits.txt"),
        source_video.with_suffix(".txt"),
        datatemp_root / "hit_docs" / f"{stem}_hits.txt",
        datatemp_root / "hit_docs" / f"{stem}.txt",
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def ingest_datatemp_assets(
    datatemp_root: Path,
    dry_run: bool,
) -> Tuple[List[str], List[IngestRow], List[str]]:
    label_map: Dict[str, int] = load_json(LABEL_MAP_PATH)
    segment_label_map: Dict[str, int] = load_json(SEGMENT_LABEL_MAP_PATH)

    map_ids = {str(k).zfill(3) for k in segment_label_map.keys()}
    fs_ids = set(_collect_used_ids_from_fs())
    conflict_ids = sorted(fs_ids - map_ids)
    if conflict_ids:
        print("[WARN] IDs present on disk but missing in segment_label_map.json:")
        print("       ", ", ".join(conflict_ids))
        print("[WARN] These IDs will be skipped for new assignments.")

    allocator = IdAllocator(used_ids=sorted(map_ids | fs_ids))

    ingest_rows: List[IngestRow] = []
    missing_hits_videos: List[str] = []
    created_ids: List[str] = []

    label_dirs = sorted([p for p in datatemp_root.iterdir() if p.is_dir()], key=lambda p: p.name)
    for label_dir in label_dirs:
        label_name = label_dir.name
        if label_name not in label_map:
            print(f"[WARN] Skip unknown label folder: {label_dir}")
            continue

        source_videos = _iter_videos_in_label_dir(label_dir)
        for source_video in source_videos:
            vid = allocator.next_id()

            dst_video = VIDEOS_DIR / label_name / f"{vid}{source_video.suffix.lower()}"
            src_hits = _find_hits_for_video(source_video, datatemp_root)
            dst_hits = HIT_DOCS_DIR / f"{vid}_hits.txt" if src_hits else None

            row = IngestRow(
                video_id=vid,
                label_name=label_name,
                source_video=str(source_video),
                target_video=str(dst_video),
                source_hits=str(src_hits) if src_hits else None,
                target_hits=str(dst_hits) if dst_hits else None,
                has_hits=src_hits is not None,
            )
            ingest_rows.append(row)
            created_ids.append(vid)

            if not src_hits:
                missing_hits_videos.append(vid)

            if dry_run:
                continue

            dst_video.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_video, dst_video)

            if src_hits and dst_hits:
                HIT_DOCS_DIR.mkdir(parents=True, exist_ok=True)
                text = read_text_fallback(src_hits)
                with open(dst_hits, "w", encoding="utf-8") as f:
                    f.write(text)

            segment_label_map[vid] = int(label_map[label_name])

    if not dry_run:
        write_json(SEGMENT_LABEL_MAP_PATH, segment_label_map)

    return created_ids, ingest_rows, missing_hits_videos


def extract_segments(
    video_ids: List[str],
    pre_frames: int,
    post_frames: int,
) -> List[str]:
    video_map = ehf.find_video_files()
    extracted_ids: List[str] = []

    for video_id in video_ids:
        if video_id not in video_map:
            print(f"[WARN] video id not found in videos/: {video_id}")
            continue

        hits_doc = HIT_DOCS_DIR / f"{video_id}_hits.txt"
        if not hits_doc.exists():
            print(f"[WARN] missing hits doc for {video_id}, skipped extraction")
            continue

        hits = ehf.parse_hit_frames(str(hits_doc))
        if not hits:
            print(f"[WARN] no valid hits for {video_id}, skipped extraction")
            continue

        out_dir = SEGMENTS_DIR / video_id
        stats = ehf.process_video(
            video_path=video_map[video_id],
            hit_frames=hits,
            output_dir=str(out_dir),
            video_id=video_id,
            pre_frames=pre_frames,
            post_frames=post_frames,
        )
        print(f"[OK] extracted {video_id}: {stats}")
        extracted_ids.append(video_id)

    return extracted_ids


def _first_frame_of_video(video_id: str) -> Path:
    vdir = SEGMENTS_DIR / video_id
    seg_dirs = sorted([p for p in vdir.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not seg_dirs:
        raise RuntimeError(f"No segment dirs for video_id={video_id}")

    frame_files = sorted([p for p in seg_dirs[0].iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}], key=lambda p: p.name)
    if not frame_files:
        raise RuntimeError(f"No frames in segment dir: {seg_dirs[0]}")
    return frame_files[0]


def _resolve_points_for_videos(
    video_ids: List[str],
    strategy: str,
    point: Optional[Tuple[float, float]],
    point_map_path: Optional[Path],
    interactive_point: bool,
) -> Dict[str, Tuple[float, float]]:
    from generate_skeleton_sequences import get_point_xy_interactive

    if strategy != "point_first":
        return {}

    point_map: Dict[str, Tuple[float, float]] = {}
    if point_map_path and point_map_path.exists():
        payload = load_json(point_map_path)
        for k, v in payload.items():
            if isinstance(v, (list, tuple)) and len(v) == 2:
                point_map[str(k)] = (float(v[0]), float(v[1]))

    resolved: Dict[str, Tuple[float, float]] = {}
    for vid in video_ids:
        if vid in point_map:
            resolved[vid] = point_map[vid]
            continue
        if point is not None:
            resolved[vid] = point
            continue
        if interactive_point:
            frame_path = _first_frame_of_video(vid)
            print(f"[POINT] click target for video {vid}: {frame_path}")
            resolved[vid] = get_point_xy_interactive(str(frame_path))
            continue
        raise ValueError("strategy=point_first requires --point, --point_map, or --interactive_point")

    return resolved


def generate_skeletons(
    video_ids: List[str],
    include_hands: bool,
    overwrite: bool,
    strategy: str,
    fixed_index: Optional[int],
    points_by_video: Dict[str, Tuple[float, float]],
) -> None:
    from generate_skeleton_sequences import Body, Hand, process_segment

    body_estimation = Body(str(ROOT / "model" / "body_pose_model.pth"))
    hand_estimation = Hand(str(ROOT / "model" / "hand_pose_model.pth"))

    for vid in video_ids:
        vdir = SEGMENTS_DIR / vid
        if not vdir.exists():
            continue
        point_xy = points_by_video.get(vid)

        seg_dirs = sorted([p for p in vdir.iterdir() if p.is_dir()], key=lambda p: p.name)
        for seg_dir in seg_dirs:
            out_json = seg_dir / "skeleton_sequence.json"
            if out_json.exists() and not overwrite:
                continue

            process_segment(
                seg_dir=seg_dir,
                body_estimation=body_estimation,
                hand_estimation=hand_estimation,
                strategy=strategy,
                fixed_index=fixed_index,
                point_xy=point_xy,
                include_hands=include_hands,
            )
            print(f"[OK] skeleton: {out_json}")


def refresh_dataset_index(output: Path, summary: Path, include_missing: bool) -> Dict:
    bda.ensure_annotations_dir()
    bda.ensure_label_maps()
    samples, missing_vids, missing_files = bda.collect_samples()

    bda.write_json(str(output), samples)
    payload = {"summary": bda.summarize(samples)}
    if include_missing:
        payload["missing_video_ids_in_map"] = sorted(missing_vids)
        payload["missing_skeleton_files"] = sorted(missing_files)
    bda.write_json(str(summary), payload)

    return {
        "samples": len(samples),
        "missing_video_ids": len(missing_vids),
        "missing_skeleton_files": len(missing_files),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot Datatemp -> videos/hit_docs -> segments -> skeleton -> dataset pipeline")
    parser.add_argument("--datatemp_root", type=str, default=str(DATATEMP_DEFAULT), help="Path to Datatemp root")
    parser.add_argument("--dry_run", action="store_true", help="Only plan ingest, no file writes")
    parser.add_argument("--skip_extract", action="store_true")
    parser.add_argument("--skip_skeleton", action="store_true")
    parser.add_argument("--skip_dataset", action="store_true")

    parser.add_argument("--pre_frames", type=int, default=5, help="Frames before hit (default 5)")
    parser.add_argument("--post_frames", type=int, default=4, help="Frames after hit (default 4)")

    parser.add_argument("--strategy", type=str, default="point_first", choices=["largest_first", "center_first", "fixed_index", "point_first"])
    parser.add_argument("--fixed_index", type=int, default=None)
    parser.add_argument("--point", type=float, nargs=2, default=None)
    parser.add_argument("--point_map", type=str, default=None)
    parser.add_argument("--interactive_point", action="store_true", help="Pick one point per new video from first frame")

    parser.add_argument("--include_hands", action="store_true")
    parser.add_argument("--overwrite_skeleton", action="store_true")

    parser.add_argument("--output_dataset", type=str, default=str(ANNOTATIONS_DIR / "dataset.json"))
    parser.add_argument("--output_summary", type=str, default=str(ANNOTATIONS_DIR / "dataset_summary.json"))
    parser.add_argument("--include_missing", action="store_true")
    parser.add_argument("--plan_name", type=str, default="datatemp_pipeline_plan.json")
    args = parser.parse_args()

    datatemp_root = Path(args.datatemp_root)
    if not datatemp_root.exists():
        raise FileNotFoundError(f"datatemp_root not found: {datatemp_root}")

    created_ids, ingest_rows, missing_hits = ingest_datatemp_assets(
        datatemp_root=datatemp_root,
        dry_run=args.dry_run,
    )

    plan_payload = {
        "datatemp_root": str(datatemp_root),
        "created_video_ids": created_ids,
        "missing_hits_video_ids": missing_hits,
        "ingest_rows": [row.__dict__ for row in ingest_rows],
        "pre_frames": args.pre_frames,
        "post_frames": args.post_frames,
        "strategy": args.strategy,
    }
    write_json(ANNOTATIONS_DIR / args.plan_name, plan_payload)

    print(f"[INGEST] created ids: {created_ids}")
    if missing_hits:
        print(f"[WARN] videos missing hits (skipped for extraction): {missing_hits}")

    if args.dry_run:
        return

    extracted_ids = created_ids
    if not args.skip_extract:
        extracted_ids = extract_segments(
            video_ids=created_ids,
            pre_frames=args.pre_frames,
            post_frames=args.post_frames,
        )

    if not args.skip_skeleton and extracted_ids:
        point = tuple(args.point) if args.point is not None else None
        point_map_path = Path(args.point_map) if args.point_map else None
        points_by_video = _resolve_points_for_videos(
            video_ids=extracted_ids,
            strategy=args.strategy,
            point=point,
            point_map_path=point_map_path,
            interactive_point=args.interactive_point,
        )
        generate_skeletons(
            video_ids=extracted_ids,
            include_hands=args.include_hands,
            overwrite=args.overwrite_skeleton,
            strategy=args.strategy,
            fixed_index=args.fixed_index,
            points_by_video=points_by_video,
        )

        if points_by_video:
            points_out = ANNOTATIONS_DIR / "datatemp_points_used.json"
            write_json(points_out, {k: [v[0], v[1]] for k, v in sorted(points_by_video.items())})
            print(f"[POINT] saved used points: {points_out}")

    if not args.skip_dataset:
        stats = refresh_dataset_index(
            output=Path(args.output_dataset),
            summary=Path(args.output_summary),
            include_missing=args.include_missing,
        )
        print(f"[DATASET] refreshed: {stats}")


if __name__ == "__main__":
    main()

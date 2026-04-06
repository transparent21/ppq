#!/usr/bin/env python3

import argparse
import json
import zipfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "ppq_tcn_dataset"
ANNOTATIONS_DIR = DATASET_DIR / "annotations"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def to_workspace_rel(path: Path) -> Path:
    return path.relative_to(ROOT)


def collect_files(
    dataset_json_name: str,
    summary_json_name: str,
    points_json_name: str,
    plan_json_name: str,
    include_plan: bool,
) -> Dict[str, object]:
    dataset_json = ANNOTATIONS_DIR / dataset_json_name
    summary_json = ANNOTATIONS_DIR / summary_json_name
    points_json = ANNOTATIONS_DIR / points_json_name
    plan_json = ANNOTATIONS_DIR / plan_json_name
    label_map_json = ANNOTATIONS_DIR / "label_map.json"

    if not dataset_json.exists():
        raise FileNotFoundError(f"Validation dataset file not found: {dataset_json}")

    dataset_items = load_json(dataset_json)
    if not isinstance(dataset_items, list):
        raise ValueError(f"Expected list in {dataset_json}")

    video_ids = sorted({str(x.get("video_id")) for x in dataset_items if x.get("video_id") is not None})
    skeleton_paths: List[Path] = []

    for row in dataset_items:
        skel_rel = row.get("skeleton_path")
        if not skel_rel:
            continue
        skel_abs = ROOT / Path(skel_rel)
        if skel_abs.exists():
            skeleton_paths.append(skel_abs)

    # Build a compact map only for validation IDs.
    full_segment_label_map = load_json(ANNOTATIONS_DIR / "segment_label_map.json")
    val_segment_label_map = {k: v for k, v in full_segment_label_map.items() if k in set(video_ids)}
    val_segment_label_map_path = ANNOTATIONS_DIR / "segment_label_map_val_20260306.json"
    write_json(val_segment_label_map_path, val_segment_label_map)

    required_annotation_files = [
        dataset_json,
        summary_json,
        points_json,
        label_map_json,
        val_segment_label_map_path,
    ]

    if include_plan:
        required_annotation_files.append(plan_json)

    existing_annotation_files = [p for p in required_annotation_files if p.exists()]

    missing_skeleton_count = 0
    expected_skeleton_count = len(dataset_items)
    if len(skeleton_paths) < expected_skeleton_count:
        missing_skeleton_count = expected_skeleton_count - len(skeleton_paths)

    return {
        "annotation_files": existing_annotation_files,
        "skeleton_files": sorted(set(skeleton_paths)),
        "video_ids": video_ids,
        "expected_skeleton_count": expected_skeleton_count,
        "missing_skeleton_count": missing_skeleton_count,
    }


def build_zip(dest_zip: Path, files_to_pack: List[Path], dry_run: bool = False) -> None:
    if dry_run:
        print(f"[DRY-RUN] Would write zip: {dest_zip}")
        print(f"[DRY-RUN] Files to include: {len(files_to_pack)}")
        return

    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for abs_path in files_to_pack:
            arcname = to_workspace_rel(abs_path).as_posix()
            zf.write(abs_path, arcname)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package validation dataset artifacts (annotations + referenced skeleton_sequence.json files)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset_val_20260306.json",
        help="Validation dataset JSON file name under annotations/",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default="dataset_val_20260306_summary.json",
        help="Validation summary JSON file name under annotations/",
    )
    parser.add_argument(
        "--points",
        type=str,
        default="validation_20260306_points_used.json",
        help="Point selections JSON file name under annotations/",
    )
    parser.add_argument(
        "--plan",
        type=str,
        default="validation_20260306_plan.json",
        help="Plan JSON file name under annotations/",
    )
    parser.add_argument(
        "--include-plan",
        action="store_true",
        help="Include plan JSON in zip",
    )
    parser.add_argument(
        "--dest",
        type=str,
        default=str(ROOT / "ppq_tcn_dataset_validation_20260306.zip"),
        help="Destination zip path",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only report counts")
    args = parser.parse_args()

    collected = collect_files(
        dataset_json_name=args.dataset,
        summary_json_name=args.summary,
        points_json_name=args.points,
        plan_json_name=args.plan,
        include_plan=args.include_plan,
    )

    annotation_files = collected["annotation_files"]
    skeleton_files = collected["skeleton_files"]
    expected_skeleton_count = int(collected["expected_skeleton_count"])
    missing_skeleton_count = int(collected["missing_skeleton_count"])

    all_files = annotation_files + skeleton_files
    build_zip(Path(args.dest), all_files, dry_run=args.dry_run)

    print(f"Validation annotations: {len(annotation_files)} files")
    print(f"Skeleton files: {len(skeleton_files)}")
    print(f"Expected skeleton files: {expected_skeleton_count}")
    print(f"Missing skeleton files: {missing_skeleton_count}")

    if args.dry_run:
        print(f"[DRY-RUN] Include total files: {len(all_files)}")
    else:
        size_mb = Path(args.dest).stat().st_size / (1024 * 1024)
        print(f"Created: {args.dest}")
        print(f"Total files: {len(all_files)}")
        print(f"Zip size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()

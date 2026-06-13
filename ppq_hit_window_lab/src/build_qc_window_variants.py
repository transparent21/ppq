#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

SRC_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
for path in (SRC_DIR, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common import label_hist, label_name_map, load_json, now_iso, rel_to_project, resolve_project_path, video_counts, write_json, write_text

VARIANTS = [
    {
        "name": "qc_hit600ms_t40",
        "pre_ms": 300,
        "post_ms": 300,
        "target_len": 40,
        "mode": "central_600ms_from_qc800",
        "description": "Central 600ms crop from the already QC-corrected 800ms/T48 skeleton sequence.",
    },
    {
        "name": "qc_hit800ms_t48",
        "pre_ms": 400,
        "post_ms": 400,
        "target_len": 48,
        "mode": "direct_qc800_copy",
        "description": "Direct copy of the final QC 800ms/T48 dataset.",
    },
    {
        "name": "qc_hit1000ms_t64",
        "pre_ms": 400,
        "post_ms": 400,
        "target_len": 64,
        "mode": "qc800_resampled_t64_control",
        "description": "T=64 control resampled from the same QC 800ms temporal extent; no +/-500ms cache extension.",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build QC-derived window variants without rerunning pose estimation")
    parser.add_argument(
        "--base_dataset",
        type=Path,
        default=Path("ppq_hit_window_lab/artifacts/hit800ms_t48_qc_final_drop088104_dataset.json"),
    )
    parser.add_argument("--output_root", type=Path, default=Path("ppq_hit_window_lab/artifacts/qc_window_datasets"))
    parser.add_argument("--windows_dir", type=Path, default=Path("ppq_hit_window_lab/data/skeleton_windows_qc"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--limit_samples", type=int, default=0)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def rel(path: Path) -> str:
    return rel_to_project(path)


def load_base_rows(path: Path, limit_samples: int) -> List[Dict]:
    rows = load_json(project_path(path))
    if not isinstance(rows, list):
        raise ValueError(f"Base dataset must be a list: {path}")
    if limit_samples > 0:
        rows = rows[:limit_samples]
    required = {"video_id", "segment_id", "skeleton_path", "label", "label_name", "hit_frame", "fps"}
    missing = [str(row.get("segment_id", "?")) for row in rows if not required.issubset(row)]
    if missing:
        raise ValueError(f"Base rows missing required fields, first={missing[:10]}")
    return rows


def frame_pos(frame: Dict, fallback: float) -> float:
    if "source_frame_pos" in frame:
        return float(frame["source_frame_pos"])
    if "source_frame_index" in frame:
        return float(frame["source_frame_index"])
    return float(fallback)


def interpolate_joint(a: Sequence[float], b: Sequence[float], weight: float) -> List[float]:
    ca = float(a[2]) if len(a) >= 3 else 0.0
    cb = float(b[2]) if len(b) >= 3 else 0.0
    if ca > 0 and cb > 0:
        return [
            float(a[0]) * (1.0 - weight) + float(b[0]) * weight,
            float(a[1]) * (1.0 - weight) + float(b[1]) * weight,
            ca * (1.0 - weight) + cb * weight,
        ]
    if ca > 0:
        return [float(a[0]), float(a[1]), ca]
    if cb > 0:
        return [float(b[0]), float(b[1]), cb]
    return [0.0, 0.0, 0.0]


def body_at(frames: Sequence[Dict], positions: Sequence[float], target: float) -> Tuple[List[List[float]], Dict]:
    if not frames:
        return [[0.0, 0.0, 0.0] for _ in range(18)], {"from": [], "weight": None}
    if target <= positions[0]:
        return copy.deepcopy(frames[0].get("body", [])), {"from": [int(round(positions[0]))], "weight": 0.0}
    if target >= positions[-1]:
        return copy.deepcopy(frames[-1].get("body", [])), {"from": [int(round(positions[-1]))], "weight": 0.0}
    hi = 1
    while hi < len(positions) and positions[hi] < target:
        hi += 1
    lo = max(0, hi - 1)
    if positions[hi] == positions[lo]:
        weight = 0.0
    else:
        weight = (target - positions[lo]) / (positions[hi] - positions[lo])
    lower = frames[lo].get("body", [])
    upper = frames[hi].get("body", [])
    joints = max(len(lower), len(upper), 18)
    body = []
    for idx in range(joints):
        a = lower[idx] if idx < len(lower) else [0.0, 0.0, 0.0]
        b = upper[idx] if idx < len(upper) else [0.0, 0.0, 0.0]
        body.append(interpolate_joint(a, b, float(weight)))
    return body[:18], {"from": [int(round(positions[lo])), int(round(positions[hi]))], "weight": round(float(weight), 6)}


def target_positions(hit_frame: int, fps: float, pre_ms: int, post_ms: int, target_len: int, min_pos: float, max_pos: float) -> List[float]:
    start = float(hit_frame) - fps * float(pre_ms) / 1000.0
    end = float(hit_frame) + fps * float(post_ms) / 1000.0
    if target_len == 1:
        raw = [(start + end) / 2.0]
    else:
        step = (end - start) / float(target_len - 1)
        raw = [start + step * i for i in range(target_len)]
    return [min(max(pos, min_pos), max_pos) for pos in raw]


def build_sequence(row: Dict, variant: Dict, windows_root: Path) -> Tuple[Dict, Dict]:
    source_path = resolve_project_path(str(row["skeleton_path"]))
    payload = load_json(source_path)
    frames = payload.get("frames", [])
    positions = [frame_pos(frame, idx) for idx, frame in enumerate(frames)]
    if len(frames) != len(positions) or not frames:
        raise ValueError(f"Invalid source skeleton frames: {source_path}")
    pairs = sorted(zip(positions, frames), key=lambda item: item[0])
    positions = [item[0] for item in pairs]
    frames = [item[1] for item in pairs]

    out_positions = target_positions(
        hit_frame=int(row["hit_frame"]),
        fps=float(row["fps"]),
        pre_ms=int(variant["pre_ms"]),
        post_ms=int(variant["post_ms"]),
        target_len=int(variant["target_len"]),
        min_pos=positions[0],
        max_pos=positions[-1],
    )
    out_frames = []
    for idx, pos in enumerate(out_positions):
        body, interp = body_at(frames, positions, pos)
        nearest = int(round(pos))
        out_frames.append(
            {
                "filename": f"resample_{idx:03d}_frame_{nearest:06d}.png",
                "source_frame_pos": round(float(pos), 6),
                "source_frame_index": nearest,
                "interpolation": interp,
                "body": body,
            }
        )

    video_id = str(row["video_id"]).zfill(3)
    segment_id = str(row["segment_id"])
    out_path = windows_root / str(variant["name"]) / video_id / segment_id / "skeleton_sequence.json"
    out_payload = {
        "segment_id": segment_id,
        "video_id": video_id,
        "strategy": variant["mode"],
        "source_qc_skeleton": rel(source_path),
        "source_video": row.get("source_video", ""),
        "hit_frame": int(row["hit_frame"]),
        "fps": float(row["fps"]),
        "pre_ms": int(variant["pre_ms"]),
        "post_ms": int(variant["post_ms"]),
        "target_len": int(variant["target_len"]),
        "quality_flags": list(row.get("quality_flags", [])),
        "frames": out_frames,
    }
    write_json(out_path, out_payload)
    dataset_row = dict(row)
    dataset_row.update(
        {
            "video_id": video_id,
            "skeleton_path": rel(out_path),
            "pre_ms": int(variant["pre_ms"]),
            "post_ms": int(variant["post_ms"]),
            "target_len": int(variant["target_len"]),
            "qc_variant_mode": variant["mode"],
            "qc_source_skeleton_path": str(row["skeleton_path"]),
        }
    )
    return dataset_row, {"segment_id": segment_id, "source": str(source_path), "output": str(out_path), "frames": len(out_frames)}


def summarize(name: str, rows: Sequence[Dict], variant: Dict) -> Dict:
    return {
        "name": name,
        "generated_at": now_iso(),
        "description": variant["description"],
        "mode": variant["mode"],
        "total_samples": len(rows),
        "video_count": len({str(row["video_id"]).zfill(3) for row in rows}),
        "label_names": label_name_map(rows),
        "label_counts": label_hist(rows),
        "video_counts": video_counts(rows),
        "quality_flag_counts": dict(Counter(flag for row in rows for flag in row.get("quality_flags", []))),
        "target_len": int(variant["target_len"]),
        "pre_ms": int(variant["pre_ms"]),
        "post_ms": int(variant["post_ms"]),
    }


def build_fixed_val_plan(dataset_path: Path, out_path: Path, seed: int, val_ratio: float) -> Dict:
    from ppq_tcn_dataset.data_loaders.skeleton_action_dataset import _load_annotations, split_samples_stratified_group

    samples = _load_annotations([dataset_path], deduplicate=True)
    train, val, val_ids = split_samples_stratified_group(samples, val_ratio=val_ratio, seed=seed, group_key="video_id")
    plan = {
        "name": "qc_fixed_val_video_ids_seed42",
        "description": "Fixed validation videos generated from the final QC 800ms/T48 dataset with stratified_group seed=42.",
        "source_dataset": rel(dataset_path),
        "split_method": "fixed_videos",
        "seed": seed,
        "val_ratio": val_ratio,
        "train_size": len(train),
        "val_size": len(val),
        "video_ids": val_ids,
    }
    write_json(out_path, plan)
    return plan


def build_variant(base_rows: Sequence[Dict], variant: Dict, output_root: Path, windows_root: Path, dry_run: bool) -> Dict:
    name = str(variant["name"])
    dataset_path = output_root / f"{name}_dataset.json"
    report_path = output_root / f"{name}_build_report.json"
    summary_path = output_root / f"{name}_summary.json"
    if dry_run:
        return {"name": name, "samples": len(base_rows), "target_len": int(variant["target_len"]), "dry_run": True}

    if variant["mode"] == "direct_qc800_copy":
        rows = [dict(row, qc_variant_mode=variant["mode"]) for row in base_rows]
        reports: List[Dict] = []
    else:
        rows = []
        reports = []
        for row in base_rows:
            dataset_row, report = build_sequence(row, variant, windows_root)
            rows.append(dataset_row)
            reports.append(report)

    summary = summarize(name, rows, variant)
    report_payload = {
        "name": name,
        "generated_at": now_iso(),
        "description": variant["description"],
        "mode": variant["mode"],
        "source": "final QC 800ms/T48 skeleton dataset",
        "samples": len(rows),
        "rows": reports[:20],
        "report_rows_truncated": max(0, len(reports) - 20),
        "summary": summary,
    }
    write_json(dataset_path, rows)
    write_json(summary_path, summary)
    write_json(report_path, report_payload)
    return {"name": name, "dataset": rel(dataset_path), "samples": len(rows), "videos": summary["video_count"], "target_len": summary["target_len"], "mode": variant["mode"]}


def build_markdown(results: Sequence[Dict], fixed_plan: Dict) -> str:
    lines = [
        "# QC Window Dataset Build Report",
        "",
        f"- Generated at: {now_iso()}",
        "- Pose estimation was not rerun; variants are built from existing QC-corrected skeleton sequences.",
        f"- Fixed-val videos: {', '.join(fixed_plan.get('video_ids', []))}",
        "",
        "| dataset | mode | samples | videos | target_len |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in results:
        lines.append(f"| {row['name']} | {row.get('mode', '')} | {row['samples']} | {row.get('videos', '')} | {row.get('target_len', '')} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    base_rows = load_base_rows(args.base_dataset, args.limit_samples)
    output_root = project_path(args.output_root)
    windows_root = project_path(args.windows_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    results = [build_variant(base_rows, variant, output_root, windows_root, args.dry_run) for variant in VARIANTS]
    fixed_plan = {}
    if not args.dry_run:
        fixed_plan = build_fixed_val_plan(
            dataset_path=output_root / "qc_hit800ms_t48_dataset.json",
            out_path=output_root / "qc_fixed_val_video_ids_seed42.json",
            seed=args.seed,
            val_ratio=args.val_ratio,
        )
        write_text(output_root / "qc_window_dataset_build_report.md", build_markdown(results, fixed_plan))
    payload = {"output_root": rel(output_root), "results": results, "fixed_val_plan": fixed_plan}
    write_json(output_root / "qc_window_dataset_build_report.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

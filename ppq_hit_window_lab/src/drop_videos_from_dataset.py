#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Sequence

from common import label_hist, label_name_map, load_json, resolve_project_path, write_json, write_text
from qc_sliding_window import now_iso


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Create a derived dataset with selected videos removed")
    parser.add_argument("--input", type=Path, default=Path("ppq_hit_window_lab/artifacts/hit800ms_t48_qc_final_dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("ppq_hit_window_lab/artifacts/hit800ms_t48_qc_final_drop088104_dataset.json"))
    parser.add_argument("--drop_video_ids", nargs="+", default=["088", "104"])
    return parser.parse_args()


def video_id(row: Dict) -> str:
    return str(row["video_id"]).zfill(3)


def validate(rows: Sequence[Dict]) -> Dict:
    missing = []
    bad_shape = []
    for row in rows:
        path = resolve_project_path(str(row["skeleton_path"]))
        if not path.exists():
            missing.append(str(row["segment_id"]))
            continue
        payload = load_json(path)
        frames = payload.get("frames", [])
        if len(frames) != 48:
            bad_shape.append({"segment_id": row["segment_id"], "frames": len(frames)})
            continue
        for idx, frame in enumerate(frames):
            body = frame.get("body", [])
            if len(body) != 18 or any(len(point) < 3 for point in body):
                bad_shape.append({"segment_id": row["segment_id"], "frame": idx})
                break
    return {"missing_skeleton_files": missing, "bad_shape": bad_shape}


def markdown(report: Dict) -> str:
    return "\n".join(
        [
            "# Drop Videos Dataset Report",
            "",
            f"- Generated at: {report['generated_at']}",
            f"- Input samples: {report['input_samples']}",
            f"- Output samples: {report['output_samples']}",
            f"- Dropped samples: {report['dropped_samples']}",
            f"- Dropped videos: {', '.join(report['drop_video_ids'])}",
            f"- Missing skeleton files: {len(report['validation']['missing_skeleton_files'])}",
            f"- Bad shape rows: {len(report['validation']['bad_shape'])}",
            "",
            "## Dropped By Video",
            "",
            json.dumps(report["dropped_by_video"], ensure_ascii=False, indent=2),
            "",
            "## Label Counts",
            "",
            json.dumps(report["label_counts"], ensure_ascii=False, indent=2),
        ]
    ) + "\n"


def main() -> None:
    args = parse_args()
    rows = load_json(args.input)
    drop = {str(video_id).zfill(3) for video_id in args.drop_video_ids}
    kept = [row for row in rows if video_id(row) not in drop]
    dropped = [row for row in rows if video_id(row) in drop]
    validation = validate(kept)
    summary = {
        "name": args.output.stem,
        "generated_at": now_iso(),
        "input_dataset": str(args.input),
        "output_dataset": str(args.output),
        "drop_video_ids": sorted(drop),
        "input_samples": len(rows),
        "output_samples": len(kept),
        "dropped_samples": len(dropped),
        "dropped_by_video": dict(Counter(video_id(row) for row in dropped)),
        "video_count": len({video_id(row) for row in kept}),
        "video_counts": dict(Counter(video_id(row) for row in kept)),
        "label_names": label_name_map(kept),
        "label_counts": label_hist(kept),
        "validation": validation,
    }
    write_json(args.output, kept)
    write_json(args.output.with_name(args.output.stem + "_summary.json"), summary)
    write_text(args.output.with_name(args.output.stem + "_report.md"), markdown(summary))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

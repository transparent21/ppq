from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List


KEEP_LABEL_NAMES = [
    "backhand-block",
    "backhand-flick",
    "backhand-topspin",
    "forehand-drive",
    "forehand-flick",
    "forehand-lob",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build the official 6-class QC 600ms/T40 dataset")
    parser.add_argument("--input", required=True, help="Input QC hit-window dataset JSON")
    parser.add_argument("--output", required=True, help="Output 6-class dataset JSON")
    return parser.parse_args()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    rows = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise TypeError(f"Expected list dataset at {input_path}, got {type(rows).__name__}")

    name_to_new_label: Dict[str, int] = {name: idx for idx, name in enumerate(KEEP_LABEL_NAMES)}
    out: List[Dict] = []
    dropped = Counter()
    for row in rows:
        label_name = str(row.get("label_name", ""))
        if label_name not in name_to_new_label:
            dropped[label_name] += 1
            continue
        item = dict(row)
        item["source_label"] = row.get("label")
        item["source_label_name"] = label_name
        item["label"] = name_to_new_label[label_name]
        item["label_name"] = label_name
        item["class_protocol"] = "qc_6class_upper_body_600ms_t40"
        out.append(item)

    labels = [int(row["label"]) for row in out]
    expected = set(range(len(KEEP_LABEL_NAMES)))
    actual = set(labels)
    if actual != expected:
        raise ValueError(f"Expected contiguous labels {sorted(expected)}, got {sorted(actual)}")

    write_json(output_path, out)
    summary = {
        "name": output_path.stem,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_dataset": str(input_path),
        "total_samples": len(out),
        "source_samples": len(rows),
        "dropped_samples": sum(dropped.values()),
        "dropped_label_counts": dict(sorted(dropped.items())),
        "label_names": {str(idx): name for idx, name in enumerate(KEEP_LABEL_NAMES)},
        "label_counts": {str(idx): int(labels.count(idx)) for idx in range(len(KEEP_LABEL_NAMES))},
        "video_count": len({str(row.get("video_id", "")) for row in out}),
        "target_len": 40,
        "window": "600ms/T40",
        "joint_set_for_training": "upper_hips",
    }
    write_json(output_path.with_name(f"{output_path.stem}_summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

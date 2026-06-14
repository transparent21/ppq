#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import statistics
from pathlib import Path
from typing import Dict, Iterable, List


ROOT = Path(__file__).resolve().parents[2]
MODEL_DISPLAY = {
    "tcn": "TCN",
    "stgcn": "ST-GCN",
    "mstgcn": "MST-GCN",
    "tskel_mamba": "TSkel-Mamba",
    "tt_pamamba_v3": "TT-PAMamba",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Summarize six-class random split supplement experiments")
    parser.add_argument("--runs_root", default="runs")
    parser.add_argument("--pattern", default="qc_6class_random_supplement_*")
    parser.add_argument("--include_existing", nargs="*", default=[])
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def discover_runs(runs_root: Path, pattern: str, include_existing: Iterable[str]) -> List[Path]:
    runs: List[Path] = []
    for suite in glob.glob(str(runs_root / pattern)):
        suite_path = Path(suite)
        if not suite_path.is_dir():
            continue
        for child in suite_path.iterdir():
            if child.is_dir() and (child / "history.json").exists():
                runs.append(child)
    for item in include_existing:
        path = Path(item)
        if not path.is_absolute():
            path = ROOT / path
        if path.is_dir() and (path / "history.json").exists():
            runs.append(path)
    unique: List[Path] = []
    seen = set()
    for run in runs:
        key = str(run.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(run)
    return sorted(unique, key=lambda p: str(p))


def best_row(history: List[Dict]) -> Dict:
    if not history:
        return {}
    return max(history, key=lambda row: float(row.get("val", {}).get("macro_f1", -1.0)))


def group_overlap_count(dataset_meta: Dict) -> int:
    split = dataset_meta.get("split", {})
    overlap = split.get("group_overlap", [])
    if overlap is None:
        return 0
    if isinstance(overlap, int):
        return overlap
    return len(overlap)


def summarize_run(run_dir: Path) -> Dict:
    history = load_json(run_dir / "history.json", [])
    meta = load_json(run_dir / "experiment_meta.json", {})
    dataset_meta = load_json(run_dir / "dataset_meta.json", {})
    row = best_row(history)
    val = row.get("val", {}) if row else {}
    model = meta.get("model", "unknown")
    display = meta.get("model_display") or MODEL_DISPLAY.get(model, model)
    return {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "model": model,
        "model_display": display,
        "seed": meta.get("seed", ""),
        "best_epoch": row.get("epoch", ""),
        "accuracy": val.get("accuracy", ""),
        "macro_f1": val.get("macro_f1", ""),
        "loss": val.get("loss", ""),
        "epochs_recorded": len(history),
        "dataset": meta.get("dataset", ""),
        "seq_len": meta.get("seq_len", dataset_meta.get("seq_len", "")),
        "joint_set": meta.get("joint_set", dataset_meta.get("joint_set", "")),
        "split_method": meta.get("split_method", dataset_meta.get("split", {}).get("split_method", "")),
        "group_key": meta.get("group_key", ""),
        "val_ratio": meta.get("val_ratio", ""),
        "train_size": dataset_meta.get("train_size", ""),
        "val_size": dataset_meta.get("val_size", ""),
        "group_overlap_count": group_overlap_count(dataset_meta),
    }


def fmt(value) -> str:
    if value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def md_table(headers: List[str], rows: List[List]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(x) for x in row) + " |")
    return "\n".join(lines)


def model_sort_key(name: str) -> int:
    order = {
        "TT-PAMamba": 0,
        "TCN": 1,
        "TSkel-Mamba": 2,
        "ST-GCN": 3,
        "MST-GCN": 4,
    }
    return order.get(name, 99)


def mean_std(rows: List[Dict]) -> List[Dict]:
    by_model: Dict[str, List[Dict]] = {}
    for row in rows:
        if not isinstance(row.get("macro_f1"), float):
            continue
        by_model.setdefault(row["model_display"], []).append(row)

    summary: List[Dict] = []
    for display, items in by_model.items():
        acc = [float(x["accuracy"]) for x in items if isinstance(x.get("accuracy"), float)]
        f1 = [float(x["macro_f1"]) for x in items if isinstance(x.get("macro_f1"), float)]
        best = max(items, key=lambda x: float(x["macro_f1"]))
        summary.append(
            {
                "model_display": display,
                "n": len(items),
                "accuracy_mean": statistics.mean(acc) if acc else "",
                "accuracy_std": statistics.pstdev(acc) if len(acc) > 1 else 0.0,
                "macro_f1_mean": statistics.mean(f1) if f1 else "",
                "macro_f1_std": statistics.pstdev(f1) if len(f1) > 1 else 0.0,
                "best_seed": best.get("seed", ""),
                "best_macro_f1": best.get("macro_f1", ""),
            }
        )
    return sorted(summary, key=lambda x: (model_sort_key(x["model_display"]), x["model_display"]))


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> int:
    args = parse_args()
    runs_root = (ROOT / args.runs_root).resolve()
    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = discover_runs(runs_root, args.pattern, args.include_existing)
    rows = [summarize_run(path) for path in run_dirs]
    rows = sorted(rows, key=lambda r: (model_sort_key(r.get("model_display", "")), r.get("model_display", ""), r.get("seed", "")))
    aggregate = mean_std(rows)

    with open(output_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump({"runs": rows, "mean_std": aggregate}, f, ensure_ascii=False, indent=2)

    per_seed_fields = [
        "model_display",
        "model",
        "seed",
        "run",
        "best_epoch",
        "accuracy",
        "macro_f1",
        "train_size",
        "val_size",
        "group_overlap_count",
        "run_dir",
    ]
    write_csv(output_dir / "per_seed_results.csv", rows, per_seed_fields)

    main_rows = [
        [
            row["model_display"],
            row["seed"],
            row["best_epoch"],
            row["accuracy"],
            row["macro_f1"],
            row["train_size"],
            row["val_size"],
            row["group_overlap_count"],
        ]
        for row in rows
    ]
    (output_dir / "random_split_main_table.md").write_text(
        "# 随机视频级划分逐 seed 结果\n\n"
        + md_table(
            ["模型", "Seed", "Best Epoch", "Accuracy", "Macro-F1", "Train", "Val", "Group Overlap"],
            main_rows,
        )
        + "\n",
        encoding="utf-8",
    )

    mean_rows = [
        [
            row["model_display"],
            row["n"],
            row["accuracy_mean"],
            row["accuracy_std"],
            row["macro_f1_mean"],
            row["macro_f1_std"],
            row["best_seed"],
            row["best_macro_f1"],
        ]
        for row in aggregate
    ]
    (output_dir / "random_split_mean_std.md").write_text(
        "# 随机视频级划分均值与方差\n\n"
        "该表按视频级分层随机划分的不同 seed 聚合，划分中以 `video_id` 作为 group key。\n\n"
        + md_table(
            ["模型", "Runs", "Accuracy Mean", "Accuracy Std", "Macro-F1 Mean", "Macro-F1 Std", "Best Seed", "Best Macro-F1"],
            mean_rows,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Summarized {len(rows)} runs into {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

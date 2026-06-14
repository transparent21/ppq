#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Dict, Iterable, List


ROOT = Path(__file__).resolve().parents[2]
LABEL_NAMES = {
    0: "backhand-block",
    1: "backhand-flick",
    2: "backhand-topspin",
    3: "forehand-drive",
    4: "forehand-flick",
    5: "forehand-lob",
    6: "forehand-topspin",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Summarize hit-window experiment runs")
    parser.add_argument("--runs_root", default="runs")
    parser.add_argument("--pattern", default="hit_window_suite_*")
    parser.add_argument("--include_existing", nargs="*", default=[])
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def discover_runs(runs_root: Path, pattern: str, include_existing: Iterable[str]) -> List[Path]:
    runs = []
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
        if path.exists() and (path / "history.json").exists():
            runs.append(path)
    unique = []
    seen = set()
    for path in runs:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return sorted(unique, key=lambda p: str(p))


def infer_meta(run_dir: Path, checkpoint_args: Dict) -> Dict:
    name = run_dir.name
    model = checkpoint_args.get("model", "unknown")
    dataset = "unknown"
    annotation_files = checkpoint_args.get("annotation_files") or []
    if annotation_files:
        dataset = annotation_files[0]
    return {
        "name": name,
        "group": "existing",
        "description": name,
        "dataset": dataset,
        "seq_len": checkpoint_args.get("seq_len", "unknown"),
        "model": model,
        "model_kwargs": checkpoint_args.get("model_kwargs", {}),
        "split_method": checkpoint_args.get("split_method", "unknown"),
        "group_key": checkpoint_args.get("group_key", "unknown"),
        "n_splits": checkpoint_args.get("n_splits", ""),
        "fold_index": checkpoint_args.get("fold_index", ""),
        "seed": checkpoint_args.get("seed", ""),
        "joint_set": checkpoint_args.get("joint_set", "all"),
    }


def checkpoint_args(run_dir: Path) -> Dict:
    best = run_dir / "best.pt"
    if not best.exists():
        return {}
    try:
        import torch

        try:
            ckpt = torch.load(best, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(best, map_location="cpu")
        return ckpt.get("args", {})
    except Exception:
        return {}


def best_row(history: List[Dict]) -> Dict:
    if not history:
        return {}
    return max(history, key=lambda row: float(row.get("val", {}).get("macro_f1", -1.0)))


def summarize_run(run_dir: Path) -> Dict:
    history = load_json(run_dir / "history.json", [])
    ckpt_args = checkpoint_args(run_dir)
    meta = load_json(run_dir / "experiment_meta.json", infer_meta(run_dir, ckpt_args))
    dataset_meta = load_json(run_dir / "dataset_meta.json", {})
    row = best_row(history)
    val = row.get("val", {}) if row else {}
    split = dataset_meta.get("split", {})
    group_overlap = split.get("group_overlap", [])
    if group_overlap is None:
        group_overlap = []
    return {
        "name": meta.get("name", run_dir.name),
        "group": meta.get("group", "unknown"),
        "description": meta.get("description", ""),
        "run_dir": str(run_dir),
        "dataset": meta.get("dataset", "unknown"),
        "seq_len": meta.get("seq_len", ""),
        "model": meta.get("model", "unknown"),
        "model_kwargs": meta.get("model_kwargs", {}),
        "joint_set": meta.get("joint_set", dataset_meta.get("joint_set", "all")),
        "split_method": meta.get("split_method", split.get("split_method", "")),
        "n_splits": meta.get("n_splits", ""),
        "fold_index": meta.get("fold_index", ""),
        "seed": meta.get("seed", ""),
        "epochs_recorded": len(history),
        "best_epoch": row.get("epoch", ""),
        "accuracy": val.get("accuracy", ""),
        "macro_f1": val.get("macro_f1", ""),
        "loss": val.get("loss", ""),
        "per_class": val.get("per_class", []),
        "train_size": dataset_meta.get("train_size", ""),
        "val_size": dataset_meta.get("val_size", ""),
        "group_overlap_count": len(group_overlap),
    }


def fmt(value) -> str:
    if value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def table(headers: List[str], rows: List[List]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(x) for x in row) + " |")
    return "\n".join(lines)


def v3_ablation_rows(rows: List[Dict]) -> List[Dict]:
    order = {
        "qc600_6c_v3_default_noattn_fixed": 0,
        "qc600_6c_v3_no_motion_attention_fixed": 1,
        "qc600_6c_v3_full_fixed": 2,
        "qc600_6c_v3_raw_joint_token_fixed": 3,
        "qc600_6c_v3_no_dominant_arm_fixed": 4,
        "qc600_6c_v3_no_velocity_fixed": 5,
        "qc600_6c_v3_no_geometry_fixed": 6,
        "qc600_6c_v3_no_micro_motion_fixed": 7,
        "qc600_6c_v3_no_temporal_scan_fixed": 8,
        "qc600_6c_v3_no_part_branch_fixed": 9,
    }
    selected = [
        r
        for r in rows
        if r["group"] in {"qc_upper_body_v3_ablation_6class", "qc_upper_body_v3_default_noattn_6class"}
    ]
    return sorted(selected, key=lambda r: (order.get(r["name"], 99), r["name"]))


def resolved_v3_kwargs(row: Dict) -> Dict:
    kwargs = dict(row.get("model_kwargs", {}))
    legacy_attention_on = row.get("name") == "qc600_6c_v3_full_fixed"
    return {
        "tokenizer": kwargs.get("tokenizer", "strokelet"),
        "use_dominant_arm": kwargs.get("use_dominant_arm", True),
        "use_velocity_features": kwargs.get("use_velocity_features", True),
        "use_geometry_features": kwargs.get("use_geometry_features", True),
        "use_micro_motion_features": kwargs.get("use_micro_motion_features", True),
        "use_temporal_scan": kwargs.get("use_temporal_scan", True),
        "use_part_branch": kwargs.get("use_part_branch", True),
        "use_motion_attention": kwargs.get("use_motion_attention", True if legacy_attention_on else False),
    }


def v3_ablation_markdown(rows: List[Dict]) -> str:
    selected = v3_ablation_rows(rows)
    full = next((r for r in selected if r["name"] == "qc600_6c_v3_default_noattn_fixed"), None)
    if full is None:
        full = next((r for r in selected if r["name"] == "qc600_6c_v3_no_motion_attention_fixed"), None)
    full_f1 = full.get("macro_f1", "") if full else ""
    table_rows = []
    for row in selected:
        kwargs = resolved_v3_kwargs(row)
        macro_f1 = row.get("macro_f1", "")
        delta = ""
        if isinstance(macro_f1, float) and isinstance(full_f1, float):
            delta = macro_f1 - full_f1
        table_rows.append(
            [
                row["name"],
                kwargs["tokenizer"],
                kwargs["use_dominant_arm"],
                kwargs["use_velocity_features"],
                kwargs["use_geometry_features"],
                kwargs["use_micro_motion_features"],
                kwargs["use_temporal_scan"],
                kwargs["use_part_branch"],
                kwargs["use_motion_attention"],
                row["best_epoch"],
                row["accuracy"],
                row["macro_f1"],
                delta,
            ]
        )
    return "\n".join(
        [
            "# TT-PAMamba-v3 6-Class Ablation",
            "",
            table(
                [
                    "run",
                    "tokenizer",
                    "dominant_arm",
                    "velocity",
                    "geometry",
                    "micro_motion",
                    "temporal_scan",
                    "part_branch",
                    "motion_attention",
                    "best_epoch",
                    "accuracy",
                    "macro_f1",
                    "delta_vs_noattn",
                ],
                table_rows,
            ),
            "",
        ]
    )


def paper_tables(rows: List[Dict]) -> str:
    lines = ["# Hit-Window Experiment Tables", ""]
    main = [r for r in rows if r["group"] in {"main", "existing"}]
    lines += [
        "## Main Results",
        "",
        table(
            ["run", "dataset", "model", "split", "best_epoch", "accuracy", "macro_f1", "overlap"],
            [[r["name"], r["dataset"], r["model"], r["split_method"], r["best_epoch"], r["accuracy"], r["macro_f1"], r["group_overlap_count"]] for r in main],
        ),
        "",
    ]
    ablation = [r for r in rows if r["group"] == "ablation"]
    lines += [
        "## TT-PAMamba Ablation",
        "",
        table(
            ["run", "kinematic", "dominant_graph", "phase_mti", "part_mamba", "frequency", "fusion", "macro_f1"],
            [
                [
                    r["name"],
                    r["model_kwargs"].get("use_kinematic", ""),
                    r["model_kwargs"].get("use_dominant_graph", ""),
                    r["model_kwargs"].get("use_phase_mti", ""),
                    r["model_kwargs"].get("use_part_mamba", ""),
                    r["model_kwargs"].get("use_frequency", ""),
                    r["model_kwargs"].get("fusion", ""),
                    r["macro_f1"],
                ]
                for r in ablation
            ],
        ),
        "",
    ]
    data = [r for r in rows if r["group"] == "data"]
    lines += [
        "## Data Strategy",
        "",
        table(
            ["run", "dataset", "seq_len", "model", "macro_f1", "accuracy"],
            [[r["name"], r["dataset"], r["seq_len"], r["model"], r["macro_f1"], r["accuracy"]] for r in data],
        ),
        "",
    ]
    kfold = [r for r in rows if r["group"] == "kfold"]
    lines += [
        "## KFold",
        "",
        table(
            ["run", "model", "fold", "best_epoch", "accuracy", "macro_f1"],
            [[r["name"], r["model"], r["fold_index"], r["best_epoch"], r["accuracy"], r["macro_f1"]] for r in kfold],
        ),
        "",
    ]
    fair = [r for r in rows if r["group"] == "fair"]
    lines += [
        "## Fair Fixed-Val Comparisons",
        "",
        table(
            ["run", "dataset", "seq_len", "model", "best_epoch", "accuracy", "macro_f1"],
            [[r["name"], r["dataset"], r["seq_len"], r["model"], r["best_epoch"], r["accuracy"], r["macro_f1"]] for r in fair],
        ),
        "",
    ]
    ttv2 = [r for r in rows if r["group"] == "ttv2"]
    lines += [
        "## TT-PAMamba-v2",
        "",
        table(
            ["run", "dataset", "seq_len", "split", "fold", "best_epoch", "accuracy", "macro_f1"],
            [[r["name"], r["dataset"], r["seq_len"], r["split_method"], r["fold_index"], r["best_epoch"], r["accuracy"], r["macro_f1"]] for r in ttv2],
        ),
        "",
    ]
    qc600_main = [r for r in rows if r["group"] == "qc600_main"]
    lines += [
        "## QC 600ms Main Results",
        "",
        table(
            ["run", "dataset", "seq_len", "model", "best_epoch", "accuracy", "macro_f1", "overlap"],
            [[r["name"], r["dataset"], r["seq_len"], r["model"], r["best_epoch"], r["accuracy"], r["macro_f1"], r["group_overlap_count"]] for r in qc600_main],
        ),
        "",
    ]
    qc_window = [r for r in rows if r["group"] == "qc_window_compare"]
    lines += [
        "## QC Window Comparisons",
        "",
        table(
            ["run", "dataset", "seq_len", "model", "best_epoch", "accuracy", "macro_f1"],
            [[r["name"], r["dataset"], r["seq_len"], r["model"], r["best_epoch"], r["accuracy"], r["macro_f1"]] for r in qc_window],
        ),
        "",
    ]
    qc_kfold = [r for r in rows if r["group"] == "qc600_kfold"]
    lines += [
        "## QC 600ms KFold",
        "",
        table(
            ["run", "model", "fold", "best_epoch", "accuracy", "macro_f1"],
            [[r["name"], r["model"], r["fold_index"], r["best_epoch"], r["accuracy"], r["macro_f1"]] for r in qc_kfold],
        ),
        "",
    ]
    qc_ablation = [r for r in rows if r["group"] == "qc600_ablation"]
    lines += [
        "## QC 600ms TT-PAMamba-v2 Ablation",
        "",
        table(
            ["run", "kinematic", "dominant_graph", "phase_mti", "part_mamba", "frequency", "fusion", "macro_f1"],
            [
                [
                    r["name"],
                    r["model_kwargs"].get("use_kinematic", ""),
                    r["model_kwargs"].get("use_dominant_graph", ""),
                    r["model_kwargs"].get("use_phase_mti", ""),
                    r["model_kwargs"].get("use_part_mamba", ""),
                    r["model_kwargs"].get("use_frequency", ""),
                    r["model_kwargs"].get("fusion", ""),
                    r["macro_f1"],
                ]
                for r in qc_ablation
            ],
        ),
        "",
    ]
    qc_upper_main = [r for r in rows if r["group"] == "qc_upper_600_main"]
    lines += [
        "## Upper-Body QC 600ms Main Results",
        "",
        table(
            ["run", "joint_set", "dataset", "seq_len", "model", "best_epoch", "accuracy", "macro_f1", "overlap"],
            [[r["name"], r["joint_set"], r["dataset"], r["seq_len"], r["model"], r["best_epoch"], r["accuracy"], r["macro_f1"], r["group_overlap_count"]] for r in qc_upper_main],
        ),
        "",
    ]
    qc_upper_window = [r for r in rows if r["group"] == "qc_upper_window_compare"]
    lines += [
        "## Upper-Body QC Window Comparisons",
        "",
        table(
            ["run", "joint_set", "dataset", "seq_len", "model", "best_epoch", "accuracy", "macro_f1"],
            [[r["name"], r["joint_set"], r["dataset"], r["seq_len"], r["model"], r["best_epoch"], r["accuracy"], r["macro_f1"]] for r in qc_upper_window],
        ),
        "",
    ]
    qc_upper_kfold = [r for r in rows if r["group"] == "qc_upper_600_kfold"]
    lines += [
        "## Upper-Body QC 600ms KFold",
        "",
        table(
            ["run", "joint_set", "model", "fold", "best_epoch", "accuracy", "macro_f1"],
            [[r["name"], r["joint_set"], r["model"], r["fold_index"], r["best_epoch"], r["accuracy"], r["macro_f1"]] for r in qc_upper_kfold],
        ),
        "",
    ]
    qc_upper_ablation = [r for r in rows if r["group"] == "qc_upper_600_ablation"]
    lines += [
        "## Upper-Body QC 600ms TT-PAMamba-v2 Ablation",
        "",
        table(
            ["run", "joint_set", "kinematic", "dominant_graph", "phase_mti", "part_mamba", "frequency", "fusion", "macro_f1"],
            [
                [
                    r["name"],
                    r["joint_set"],
                    r["model_kwargs"].get("use_kinematic", ""),
                    r["model_kwargs"].get("use_dominant_graph", ""),
                    r["model_kwargs"].get("use_phase_mti", ""),
                    r["model_kwargs"].get("use_part_mamba", ""),
                    r["model_kwargs"].get("use_frequency", ""),
                    r["model_kwargs"].get("fusion", ""),
                    r["macro_f1"],
                ]
                for r in qc_upper_ablation
            ],
        ),
        "",
    ]
    qc_upper_v3 = v3_ablation_rows(rows)
    lines += [
        "## Upper-Body QC 600ms TT-PAMamba-v3 6-Class Ablation",
        "",
        v3_ablation_markdown(qc_upper_v3).replace("# TT-PAMamba-v3 6-Class Ablation\n\n", "").rstrip(),
        "",
    ]
    return "\n".join(lines)


def write_per_class(path: Path, rows: List[Dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "class_id", "class_name", "precision", "recall", "f1", "support"])
        for row in rows:
            for cls in row.get("per_class", []):
                class_id = int(cls.get("class_id", -1))
                writer.writerow(
                    [
                        row["name"],
                        class_id,
                        LABEL_NAMES.get(class_id, ""),
                        cls.get("precision", ""),
                        cls.get("recall", ""),
                        cls.get("f1", ""),
                        cls.get("support", ""),
                    ]
                )


def main() -> None:
    args = parse_args()
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = ROOT / runs_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(runs_root, args.pattern, args.include_existing)
    summaries = [summarize_run(run) for run in runs]
    with open(output_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    (output_dir / "paper_tables.md").write_text(paper_tables(summaries), encoding="utf-8")
    (output_dir / "v3_ablation_table.md").write_text(v3_ablation_markdown(summaries), encoding="utf-8")
    write_per_class(output_dir / "per_class_recall.csv", summaries)
    print(json.dumps({"runs": len(summaries), "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

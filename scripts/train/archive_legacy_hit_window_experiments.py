#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List

ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Archive legacy hit-window experiment metadata without moving runs")
    parser.add_argument("--runs_root", default="runs")
    parser.add_argument("--pattern", default="hit_window_suite_*")
    parser.add_argument("--include_existing", nargs="*", default=["runs/mstgcn_hit800ms_t48_stratified_group"])
    parser.add_argument("--output_dir", default="ppq_hit_window_lab/artifacts/legacy_experiment_archive_20260607")
    parser.add_argument("--reports_dir", default="ppq_hit_window_lab/artifacts/experiment_reports")
    return parser.parse_args()


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def discover_suites(runs_root: Path, pattern: str) -> List[Path]:
    return sorted(Path(path) for path in glob.glob(str(runs_root / pattern)) if Path(path).is_dir())


def discover_runs(suites: Iterable[Path], include_existing: Iterable[str]) -> List[Path]:
    runs: List[Path] = []
    for suite in suites:
        runs.extend(child for child in suite.iterdir() if child.is_dir())
    for item in include_existing:
        path = Path(item)
        if not path.is_absolute():
            path = ROOT / path
        if path.exists():
            runs.append(path)
    seen = set()
    out = []
    for run in runs:
        key = str(run.resolve())
        if key in seen:
            continue
        seen.add(key)
        out.append(run)
    return sorted(out, key=lambda path: str(path))


def best_metrics(history: List[Dict]) -> Dict:
    if not history:
        return {}
    best = max(history, key=lambda row: float(row.get("val", {}).get("macro_f1", -1.0)))
    val = best.get("val", {})
    return {
        "best_epoch": best.get("epoch"),
        "accuracy": val.get("accuracy"),
        "macro_f1": val.get("macro_f1"),
    }


def run_row(run: Path) -> Dict:
    history = load_json(run / "history.json", [])
    meta = load_json(run / "experiment_meta.json", {})
    dataset_meta = load_json(run / "dataset_meta.json", {})
    row = {
        "name": meta.get("name", run.name),
        "group": meta.get("group", ""),
        "run_dir": str(run),
        "dataset": meta.get("dataset", ""),
        "model": meta.get("model", ""),
        "seq_len": meta.get("seq_len", ""),
        "split_method": meta.get("split_method", dataset_meta.get("split", {}).get("split_method", "")),
        "epochs": len(history),
        "has_best": (run / "best.pt").exists(),
        "has_confusion_matrix": (run / "best_confusion_matrix.csv").exists(),
    }
    row.update(best_metrics(history))
    return row


def markdown(rows: List[Dict]) -> str:
    lines = [
        "# Legacy Hit-Window Experiment Archive",
        "",
        "This archive keeps references to old runs only. It does not move, delete, or rewrite run directories.",
        "",
        "| run | group | model | seq_len | split | epochs | accuracy | macro_f1 | path |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row.get('group', '')} | {row.get('model', '')} | {row.get('seq_len', '')} | "
            f"{row.get('split_method', '')} | {row.get('epochs', '')} | {fmt(row.get('accuracy'))} | "
            f"{fmt(row.get('macro_f1'))} | {row['run_dir']} |"
        )
    return "\n".join(lines) + "\n"


def fmt(value) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def copy_report_if_exists(src_dir: Path, dst_dir: Path, name: str) -> None:
    src = src_dir / name
    if src.exists():
        shutil.copy2(src, dst_dir / name)


def main() -> None:
    args = parse_args()
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = ROOT / runs_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = ROOT / reports_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    suites = discover_suites(runs_root, args.pattern)
    rows = [run_row(run) for run in discover_runs(suites, args.include_existing)]
    payload = {
        "runs_root": str(runs_root),
        "pattern": args.pattern,
        "suites": [str(suite) for suite in suites],
        "runs": rows,
    }
    with open(output_dir / "legacy_run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    (output_dir / "legacy_run_manifest.md").write_text(markdown(rows), encoding="utf-8")
    for name in ["experiment_summary.json", "paper_tables.md", "per_class_recall.csv", "experiment_audit.json", "experiment_audit.md"]:
        copy_report_if_exists(reports_dir, output_dir, name)
    print(json.dumps({"runs": len(rows), "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Audit hit-window experiment/data build state")
    parser.add_argument("--runs_root", default="runs")
    parser.add_argument("--pattern", default="hit_window_suite_*")
    parser.add_argument("--include_existing", nargs="*", default=["runs/mstgcn_hit800ms_t48_stratified_group"])
    parser.add_argument("--output_dir", default="ppq_hit_window_lab/artifacts/experiment_reports")
    parser.add_argument("--target_epochs", type=int, default=60)
    parser.add_argument("--stale_minutes", type=float, default=30.0)
    return parser.parse_args()


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_running(pid: Optional[int]) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", f"Get-Process -Id {pid} -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"],
            capture_output=True,
            text=True,
        )
        return str(pid) in result.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def read_pid(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None


def discover_runs(runs_root: Path, pattern: str, include_existing: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    for suite in glob.glob(str(runs_root / pattern)):
        suite_path = Path(suite)
        if suite_path.is_dir():
            paths.extend([p for p in suite_path.iterdir() if p.is_dir()])
    for item in include_existing:
        path = Path(item)
        if not path.is_absolute():
            path = ROOT / path
        if path.exists():
            paths.append(path)
    seen = set()
    out = []
    for path in paths:
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return sorted(out, key=lambda p: str(p))


def best_metrics(history: List[Dict]) -> Dict:
    if not history:
        return {}
    best = max(history, key=lambda row: float(row.get("val", {}).get("macro_f1", -1.0)))
    val = best.get("val", {})
    return {
        "best_epoch": best.get("epoch"),
        "best_accuracy": val.get("accuracy"),
        "best_macro_f1": val.get("macro_f1"),
    }


def tail(path: Path, lines: int = 8) -> List[str]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return text[-lines:]


def audit_run(run: Path, target_epochs: int, stale_minutes: float) -> Dict:
    history = load_json(run / "history.json", [])
    pid = read_pid(run / "train.pid")
    running = is_running(pid)
    best_pt = (run / "best.pt").exists()
    err_size = (run / "train.err.log").stat().st_size if (run / "train.err.log").exists() else 0
    last_update = max((p.stat().st_mtime for p in run.glob("*") if p.is_file()), default=run.stat().st_mtime)
    stale = running and ((time.time() - last_update) / 60.0 > stale_minutes)
    complete = best_pt and len(history) >= target_epochs
    if complete:
        status = "complete"
    elif running and stale:
        status = "possibly_stale"
    elif running:
        status = "running"
    elif err_size and not history:
        status = "failed_before_epoch"
    elif best_pt or history:
        status = "partial"
    else:
        status = "empty"
    row = {
        "run": str(run),
        "name": run.name,
        "status": status,
        "pid": pid,
        "running": running,
        "epochs": len(history),
        "target_epochs": target_epochs,
        "best_pt": best_pt,
        "stderr_bytes": err_size,
        "minutes_since_update": round((time.time() - last_update) / 60.0, 2),
        "stderr_tail": tail(run / "train.err.log"),
    }
    row.update(best_metrics(history))
    return row


def audit_data_artifacts() -> List[Dict]:
    artifact_root = ROOT / "ppq_hit_window_lab" / "artifacts"
    specs = [
        ("hit600ms_t40", 40),
        ("hit800ms_t48", 48),
        ("hit1000ms_t64", 64),
    ]
    rows = []
    for name, seq_len in specs:
        dataset = artifact_root / f"{name}_dataset.json"
        summary = artifact_root / f"{name}_clean_dataset_summary.json"
        payload = load_json(summary, {})
        rows.append(
            {
                "name": name,
                "seq_len": seq_len,
                "dataset_exists": dataset.exists(),
                "summary_exists": summary.exists(),
                "samples": payload.get("total_samples"),
                "video_count": payload.get("video_count"),
                "dataset": str(dataset),
            }
        )
    return rows


def markdown(report: Dict) -> str:
    lines = ["# Hit-Window Experiment Audit", ""]
    lines.append("## Data Artifacts")
    lines.append("")
    lines.append("| dataset | T | exists | samples | videos |")
    lines.append("| --- | ---: | --- | ---: | ---: |")
    for row in report["data_artifacts"]:
        lines.append(f"| {row['name']} | {row['seq_len']} | {row['dataset_exists']} | {row.get('samples') or ''} | {row.get('video_count') or ''} |")
    lines.append("")
    lines.append("## Runs")
    lines.append("")
    lines.append("| run | status | epochs | best_epoch | acc | macro_f1 | stderr | stale_min |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in report["runs"]:
        lines.append(
            f"| {row['name']} | {row['status']} | {row['epochs']} | {row.get('best_epoch') or ''} | "
            f"{fmt(row.get('best_accuracy'))} | {fmt(row.get('best_macro_f1'))} | {row['stderr_bytes']} | {row['minutes_since_update']} |"
        )
    return "\n".join(lines) + "\n"


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    args = parse_args()
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = ROOT / runs_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = [audit_run(path, args.target_epochs, args.stale_minutes) for path in discover_runs(runs_root, args.pattern, args.include_existing)]
    report = {
        "generated_at_unix": time.time(),
        "data_artifacts": audit_data_artifacts(),
        "runs": runs,
        "status_counts": {status: sum(1 for row in runs if row["status"] == status) for status in sorted({row["status"] for row in runs})},
    }
    with open(output_dir / "experiment_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    (output_dir / "experiment_audit.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"runs": len(runs), "status_counts": report["status_counts"], "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

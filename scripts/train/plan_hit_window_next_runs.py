#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set


ROOT = Path(__file__).resolve().parents[2]
PYTHON = r"D:\opt\module\software\anaconda\envs\openmmlab\python.exe"


REQUIRED_MAIN = {
    "legacy10f_mstgcn_sg",
    "hit800_clean_tcn_sg",
    "hit800_clean_stgcn_sg",
    "hit800_clean_mstgcn_sg",
    "hit800_clean_tskel_mamba_sg",
    "hit800_clean_tt_pamamba_sg",
    "hit800_full_tt_pamamba_sg",
}
REQUIRED_ABLATION = {
    "tt_ablate_baseline_sg",
    "tt_ablate_kinematic_sg",
    "tt_ablate_dominant_graph_sg",
    "tt_ablate_phase_mti_sg",
    "tt_ablate_part_mamba_sg",
    "tt_ablate_full_gated_sg",
}
REQUIRED_DATA = {
    "data_legacy10f_tt_pamamba_sg",
    "data_hit600_t40_tt_pamamba_sg",
    "data_hit800_t48_tt_pamamba_sg",
    "data_hit1000_t64_tt_pamamba_sg",
}
REQUIRED_KFOLD = {
    "kfold_hit800_clean_mstgcn_fold0",
    "kfold_hit800_clean_mstgcn_fold1",
    "kfold_hit800_clean_mstgcn_fold2",
    "kfold_hit800_clean_tt_pamamba_fold0",
    "kfold_hit800_clean_tt_pamamba_fold1",
    "kfold_hit800_clean_tt_pamamba_fold2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Plan next hit-window training runs from summaries/audits")
    parser.add_argument("--summary", default="ppq_hit_window_lab/artifacts/experiment_reports/experiment_summary.json")
    parser.add_argument("--audit", default="ppq_hit_window_lab/artifacts/experiment_reports/experiment_audit.json")
    parser.add_argument("--output_dir", default="ppq_hit_window_lab/artifacts/experiment_reports")
    parser.add_argument("--target_epochs", type=int, default=60)
    return parser.parse_args()


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def completed_names(summary: List[Dict], audit: Dict, target_epochs: int) -> Set[str]:
    names = set()
    for row in summary:
        if int(row.get("epochs_recorded") or 0) >= target_epochs and row.get("macro_f1") != "":
            names.add(str(row.get("name")))
    for row in audit.get("runs", []):
        if row.get("status") == "complete":
            names.add(str(row.get("name")))
    return names


def existing_names(summary: List[Dict], audit: Dict) -> Set[str]:
    names = {str(row.get("name")) for row in summary if row.get("name")}
    names.update(str(row.get("name")) for row in audit.get("runs", []) if row.get("name"))
    return names


def macro_f1(summary: List[Dict], name: str):
    for row in summary:
        if row.get("name") == name:
            return row.get("macro_f1")
    return None


def command(suite: str, suite_name: str, target_epochs: int) -> str:
    return (
        f"& '{PYTHON}' scripts/train/run_hit_window_experiment_suite.py "
        f"--suite {suite} --suite_name {suite_name} --resume_existing "
        f"--reuse_run mstgcn_hit800ms_t48_stratified_group --epochs {target_epochs} --batch_size 32 --amp"
    )


def summarize_command() -> str:
    return (
        f"& '{PYTHON}' scripts/train/summarize_hit_window_experiments.py "
        "--runs_root runs --pattern 'hit_window_suite_*' "
        "--include_existing runs/mstgcn_hit800ms_t48_stratified_group "
        "--output_dir ppq_hit_window_lab/artifacts/experiment_reports"
    )


def audit_command(target_epochs: int) -> str:
    return (
        f"& '{PYTHON}' scripts/train/audit_hit_window_experiment_state.py "
        f"--target_epochs {target_epochs} --output_dir ppq_hit_window_lab/artifacts/experiment_reports"
    )


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary)
    audit_path = Path(args.audit)
    if not summary_path.is_absolute():
        summary_path = ROOT / summary_path
    if not audit_path.is_absolute():
        audit_path = ROOT / audit_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = load_json(summary_path, [])
    audit = load_json(audit_path, {})
    done = completed_names(summary, audit, args.target_epochs)
    existing = existing_names(summary, audit)

    missing = {
        "main": sorted(REQUIRED_MAIN - done),
        "ablation": sorted(REQUIRED_ABLATION - done),
        "data": sorted(REQUIRED_DATA - done),
        "kfold": sorted(REQUIRED_KFOLD - done),
    }
    absent = {
        "main": sorted(REQUIRED_MAIN - existing),
        "ablation": sorted(REQUIRED_ABLATION - existing),
        "data": sorted(REQUIRED_DATA - existing),
        "kfold": sorted(REQUIRED_KFOLD - existing),
    }

    recommendations: List[str] = []
    commands: List[str] = []
    if absent["data"]:
        recommendations.append("Data-window experiments are missing; prepare 600ms/1000ms artifacts before judging data strategy.")
        commands.append(
            f"& '{PYTHON}' scripts/train/run_hit_window_experiment_suite.py --prepare_data_windows --suite data "
            f"--suite_name hit_window_suite_data_completion --resume_existing --epochs {args.target_epochs} --batch_size 32 --amp"
        )
    if missing["main"]:
        recommendations.append("Main table is incomplete; finish main suite first because it determines whether model changes are worth further tuning.")
        commands.append(command("main", "hit_window_suite_main_completion", args.target_epochs))
    if missing["ablation"]:
        recommendations.append("Ablation table is incomplete; run it after main results so module gains can be interpreted against the final full model.")
        commands.append(command("ablation", "hit_window_suite_ablation_completion", args.target_epochs))
    if missing["data"] and not absent["data"]:
        recommendations.append("Data strategy table is incomplete; run it once the shorter/longer window datasets exist.")
        commands.append(command("data", "hit_window_suite_data_completion", args.target_epochs))
    if missing["kfold"]:
        recommendations.append("KFold is incomplete; run it after single-split main results to estimate stability.")
        commands.append(command("kfold", "hit_window_suite_kfold_completion", args.target_epochs))

    mst = macro_f1(summary, "mstgcn_hit800ms_t48_stratified_group") or macro_f1(summary, "hit800_clean_mstgcn_sg")
    tt = macro_f1(summary, "hit800_clean_tt_pamamba_sg")
    if isinstance(mst, (int, float)) and isinstance(tt, (int, float)):
        gap = float(tt) - float(mst)
        if gap < -0.03:
            recommendations.append("TT-PAMamba is more than 0.03 Macro-F1 below MST-GCN; do not launch wider sweeps yet. Inspect confusion/per-class recall and simplify architecture first.")
        elif gap < 0.01:
            recommendations.append("TT-PAMamba is close to MST-GCN; run kfold and seed repeats before claiming an improvement.")
        else:
            recommendations.append("TT-PAMamba is ahead; prioritize kfold and ablation confirmation over new architecture changes.")
    else:
        recommendations.append("Not enough completed main results to judge whether extra TT-PAMamba training is meaningful.")

    commands.append(summarize_command())
    commands.append(audit_command(args.target_epochs))

    report = {
        "completed": sorted(done),
        "missing_or_incomplete": missing,
        "absent": absent,
        "recommendations": recommendations,
        "commands": commands,
    }
    with open(output_dir / "next_run_plan.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md = ["# Next Hit-Window Run Plan", "", "## Recommendations", ""]
    md.extend(f"- {item}" for item in recommendations)
    md.extend(["", "## Commands", ""])
    md.extend(f"```powershell\n{cmd}\n```" for cmd in commands)
    (output_dir / "next_run_plan.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "commands": len(commands), "recommendations": len(recommendations)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

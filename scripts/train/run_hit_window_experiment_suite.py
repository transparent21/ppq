#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional


ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = ROOT / "scripts" / "train" / "train_skeleton_action_classifier.py"
LAB_ROOT = ROOT / "ppq_hit_window_lab"
PREFERRED_PYTHON = Path(r"D:\opt\module\software\anaconda\envs\openmmlab\python.exe")


@dataclass
class Experiment:
    name: str
    group: str
    dataset: str
    seq_len: int
    model: str
    model_kwargs: Dict = field(default_factory=dict)
    split_method: str = "stratified_group"
    n_splits: int = 5
    fold_index: int = 0
    val_plan: str = ""
    description: str = ""
    joint_set: str = "all"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run hit-window skeleton experiments serially")
    parser.add_argument("--suite", choices=["main", "ablation", "data", "kfold", "fair", "ttv2", "qc_600_focus", "qc_upper_body", "qc_upper_body_v3_ablation_6class", "qc_upper_body_v3_default_noattn_6class", "all"], default="main")
    parser.add_argument("--prepare_data_windows", action="store_true")
    parser.add_argument("--resume_existing", action="store_true")
    parser.add_argument("--reuse_run", default="", help="Existing run directory name under runs/ for hit800 clean MST-GCN")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--python", default=str(PREFERRED_PYTHON if PREFERRED_PYTHON.exists() else Path(sys.executable)))
    parser.add_argument("--runs_root", default="runs")
    parser.add_argument("--suite_name", default="")
    parser.add_argument("--limit_experiments", type=int, default=0)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--wait_poll_sec", type=int, default=60)
    return parser.parse_args()


def history(path: Path) -> List[Dict]:
    history_path = path / "history.json"
    if not history_path.exists():
        return []
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_complete(path: Path, target_epochs: int) -> bool:
    rows = history(path)
    max_epoch = max((int(row.get("epoch", 0)) for row in rows), default=0)
    return (path / "best.pt").exists() and max_epoch >= target_epochs


def pid_running(path: Path) -> Optional[int]:
    pid_path = path / "train.pid"
    if not pid_path.exists():
        return None
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None
    if os.name == "nt":
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", f"Get-Process -Id {pid} -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id"],
            capture_output=True,
            text=True,
        )
        return pid if str(pid) in result.stdout else None
    try:
        os.kill(pid, 0)
    except OSError:
        return None
    return pid


def wait_for_existing_run(path: Path, poll_sec: int) -> None:
    while True:
        pid = pid_running(path)
        if not pid:
            return
        print(f"[WAIT] {path} is still running with pid={pid}; polling again in {poll_sec}s", flush=True)
        time.sleep(max(5, poll_sec))


def json_arg(payload: Dict) -> str:
    return json.dumps(payload, separators=(",", ":"))


def base_tt_kwargs() -> Dict:
    return {
        "use_kinematic": True,
        "use_dominant_graph": True,
        "use_phase_mti": True,
        "use_part_mamba": True,
        "use_frequency": True,
        "fusion": "gated",
    }


def ttv2_kwargs() -> Dict:
    return {
        "use_kinematic": True,
        "use_dominant_graph": True,
        "use_phase_mti": True,
        "use_part_mamba": True,
        "use_frequency": True,
        "fusion": "gated",
        "kinematic_smooth": "tri3",
        "kinematic_residual": True,
        "kinematic_gate_init": 0.1,
        "graph_residual_gate": True,
        "graph_gate_init": 0.1,
        "phase_center_prior": 2.0,
    }


def qc_plan() -> str:
    return "ppq_hit_window_lab/artifacts/qc_window_datasets/qc_fixed_val_video_ids_seed42.json"


def qc_dataset(window: str) -> str:
    return f"ppq_hit_window_lab/artifacts/qc_window_datasets/qc_{window}_dataset.json"


def qc_6class_dataset() -> str:
    return "ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_6class_dataset.json"


def qc_v2_ablation_kwargs(stage: str) -> Dict:
    variants = {
        "baseline": {
            "use_kinematic": False,
            "use_dominant_graph": False,
            "use_phase_mti": False,
            "use_part_mamba": False,
            "use_frequency": False,
            "fusion": "concat",
        },
        "kin_residual": {
            "use_kinematic": True,
            "use_dominant_graph": False,
            "use_phase_mti": False,
            "use_part_mamba": False,
            "use_frequency": False,
            "fusion": "concat",
            "kinematic_smooth": "tri3",
            "kinematic_residual": True,
            "kinematic_gate_init": 0.1,
        },
        "graph_gate": {
            "use_kinematic": True,
            "use_dominant_graph": True,
            "use_phase_mti": False,
            "use_part_mamba": False,
            "use_frequency": False,
            "fusion": "concat",
            "kinematic_smooth": "tri3",
            "kinematic_residual": True,
            "kinematic_gate_init": 0.1,
            "graph_residual_gate": True,
            "graph_gate_init": 0.1,
        },
        "phase_prior": {
            "use_kinematic": True,
            "use_dominant_graph": True,
            "use_phase_mti": True,
            "use_part_mamba": False,
            "use_frequency": False,
            "fusion": "concat",
            "kinematic_smooth": "tri3",
            "kinematic_residual": True,
            "kinematic_gate_init": 0.1,
            "graph_residual_gate": True,
            "graph_gate_init": 0.1,
            "phase_center_prior": 2.0,
        },
        "part_scan": {
            "use_kinematic": True,
            "use_dominant_graph": True,
            "use_phase_mti": True,
            "use_part_mamba": True,
            "use_frequency": False,
            "fusion": "concat",
            "kinematic_smooth": "tri3",
            "kinematic_residual": True,
            "kinematic_gate_init": 0.1,
            "graph_residual_gate": True,
            "graph_gate_init": 0.1,
            "phase_center_prior": 2.0,
        },
        "full": ttv2_kwargs(),
    }
    return variants[stage]


def main_experiments() -> List[Experiment]:
    clean = "ppq_hit_window_lab/artifacts/hit800ms_t48_dataset.json"
    full = "ppq_hit_window_lab/artifacts/hit800ms_t48_full_dataset.json"
    legacy = "ppq_tcn_dataset/annotations/dataset.json"
    return [
        Experiment("legacy10f_mstgcn_sg", "main", legacy, 48, "mstgcn", description="legacy_10f + MST-GCN"),
        Experiment("hit800_clean_tcn_sg", "main", clean, 48, "tcn", description="hit800ms_t48_clean + TCN"),
        Experiment("hit800_clean_stgcn_sg", "main", clean, 48, "stgcn", description="hit800ms_t48_clean + ST-GCN"),
        Experiment("hit800_clean_mstgcn_sg", "main", clean, 48, "mstgcn", description="hit800ms_t48_clean + MST-GCN"),
        Experiment("hit800_clean_tskel_mamba_sg", "main", clean, 48, "tskel_mamba", description="hit800ms_t48_clean + TSkel-Mamba"),
        Experiment("hit800_clean_tt_pamamba_sg", "main", clean, 48, "tt_pamamba", base_tt_kwargs(), description="hit800ms_t48_clean + TT-PAMamba"),
        Experiment("hit800_full_tt_pamamba_sg", "main", full, 48, "tt_pamamba", base_tt_kwargs(), description="hit800ms_t48_full + TT-PAMamba"),
    ]


def ablation_experiments() -> List[Experiment]:
    clean = "ppq_hit_window_lab/artifacts/hit800ms_t48_dataset.json"
    variants = [
        ("tt_ablate_baseline_sg", {"use_kinematic": False, "use_dominant_graph": False, "use_phase_mti": False, "use_part_mamba": False, "use_frequency": False, "fusion": "concat"}),
        ("tt_ablate_kinematic_sg", {"use_kinematic": True, "use_dominant_graph": False, "use_phase_mti": False, "use_part_mamba": False, "use_frequency": False, "fusion": "concat"}),
        ("tt_ablate_dominant_graph_sg", {"use_kinematic": True, "use_dominant_graph": True, "use_phase_mti": False, "use_part_mamba": False, "use_frequency": False, "fusion": "concat"}),
        ("tt_ablate_phase_mti_sg", {"use_kinematic": True, "use_dominant_graph": True, "use_phase_mti": True, "use_part_mamba": False, "use_frequency": False, "fusion": "concat"}),
        ("tt_ablate_part_mamba_sg", {"use_kinematic": True, "use_dominant_graph": True, "use_phase_mti": True, "use_part_mamba": True, "use_frequency": False, "fusion": "concat"}),
        ("tt_ablate_full_gated_sg", base_tt_kwargs()),
    ]
    return [Experiment(name, "ablation", clean, 48, "tt_pamamba", kwargs, description=name) for name, kwargs in variants]


def data_experiments() -> List[Experiment]:
    return [
        Experiment("data_legacy10f_tt_pamamba_sg", "data", "ppq_tcn_dataset/annotations/dataset.json", 48, "tt_pamamba", base_tt_kwargs()),
        Experiment("data_hit600_t40_tt_pamamba_sg", "data", "ppq_hit_window_lab/artifacts/hit600ms_t40_dataset.json", 40, "tt_pamamba", base_tt_kwargs()),
        Experiment("data_hit800_t48_tt_pamamba_sg", "data", "ppq_hit_window_lab/artifacts/hit800ms_t48_dataset.json", 48, "tt_pamamba", base_tt_kwargs()),
        Experiment("data_hit1000_t64_tt_pamamba_sg", "data", "ppq_hit_window_lab/artifacts/hit1000ms_t64_dataset.json", 64, "tt_pamamba", base_tt_kwargs()),
    ]


def kfold_experiments() -> List[Experiment]:
    clean = "ppq_hit_window_lab/artifacts/hit800ms_t48_dataset.json"
    out: List[Experiment] = []
    for model, kwargs in [("mstgcn", {}), ("tt_pamamba", base_tt_kwargs())]:
        for fold in range(3):
            out.append(
                Experiment(
                    f"kfold_hit800_clean_{model}_fold{fold}",
                    "kfold",
                    clean,
                    48,
                    model,
                    kwargs,
                    split_method="stratified_group_kfold",
                    n_splits=3,
                    fold_index=fold,
                    description=f"{model} stratified_group_kfold fold {fold}",
                )
            )
    return out


def fair_experiments() -> List[Experiment]:
    plan = "ppq_hit_window_lab/artifacts/fair_hit800_clean_val_video_ids.json"
    tt = base_tt_kwargs()
    return [
        Experiment(
            "fair_legacy10f_mstgcn_hit800val",
            "fair",
            "ppq_tcn_dataset/annotations/dataset.json",
            48,
            "mstgcn",
            split_method="fixed_videos",
            val_plan=plan,
            description="legacy MST-GCN on the hit800 clean validation videos",
        ),
        Experiment(
            "fair_hit600_t40_tt_pamamba_hit800val",
            "fair",
            "ppq_hit_window_lab/artifacts/hit600ms_t40_dataset.json",
            40,
            "tt_pamamba",
            tt,
            split_method="fixed_videos",
            val_plan=plan,
            description="600ms/T=40 TT-PAMamba on the hit800 clean validation videos",
        ),
        Experiment(
            "fair_hit800_t48_tcn_hit800val",
            "fair",
            "ppq_hit_window_lab/artifacts/hit800ms_t48_dataset.json",
            48,
            "tcn",
            split_method="fixed_videos",
            val_plan=plan,
            description="800ms/T=48 TCN on the hit800 clean validation videos",
        ),
        Experiment(
            "fair_hit800_t48_mstgcn_hit800val",
            "fair",
            "ppq_hit_window_lab/artifacts/hit800ms_t48_dataset.json",
            48,
            "mstgcn",
            split_method="fixed_videos",
            val_plan=plan,
            description="800ms/T=48 MST-GCN on the hit800 clean validation videos",
        ),
        Experiment(
            "fair_hit800_t48_tt_pamamba_hit800val",
            "fair",
            "ppq_hit_window_lab/artifacts/hit800ms_t48_dataset.json",
            48,
            "tt_pamamba",
            tt,
            split_method="fixed_videos",
            val_plan=plan,
            description="800ms/T=48 TT-PAMamba on the hit800 clean validation videos",
        ),
        Experiment(
            "fair_hit1000_t64_tt_pamamba_hit800val",
            "fair",
            "ppq_hit_window_lab/artifacts/hit1000ms_t64_dataset.json",
            64,
            "tt_pamamba",
            tt,
            split_method="fixed_videos",
            val_plan=plan,
            description="1000ms/T=64 TT-PAMamba on the hit800 clean validation videos",
        ),
    ]


def ttv2_experiments() -> List[Experiment]:
    plan = "ppq_hit_window_lab/artifacts/fair_hit800_clean_val_video_ids.json"
    kwargs = ttv2_kwargs()
    return [
        Experiment(
            "ttv2_hit600_t40_fixed_val",
            "ttv2",
            "ppq_hit_window_lab/artifacts/hit600ms_t40_dataset.json",
            40,
            "tt_pamamba",
            kwargs,
            split_method="fixed_videos",
            val_plan=plan,
            description="TT-PAMamba-v2 on the best fair TT window, 600ms/T40",
        ),
        Experiment(
            "ttv2_hit800_t48_fixed_val",
            "ttv2",
            "ppq_hit_window_lab/artifacts/hit800ms_t48_dataset.json",
            48,
            "tt_pamamba",
            kwargs,
            split_method="fixed_videos",
            val_plan=plan,
            description="TT-PAMamba-v2 on 800ms/T48 fixed-val for direct v1 comparison",
        ),
        Experiment(
            "ttv2_hit600_t40_stratified_group",
            "ttv2",
            "ppq_hit_window_lab/artifacts/hit600ms_t40_dataset.json",
            40,
            "tt_pamamba",
            kwargs,
            description="TT-PAMamba-v2 on 600ms/T40 stratified_group",
        ),
        Experiment(
            "ttv2_hit600_t40_kfold0",
            "ttv2",
            "ppq_hit_window_lab/artifacts/hit600ms_t40_dataset.json",
            40,
            "tt_pamamba",
            kwargs,
            split_method="stratified_group_kfold",
            n_splits=3,
            fold_index=0,
            description="TT-PAMamba-v2 600ms/T40 kfold fold 0",
        ),
        Experiment(
            "ttv2_hit600_t40_kfold1",
            "ttv2",
            "ppq_hit_window_lab/artifacts/hit600ms_t40_dataset.json",
            40,
            "tt_pamamba",
            kwargs,
            split_method="stratified_group_kfold",
            n_splits=3,
            fold_index=1,
            description="TT-PAMamba-v2 600ms/T40 kfold fold 1",
        ),
        Experiment(
            "ttv2_hit600_t40_kfold2",
            "ttv2",
            "ppq_hit_window_lab/artifacts/hit600ms_t40_dataset.json",
            40,
            "tt_pamamba",
            kwargs,
            split_method="stratified_group_kfold",
            n_splits=3,
            fold_index=2,
            description="TT-PAMamba-v2 600ms/T40 kfold fold 2",
        ),
    ]


def qc_600_focus_experiments() -> List[Experiment]:
    plan = qc_plan()
    d600 = qc_dataset("hit600ms_t40")
    d800 = qc_dataset("hit800ms_t48")
    d1000 = qc_dataset("hit1000ms_t64")
    tt_v1 = base_tt_kwargs()
    tt_v2 = ttv2_kwargs()
    out: List[Experiment] = []

    for name, model, kwargs in [
        ("qc600_tcn_fixed", "tcn", {}),
        ("qc600_stgcn_fixed", "stgcn", {}),
        ("qc600_mstgcn_fixed", "mstgcn", {}),
        ("qc600_tskel_mamba_fixed", "tskel_mamba", {}),
        ("qc600_tt_pamamba_v1_fixed", "tt_pamamba", tt_v1),
        ("qc600_tt_pamamba_v2_fixed", "tt_pamamba", tt_v2),
    ]:
        out.append(
            Experiment(
                name,
                "qc600_main",
                d600,
                40,
                model,
                kwargs,
                split_method="fixed_videos",
                val_plan=plan,
                description=f"QC 600ms/T40 main result: {model}",
            )
        )

    for prefix, dataset, seq_len in [("qc800", d800, 48), ("qc1000", d1000, 64)]:
        for model, kwargs in [("tcn", {}), ("mstgcn", {}), ("tt_pamamba_v1", tt_v1), ("tt_pamamba_v2", tt_v2)]:
            model_name = "tt_pamamba" if model.startswith("tt_pamamba") else model
            out.append(
                Experiment(
                    f"{prefix}_{model}_fixed",
                    "qc_window_compare",
                    dataset,
                    seq_len,
                    model_name,
                    kwargs,
                    split_method="fixed_videos",
                    val_plan=plan,
                    description=f"QC {prefix[2:]} window comparison: {model}",
                )
            )

    for model, kwargs in [("mstgcn", {}), ("tt_pamamba_v2", tt_v2), ("tcn", {})]:
        model_name = "tt_pamamba" if model == "tt_pamamba_v2" else model
        for fold in range(3):
            out.append(
                Experiment(
                    f"qc600_{model}_kfold{fold}",
                    "qc600_kfold",
                    d600,
                    40,
                    model_name,
                    kwargs,
                    split_method="stratified_group_kfold",
                    n_splits=3,
                    fold_index=fold,
                    description=f"QC 600ms/T40 {model} 3-fold stability fold {fold}",
                )
            )

    for stage in ["baseline", "kin_residual", "graph_gate", "phase_prior", "part_scan", "full"]:
        out.append(
            Experiment(
                f"qc600_v2_ablate_{stage}_fixed",
                "qc600_ablation",
                d600,
                40,
                "tt_pamamba",
                qc_v2_ablation_kwargs(stage),
                split_method="fixed_videos",
                val_plan=plan,
                description=f"QC 600ms/T40 TT-PAMamba-v2 ablation: {stage}",
            )
        )
    return out


def qc_upper_body_experiments() -> List[Experiment]:
    plan = qc_plan()
    d600 = qc_dataset("hit600ms_t40")
    d800 = qc_dataset("hit800ms_t48")
    d1000 = qc_dataset("hit1000ms_t64")
    tt_v1 = base_tt_kwargs()
    tt_v2 = ttv2_kwargs()
    out: List[Experiment] = []

    for name, model, kwargs in [
        ("qc600_upper_tcn_fixed", "tcn", {}),
        ("qc600_upper_stgcn_fixed", "stgcn", {}),
        ("qc600_upper_mstgcn_fixed", "mstgcn", {}),
        ("qc600_upper_tskel_mamba_fixed", "tskel_mamba", {}),
        ("qc600_upper_tt_pamamba_v1_fixed", "tt_pamamba", tt_v1),
        ("qc600_upper_tt_pamamba_v2_fixed", "tt_pamamba", tt_v2),
    ]:
        out.append(
            Experiment(
                name,
                "qc_upper_600_main",
                d600,
                40,
                model,
                kwargs,
                split_method="fixed_videos",
                val_plan=plan,
                description=f"Upper-body QC 600ms/T40 main result: {model}",
                joint_set="upper_hips",
            )
        )

    for prefix, dataset, seq_len in [("qc800_upper", d800, 48), ("qc1000_upper", d1000, 64)]:
        for model, kwargs in [("tcn", {}), ("mstgcn", {}), ("tt_pamamba_v1", tt_v1), ("tt_pamamba_v2", tt_v2)]:
            model_name = "tt_pamamba" if model.startswith("tt_pamamba") else model
            out.append(
                Experiment(
                    f"{prefix}_{model}_fixed",
                    "qc_upper_window_compare",
                    dataset,
                    seq_len,
                    model_name,
                    kwargs,
                    split_method="fixed_videos",
                    val_plan=plan,
                    description=f"Upper-body QC {prefix} window comparison: {model}",
                    joint_set="upper_hips",
                )
            )

    for model, kwargs in [("tcn", {}), ("mstgcn", {}), ("tt_pamamba_v1", tt_v1), ("tt_pamamba_v2", tt_v2)]:
        model_name = "tt_pamamba" if model.startswith("tt_pamamba") else model
        for fold in range(3):
            out.append(
                Experiment(
                    f"qc600_upper_{model}_kfold{fold}",
                    "qc_upper_600_kfold",
                    d600,
                    40,
                    model_name,
                    kwargs,
                    split_method="stratified_group_kfold",
                    n_splits=3,
                    fold_index=fold,
                    description=f"Upper-body QC 600ms/T40 {model} 3-fold stability fold {fold}",
                    joint_set="upper_hips",
                )
            )

    for stage in ["baseline", "kin_residual", "graph_gate", "phase_prior", "part_scan", "full"]:
        out.append(
            Experiment(
                f"qc600_upper_v2_ablate_{stage}_fixed",
                "qc_upper_600_ablation",
                d600,
                40,
                "tt_pamamba",
                qc_v2_ablation_kwargs(stage),
                split_method="fixed_videos",
                val_plan=plan,
                description=f"Upper-body QC 600ms/T40 TT-PAMamba-v2 ablation: {stage}",
                joint_set="upper_hips",
            )
        )
    return out


def qc_upper_body_v3_ablation_6class_experiments() -> List[Experiment]:
    plan = qc_plan()
    dataset = qc_6class_dataset()
    variants = [
        ("qc600_6c_v3_full_fixed", {}),
        ("qc600_6c_v3_raw_joint_token_fixed", {"tokenizer": "raw_joint"}),
        ("qc600_6c_v3_no_dominant_arm_fixed", {"use_dominant_arm": False}),
        ("qc600_6c_v3_no_velocity_fixed", {"use_velocity_features": False}),
        ("qc600_6c_v3_no_geometry_fixed", {"use_geometry_features": False}),
        ("qc600_6c_v3_no_micro_motion_fixed", {"use_micro_motion_features": False}),
        ("qc600_6c_v3_no_temporal_scan_fixed", {"use_temporal_scan": False}),
        ("qc600_6c_v3_no_part_branch_fixed", {"use_part_branch": False}),
        ("qc600_6c_v3_no_motion_attention_fixed", {"use_motion_attention": False}),
    ]
    return [
        Experiment(
            name,
            "qc_upper_body_v3_ablation_6class",
            dataset,
            40,
            "tt_pamamba_v3",
            kwargs,
            split_method="fixed_videos",
            val_plan=plan,
            description=f"6-class upper-body QC 600ms/T40 TT-PAMamba-v3 ablation: {name}",
            joint_set="upper_hips",
        )
        for name, kwargs in variants
    ]


def qc_upper_body_v3_default_noattn_6class_experiments() -> List[Experiment]:
    return [
        Experiment(
            "qc600_6c_v3_default_noattn_fixed",
            "qc_upper_body_v3_default_noattn_6class",
            qc_6class_dataset(),
            40,
            "tt_pamamba_v3",
            {},
            split_method="fixed_videos",
            val_plan=qc_plan(),
            description="6-class upper-body QC 600ms/T40 TT-PAMamba-v3 default no-attention confirmation",
            joint_set="upper_hips",
        )
    ]


def experiments_for_suite(suite: str) -> List[Experiment]:
    groups = {
        "main": main_experiments(),
        "ablation": ablation_experiments(),
        "data": data_experiments(),
        "kfold": kfold_experiments(),
        "fair": fair_experiments(),
        "ttv2": ttv2_experiments(),
        "qc_600_focus": qc_600_focus_experiments(),
        "qc_upper_body": qc_upper_body_experiments(),
        "qc_upper_body_v3_ablation_6class": qc_upper_body_v3_ablation_6class_experiments(),
        "qc_upper_body_v3_default_noattn_6class": qc_upper_body_v3_default_noattn_6class_experiments(),
    }
    if suite == "all":
        seen = set()
        out: List[Experiment] = []
        for name in ["main", "ablation", "data", "kfold", "fair", "ttv2", "qc_600_focus", "qc_upper_body"]:
            for exp in groups[name]:
                if exp.name in seen:
                    continue
                seen.add(exp.name)
                out.append(exp)
        return out
    return groups[suite]


def prepare_data_windows(args: argparse.Namespace) -> None:
    configs = [
        LAB_ROOT / "configs" / "hit600ms_t40.json",
        LAB_ROOT / "configs" / "hit1000ms_t64.json",
    ]
    for config in configs:
        name = json.load(open(config, "r", encoding="utf-8"))["name"]
        dataset = LAB_ROOT / "artifacts" / f"{name}_dataset.json"
        if dataset.exists():
            print(f"[DATA] {dataset} already exists; skipping build")
            continue
        commands = [
            [args.python, str(LAB_ROOT / "src" / "build_hit_window_manifest.py"), "--config", str(config)],
            [args.python, str(LAB_ROOT / "src" / "build_training_dataset.py"), "--config", str(config)],
        ]
        for cmd in commands:
            print("[DATA]", " ".join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, cwd=ROOT, check=True)


def write_meta(path: Path, exp: Experiment, args: argparse.Namespace, suite_dir: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "name": exp.name,
        "group": exp.group,
        "description": exp.description,
        "dataset": exp.dataset,
        "seq_len": exp.seq_len,
        "model": exp.model,
        "model_kwargs": exp.model_kwargs,
        "split_method": exp.split_method,
        "group_key": "video_id",
        "n_splits": exp.n_splits,
        "fold_index": exp.fold_index,
        "val_plan": exp.val_plan,
        "joint_set": exp.joint_set,
        "seed": args.seed,
        "suite_dir": str(suite_dir),
    }
    with open(path / "experiment_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def command_for(exp: Experiment, out_dir: Path, args: argparse.Namespace) -> List[str]:
    cmd = [
        args.python,
        str(TRAIN_SCRIPT),
        "--annotation_files",
        exp.dataset,
        "--seq_len",
        str(exp.seq_len),
        "--split_method",
        exp.split_method,
        "--group_key",
        "video_id",
        "--val_ratio",
        str(args.val_ratio),
        "--n_splits",
        str(exp.n_splits),
        "--fold_index",
        str(exp.fold_index),
        "--model",
        exp.model,
        "--model_kwargs",
        json_arg(exp.model_kwargs),
        "--joint_set",
        exp.joint_set,
        "--deduplicate",
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--lr",
        str(args.lr),
        "--weight_decay",
        str(args.weight_decay),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--output_dir",
        str(out_dir),
        "--resume_auto",
    ]
    if exp.val_plan:
        cmd.extend(["--val_plan", exp.val_plan])
    if args.amp:
        cmd.append("--amp")
    return cmd


def run_experiment(exp: Experiment, out_dir: Path, suite_dir: Path, args: argparse.Namespace) -> Dict:
    write_meta(out_dir, exp, args, suite_dir)
    if args.resume_existing:
        wait_for_existing_run(out_dir, args.wait_poll_sec)
        if run_complete(out_dir, args.epochs):
            print(f"[SKIP] {exp.name}: already has {args.epochs} epochs")
            return {"name": exp.name, "status": "skipped", "out_dir": str(out_dir)}

    cmd = command_for(exp, out_dir, args)
    print("[RUN]", " ".join(cmd), flush=True)
    if args.dry_run:
        return {"name": exp.name, "status": "dry_run", "out_dir": str(out_dir), "command": cmd}

    with open(out_dir / "train.log", "a", encoding="utf-8") as stdout, open(out_dir / "train.err.log", "a", encoding="utf-8") as stderr:
        process = subprocess.Popen(cmd, cwd=ROOT, stdout=stdout, stderr=stderr)
        (out_dir / "train.pid").write_text(str(process.pid), encoding="utf-8")
        code = process.wait()
    status = "ok" if code == 0 else "failed"
    print(f"[DONE] {exp.name}: {status} exit={code}", flush=True)
    return {"name": exp.name, "status": status, "exit_code": code, "out_dir": str(out_dir)}


def resolve_out_dir(exp: Experiment, suite_dir: Path, args: argparse.Namespace) -> Path:
    if exp.name == "hit800_clean_mstgcn_sg" and args.reuse_run:
        return ROOT / args.runs_root / args.reuse_run
    return suite_dir / exp.name


def main() -> None:
    args = parse_args()
    if args.prepare_data_windows:
        prepare_data_windows(args)
        if args.suite == "main":
            return

    suite_name = args.suite_name or f"hit_window_suite_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    suite_dir = ROOT / args.runs_root / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    exps = experiments_for_suite(args.suite)
    if args.limit_experiments:
        exps = exps[: args.limit_experiments]

    results = []
    for exp in exps:
        out_dir = resolve_out_dir(exp, suite_dir, args)
        out_dir.mkdir(parents=True, exist_ok=True)
        results.append(run_experiment(exp, out_dir, suite_dir, args))

    with open(suite_dir / "suite_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"suite": args.suite, "results": results}, f, ensure_ascii=False, indent=2)
    print(json.dumps({"suite_dir": str(suite_dir), "results": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

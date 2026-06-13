#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from common import (
    DEFAULT_CONFIG_PATH,
    label_hist,
    label_name_map,
    load_config,
    load_json,
    markdown_table,
    rel_to_project,
    resolve_lab_path,
    write_json,
    write_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Preview group-safe split distributions")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_label_groups(rows: Sequence[Dict], group_key: str) -> Dict[int, Dict[str, List[Dict]]]:
    groups: Dict[str, List[Dict]] = {}
    for row in rows:
        groups.setdefault(str(row[group_key]), []).append(row)

    by_label: Dict[int, Dict[str, List[Dict]]] = {}
    for group_id, group_rows in groups.items():
        labels = {int(row["label"]) for row in group_rows}
        if len(labels) != 1:
            raise ValueError(f"group={group_id} contains multiple labels: {sorted(labels)}")
        label = next(iter(labels))
        by_label.setdefault(label, {})[group_id] = group_rows
    return by_label


def choose_groups_closest_to_target(
    group_items: Sequence[Tuple[str, List[Dict]]],
    target_count: int,
    target_group_count: int,
) -> List[str]:
    if len(group_items) <= 1:
        return []
    states: Dict[int, Tuple[List[str], int]] = {0: ([], 0)}
    for group_id, rows in group_items:
        count = len(rows)
        for current_sum, (current_groups, current_count) in list(states.items()):
            new_sum = current_sum + count
            if new_sum not in states:
                states[new_sum] = (current_groups + [group_id], current_count + 1)

    total_count = sum(len(rows) for _, rows in group_items)
    best_groups: List[str] = []
    best_score = None
    for sample_count, (group_ids, group_count) in states.items():
        if group_count == 0 or group_count == len(group_items):
            continue
        score = (
            abs(sample_count - target_count),
            abs(group_count - target_group_count),
            abs((total_count - sample_count) - target_count),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_groups = group_ids
    return best_groups


def split_stratified_group(rows: Sequence[Dict], group_key: str, val_ratio: float, seed: int) -> Dict:
    by_label = build_label_groups(rows, group_key=group_key)
    rng = random.Random(seed)
    val_group_ids = set()

    for label, groups in sorted(by_label.items()):
        group_items = sorted(groups.items())
        rng.shuffle(group_items)
        target_count = int(round(sum(len(group_rows) for _, group_rows in group_items) * val_ratio))
        target_group_count = max(1, int(round(len(group_items) * val_ratio)))
        selected = choose_groups_closest_to_target(group_items, target_count, target_group_count)
        if not selected and len(group_items) > 1:
            selected = [min(group_items, key=lambda item: abs(len(item[1]) - target_count))[0]]
        val_group_ids.update(selected)

    train_rows = [row for row in rows if str(row[group_key]) not in val_group_ids]
    val_rows = [row for row in rows if str(row[group_key]) in val_group_ids]
    return summarize_split("stratified_group", train_rows, val_rows, group_key, sorted(val_group_ids))


def split_stratified_group_kfold(rows: Sequence[Dict], group_key: str, n_splits: int, seed: int) -> List[Dict]:
    by_label = build_label_groups(rows, group_key=group_key)
    rng = random.Random(seed)
    fold_group_ids: List[List[str]] = [[] for _ in range(n_splits)]
    fold_label_counts: List[Counter] = [Counter() for _ in range(n_splits)]
    fold_total_counts = [0 for _ in range(n_splits)]

    for label, groups in sorted(by_label.items()):
        group_items = sorted(groups.items())
        rng.shuffle(group_items)
        group_items.sort(key=lambda item: len(item[1]), reverse=True)
        for group_id, group_rows in group_items:
            fold = min(
                range(n_splits),
                key=lambda idx: (
                    fold_label_counts[idx][label],
                    fold_total_counts[idx],
                    len(fold_group_ids[idx]),
                    idx,
                ),
            )
            fold_group_ids[fold].append(group_id)
            fold_label_counts[fold][label] += len(group_rows)
            fold_total_counts[fold] += len(group_rows)

    folds: List[Dict] = []
    for fold_index, val_ids in enumerate(fold_group_ids):
        val_set = set(val_ids)
        train_rows = [row for row in rows if str(row[group_key]) not in val_set]
        val_rows = [row for row in rows if str(row[group_key]) in val_set]
        row = summarize_split(
            f"stratified_group_kfold_fold{fold_index}",
            train_rows,
            val_rows,
            group_key,
            sorted(val_set),
        )
        row["fold_index"] = fold_index
        row["n_splits"] = n_splits
        folds.append(row)
    return folds


def summarize_split(name: str, train_rows: Sequence[Dict], val_rows: Sequence[Dict], group_key: str, val_group_ids: List[str]) -> Dict:
    train_groups = {str(row[group_key]) for row in train_rows}
    val_groups = {str(row[group_key]) for row in val_rows}
    return {
        "split_method": name,
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "val_ratio_actual": round(len(val_rows) / max(len(train_rows) + len(val_rows), 1), 4),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "group_overlap": sorted(train_groups & val_groups),
        "train_hist": label_hist(train_rows),
        "val_hist": label_hist(val_rows),
        "val_group_ids": val_group_ids,
    }


def build_markdown(report: Dict) -> str:
    names = report["label_names"]
    lines = [
        "# Hit-Window Split Preview",
        "",
        "## Stratified Group",
        "",
        split_table(report["stratified_group"], names),
        "",
        "## Stratified Group KFold",
        "",
    ]
    rows = []
    for fold in report["stratified_group_kfold"]:
        rows.append(
            (
                fold["fold_index"],
                fold["val_size"],
                fold["val_ratio_actual"],
                fold["val_groups"],
                "yes" if fold["group_overlap"] else "no",
                format_hist(fold["val_hist"], names),
            )
        )
    lines.append(markdown_table(["fold", "val_size", "val_ratio", "val_groups", "overlap", "val_hist"], rows))
    return "\n".join(lines) + "\n"


def split_table(split: Dict, names: Dict[str, str]) -> str:
    rows = [
        ("train_size", split["train_size"]),
        ("val_size", split["val_size"]),
        ("val_ratio_actual", split["val_ratio_actual"]),
        ("train_groups", split["train_groups"]),
        ("val_groups", split["val_groups"]),
        ("group_overlap", len(split["group_overlap"])),
        ("val_hist", format_hist(split["val_hist"], names)),
    ]
    return markdown_table(["field", "value"], rows)


def format_hist(hist: Dict[str, int], names: Dict[str, str]) -> str:
    parts = []
    for label in sorted(hist.keys(), key=int):
        label_name = names.get(label, label)
        parts.append(f"{label}:{label_name}={hist[label]}")
    return "; ".join(parts)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    artifact_dir = resolve_lab_path(config["artifact_dir"])
    manifest_path = args.manifest or artifact_dir / f"{config['name']}_manifest.json"
    manifest = load_json(manifest_path)

    group_key = config.get("group_key", "video_id")
    report = {
        "config_name": config["name"],
        "manifest_path": rel_to_project(manifest_path),
        "label_names": label_name_map(manifest),
        "stratified_group": split_stratified_group(
            manifest,
            group_key=group_key,
            val_ratio=float(config.get("val_ratio", 0.2)),
            seed=args.seed,
        ),
        "stratified_group_kfold": split_stratified_group_kfold(
            manifest,
            group_key=group_key,
            n_splits=int(config.get("kfold_n_splits", 3)),
            seed=args.seed,
        ),
    }

    json_path = artifact_dir / f"{config['name']}_split_preview.json"
    md_path = artifact_dir / f"{config['name']}_split_preview.md"
    write_json(json_path, report)
    write_text(md_path, build_markdown(report))
    print(
        {
            "split_preview": str(json_path),
            "markdown": str(md_path),
            "stratified_group_val_size": report["stratified_group"]["val_size"],
            "stratified_group_overlap": len(report["stratified_group"]["group_overlap"]),
            "kfold_n_splits": len(report["stratified_group_kfold"]),
        }
    )


if __name__ == "__main__":
    main()

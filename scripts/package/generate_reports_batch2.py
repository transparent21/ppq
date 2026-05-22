#!/usr/bin/env python3
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNS2 = ROOT / "runs" / "2"
REPORTS2 = ROOT / "reports" / "2"
REPORTS2.mkdir(parents=True, exist_ok=True)


STRATEGIES = [
    {
        "id": "random",
        "title": "ST-GCN 随机划分训练报告",
        "split": "random",
        "extra": ["验证比例：0.2"],
        "run": "skeleton_action_stgcn_random_40ep",
        "report": "REPORT_STGCN_40EP_RANDOM.md",
    },
    {
        "id": "stratified",
        "title": "ST-GCN 分层划分训练报告",
        "split": "stratified",
        "extra": ["验证比例：0.2"],
        "run": "skeleton_action_stgcn_stratified_40ep",
        "report": "REPORT_STGCN_40EP_STRATIFIED.md",
    },
    {
        "id": "group_random",
        "title": "ST-GCN 按视频分组随机划分训练报告",
        "split": "group_random",
        "extra": ["分组字段：video_id", "验证比例：0.2（按视频组抽样）"],
        "run": "skeleton_action_stgcn_group_random_40ep",
        "report": "REPORT_STGCN_40EP_GROUP_RANDOM.md",
    },
    {
        "id": "group_kfold",
        "title": "ST-GCN 按视频分组 K 折划分训练报告（Fold 0）",
        "split": "group_kfold",
        "extra": ["参数：n_splits=5, fold_index=0, group_key=video_id"],
        "run": "skeleton_action_stgcn_group_kfold_fold0_40ep",
        "report": "REPORT_STGCN_40EP_GROUP_KFOLD_FOLD0.md",
    },
    {
        "id": "least_sample",
        "title": "ST-GCN 固定划分训练报告",
        "split": "fixed_videos（每类最少样本 video）",
        "extra": ["划分方式：固定验证视频（每类选最少样本 video_id）"],
        "run": "skeleton_action_stgcn_least_sample_fixed_40ep",
        "report": "REPORT_STGCN_40EP_LEAST_SAMPLE_VAL.md",
    },
]


def format_dist(dist):
    pairs = sorted(((int(k), int(v)) for k, v in dist.items()), key=lambda x: x[0])
    return "{" + ", ".join(f"{k}:{v}" for k, v in pairs) + "}"


def read_best_cm(cm_path):
    lines = []
    with open(cm_path, "r", encoding="utf-8") as f:
        r = csv.reader(f)
        for row in r:
            lines.append(",".join(row))
    return "\n".join(lines)


summary = {}

for cfg in STRATEGIES:
    run_dir = RUNS2 / cfg["run"]
    history_path = run_dir / "history.json"
    meta_path = run_dir / "dataset_meta.json"
    cm_path = run_dir / "best_confusion_matrix.csv"

    history = json.loads(history_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    best = max(history, key=lambda r: float(r["val"]["macro_f1"]))
    final = history[-1]

    extra_lines = "\n".join(f"- {x}" for x in cfg["extra"])
    train_dist = meta.get("train_label_distribution", meta.get("train_hist", {}))
    val_dist = meta.get("val_label_distribution", meta.get("val_hist", {}))

    report_text = f"""# {cfg['title']}

## 实验设置

- 训练脚本：scripts/train/train_skeleton_action_classifier.py
- 划分方式：{cfg['split']}
{extra_lines}
- 模型：stgcn
- 训练轮数：40
- 批次大小：32
- 学习率：1e-3
- 权重衰减：1e-4
- 随机种子：42
- AMP：开启
- 输出目录：runs/2/{cfg['run']}

## 数据划分

- 训练集样本数：{meta['train_size']}
- 验证集样本数：{meta['val_size']}
- 训练集标签分布：{format_dist(train_dist)}
- 验证集标签分布：{format_dist(val_dist)}

## 结果

- 最优轮次：{best['epoch']}
- 最优验证准确率：{float(best['val']['accuracy']):.4f}
- 最优验证宏平均 F1：{float(best['val']['macro_f1']):.4f}
- 最优验证损失：{float(best['val']['loss']):.4f}

- 最终轮次（40）验证准确率：{float(final['val']['accuracy']):.4f}
- 最终轮次（40）验证宏平均 F1：{float(final['val']['macro_f1']):.4f}
- 最终轮次（40）验证损失：{float(final['val']['loss']):.4f}

最佳混淆矩阵：

```text
{read_best_cm(cm_path)}
```

## 结论

- 本报告为 2026-04-12 新数据批次复现实验结果。
- 推荐优先参考宏平均 F1，并结合 group 系列策略评估跨视频泛化。
"""
    (REPORTS2 / cfg["report"]).write_text(report_text, encoding="utf-8")

    summary[cfg["id"]] = {
        "best_epoch": int(best["epoch"]),
        "best_acc": float(best["val"]["accuracy"]),
        "best_f1": float(best["val"]["macro_f1"]),
        "final_f1": float(final["val"]["macro_f1"]),
    }

comparison = f"""# ST-GCN 不同划分策略结果总览（40 Epoch）

## 对比范围

本对比基于同一模型与主要超参数：
- 模型：ST-GCN
- Epoch：40
- Batch size：32
- 学习率：1e-3
- 权重衰减：1e-4
- seed：42
- AMP：开启
- 本次结果目录：runs/2

## 核心结果对比

| 划分策略 | best epoch | best val acc | best val macro F1 | final val macro F1 |
|---|---:|---:|---:|---:|
| fixed_videos（每类最少样本 video） | {summary['least_sample']['best_epoch']} | {summary['least_sample']['best_acc']:.4f} | {summary['least_sample']['best_f1']:.4f} | {summary['least_sample']['final_f1']:.4f} |
| random | {summary['random']['best_epoch']} | {summary['random']['best_acc']:.4f} | {summary['random']['best_f1']:.4f} | {summary['random']['final_f1']:.4f} |
| stratified | {summary['stratified']['best_epoch']} | {summary['stratified']['best_acc']:.4f} | {summary['stratified']['best_f1']:.4f} | {summary['stratified']['final_f1']:.4f} |
| group_random | {summary['group_random']['best_epoch']} | {summary['group_random']['best_acc']:.4f} | {summary['group_random']['best_f1']:.4f} | {summary['group_random']['final_f1']:.4f} |
| group_kfold (fold0) | {summary['group_kfold']['best_epoch']} | {summary['group_kfold']['best_acc']:.4f} | {summary['group_kfold']['best_f1']:.4f} | {summary['group_kfold']['final_f1']:.4f} |

## 结论解读

- 本批次新数据下，stratified 与 random 仍是最高指标区间。
- group_random 与 group_kfold(fold0) 结果一致，说明该 fold 划分与随机分组在当前 seed 下重合。
- fixed_videos 仍为压力测试场景，宏 F1 相对较低。
"""

(REPORTS2 / "REPORT_STGCN_40EP_SPLIT_COMPARISON.md").write_text(comparison, encoding="utf-8")
print("Generated 6 reports in reports/2")

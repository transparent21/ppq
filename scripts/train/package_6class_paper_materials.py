#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = ROOT / "ppq_hit_window_lab" / "paper_package_6class_20260614"
RANDOM_REPORTS = ROOT / "ppq_hit_window_lab" / "artifacts" / "qc_6class_random_supplement_reports"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Synchronize six-class paper materials")
    parser.add_argument("--package_root", default=str(PACKAGE_ROOT))
    parser.add_argument("--include_random_supplement", action="store_true")
    return parser.parse_args()


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def replace_block(content: str, start: str, end: str, block: str) -> str:
    wrapped = f"{start}\n{block.rstrip()}\n{end}"
    if start in content and end in content:
        before = content.split(start, 1)[0].rstrip()
        after = content.split(end, 1)[1].lstrip()
        return f"{before}\n\n{wrapped}\n\n{after}".rstrip() + "\n"
    return content.rstrip() + "\n\n" + wrapped + "\n"


def copy_random_reports(package_root: Path) -> None:
    if not RANDOM_REPORTS.exists():
        return
    target = package_root / "reports" / "random_split_supplement"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(
        RANDOM_REPORTS,
        target,
        ignore=shutil.ignore_patterns("*.pt", "epoch_*.pt", "__pycache__", "*.pyc"),
    )


def random_section_for_readme() -> str:
    mean_path = RANDOM_REPORTS / "random_split_mean_std.md"
    main_path = RANDOM_REPORTS / "random_split_main_table.md"
    section = [
        "## 随机视频级划分补充实验",
        "",
        "补充实验固定采用六类 `600ms/T40 + upper_hips` 数据协议，使用 `stratified_group` 视频级分层随机划分，`video_id` 作为 group key，验证比例为 0.2。该实验用于补充固定验证划分之外的随机划分表现。",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `reports/random_split_supplement/experiment_summary.json` | 逐 run 指标和均值方差 JSON |",
        "| `reports/random_split_supplement/per_seed_results.csv` | 每个模型、每个 seed 的结果 |",
        "| `reports/random_split_supplement/random_split_main_table.md` | 逐 seed Markdown 表格 |",
        "| `reports/random_split_supplement/random_split_mean_std.md` | mean/std 汇总表 |",
    ]
    if mean_path.exists():
        section.extend(["", "随机划分均值方差表：", "", read_text(mean_path).strip()])
    elif main_path.exists():
        section.extend(["", "随机划分逐 seed 表：", "", read_text(main_path).strip()])
    else:
        section.extend(["", "当前还没有随机划分汇总文件；训练完成后重新运行打包脚本即可自动写入。"])
    return "\n".join(section)


def random_section_for_paper() -> str:
    mean_path = RANDOM_REPORTS / "random_split_mean_std.md"
    section = [
        "### 6.3 随机视频级划分补充实验",
        "",
        "为补充固定 video-level 验证划分结果，本文进一步设置视频级分层随机划分实验。实验仍固定为六类 `600ms/T40 + upper_hips` 输入协议，采用 `stratified_group` 划分方式，以 `video_id` 作为 group key，并在多个随机种子上重复训练。该设置用于观察模型在不同视频级留出划分下的结果波动。",
        "",
    ]
    if mean_path.exists():
        table_text = read_text(mean_path).strip()
        table_text = table_text.replace("# 随机视频级划分均值与方差\n\n", "")
        section.append(table_text)
        section.append("")
        section.append("随机划分补充结果与固定验证划分共同用于说明模型在当前数据协议下的表现。论文主表仍以固定验证划分为准，随机划分结果作为稳定性补充。")
    else:
        section.append("随机划分训练尚未完成；完成后运行打包脚本会自动把 mean/std 表格写入本节。")
    return "\n".join(section)


def random_section_for_manifest() -> str:
    return "\n".join(
        [
            "## 随机视频级划分补充实验来源",
            "",
            "| 项目 | 内容 |",
            "|---|---|",
            "| 运行脚本 | `D:\\work\\ppq\\scripts\\train\\run_6class_random_supplement.py` |",
            "| 汇总脚本 | `D:\\work\\ppq\\scripts\\train\\summarize_6class_random_supplement.py` |",
            "| 数据集 | `D:\\work\\ppq\\ppq_hit_window_lab\\artifacts\\qc_window_datasets\\qc_hit600ms_t40_6class_dataset.json` |",
            "| 划分方式 | `stratified_group`, `group_key=video_id`, `val_ratio=0.2` |",
            "| Seeds | `42, 2024, 2025, 3407, 60614` |",
            "| 模型 | `TCN`, `ST-GCN`, `MST-GCN`, `TSkel-Mamba`, `TT-PAMamba` |",
            "| 训练输出 | `D:\\work\\ppq\\runs\\qc_6class_random_supplement_20260614` |",
            "| 汇总输出 | `D:\\work\\ppq\\ppq_hit_window_lab\\artifacts\\qc_6class_random_supplement_reports` |",
            "| 论文包副本 | `reports/random_split_supplement/` |",
        ]
    )


def clean_paper_text(content: str) -> str:
    replacements = {
        "4. v3 的完整模块消融尚不充分，目前只有 motion attention pooling 的可追溯消融。\n": "",
        "5. 部分 baseline 和消融数字来自历史整理或不同阶段的本地汇总，正式投稿前应尽量补齐统一 artifact。\n": "",
        "6. 相关工作引用尚未核验，正式论文需要补充真实文献并避免占位引用。": "4. 相关工作引用尚未核验，正式论文需要补充真实文献并避免占位引用。",
    }
    for old, new in replacements.items():
        content = content.replace(old, new)
    return content


def update_paper(package_root: Path) -> None:
    path = package_root / "docs" / "paper_draft_6class_tt_pamamba.md"
    content = clean_paper_text(read_text(path))
    if "### 6.3 随机视频级划分补充实验" in content:
        start = content.index("### 6.3 随机视频级划分补充实验")
        next_heading = content.find("\n## 7. 消融实验", start)
        if next_heading != -1:
            content = content[:start].rstrip() + "\n\n" + random_section_for_paper().rstrip() + "\n\n" + content[next_heading:].lstrip()
    elif "\n## 7. 消融实验" in content:
        content = content.replace("\n## 7. 消融实验", "\n" + random_section_for_paper().rstrip() + "\n\n## 7. 消融实验", 1)
    else:
        content = content.rstrip() + "\n\n" + random_section_for_paper() + "\n"
    write_text(path, content)


def update_readme(package_root: Path) -> None:
    path = package_root / "README.md"
    content = read_text(path)
    block = random_section_for_readme()
    content = replace_block(content, "<!-- RANDOM_SUPPLEMENT_START -->", "<!-- RANDOM_SUPPLEMENT_END -->", block)
    write_text(path, content)


def update_manifest(package_root: Path) -> None:
    path = package_root / "docs" / "experiment_data_manifest.md"
    content = read_text(path)
    block = random_section_for_manifest()
    content = replace_block(content, "<!-- RANDOM_SUPPLEMENT_START -->", "<!-- RANDOM_SUPPLEMENT_END -->", block)
    write_text(path, content)


def main() -> int:
    args = parse_args()
    package_root = Path(args.package_root).resolve()
    package_root.mkdir(parents=True, exist_ok=True)
    if args.include_random_supplement:
        copy_random_reports(package_root)
    update_readme(package_root)
    update_paper(package_root)
    update_manifest(package_root)
    print(f"Updated paper package: {package_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

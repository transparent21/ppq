# 验证: delete_video_samples.py (2026-05-05)

## 目的
删除视频 ID 为 063、095、105 的所有数据集资产，并重建数据集索引。

## 命令
```bash
python scripts/build_dataset/delete_video_samples.py --video_ids 063,095,105 --dry_run
python scripts/build_dataset/delete_video_samples.py --video_ids 063,095,105
```

## 结果
- Dry-run 会列出 videos/、hit_docs/、frames/segments/ 以及映射条目中的目标。
- 实际运行会删除这些资产，并更新 segment_label_map.json。
- 重新生成 dataset.json 和 dataset_summary.json。

## 关键输出（实际运行）
- 删除视频文件、击球文件和 063/095/105 的 segments。
- segment_label_map.json: removed=3, remaining=88。
- 数据集刷新后样本数: samples=2507。

## 下次复现
1. 修改命令中的目标 video_id。
2. 先运行 dry-run，确认路径和目标文件。
3. 运行实际删除命令，确认数据集样本数变化。

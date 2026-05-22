# 使用指南：新增数据集 / QC 脚本 (2026-05-05)

本指南说明 2026-05-05 新增的辅助脚本，以及如何复现验证流程。

## 环境
用于骨架生成的 Python 环境：
```bash
D:\opt\module\software\anaconda\envs\openmmlab\python.exe
```

## 1) 删除完整视频样本
删除原始视频文件、击球文档、segments 文件夹，并移除映射条目，最后重建数据集索引。

```bash
python scripts/build_dataset/delete_video_samples.py --video_ids 063,095,105 --dry_run
python scripts/build_dataset/delete_video_samples.py --video_ids 063,095,105
```

可选参数：
- `--skip_dataset`：不重建 dataset.json / dataset_summary.json
- `--keep_points`：保留 datatemp_points_used.json 中的点位条目

验证记录：
- scripts/build_dataset/VALIDATION_DELETE_VIDEO_SAMPLES_20260505.md

## 2) 删除 skeleton JSON 范围
删除某个视频指定段的 skeleton_sequence.json 文件。

```bash
python scripts/build_dataset/delete_skeleton_json_range.py --video_id 103 --start 30 --end 33 --dry_run
python scripts/build_dataset/delete_skeleton_json_range.py --video_id 103 --start 30 --end 33
```

验证记录：
- scripts/build_dataset/VALIDATION_DELETE_SKELETON_JSON_RANGE_20260505.md

## 3) 重新生成缺失骨架 JSON
重新生成缺失或损坏的 skeleton_sequence.json 文件。

```bash
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/run_missing_skeleton_pipeline.py --video_ids 103
```

默认使用 datatemp_points_used.json。若需要重新打点且不影响原文件，请使用 local 模式：
```bash
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/run_missing_skeleton_pipeline.py --video_ids 103 --point_map_mode local
```

验证记录：
- scripts/build_dataset/VALIDATION_RUN_MISSING_SKELETON_PIPELINE_20260505.md

## 4) 全量 QC（动态可播放 HTML）
为指定视频生成所有片段的动态 QC 报告，并生成可播放 HTML 页面。

```bash
python scripts/quality_check/run_qc_full_pipeline.py --video_ids 103 --max_frames_per_action 10
```

打开 HTML：
- reports/skeleton_qc/<run_id>/index_full.html

验证记录：
- scripts/quality_check/VALIDATION_RUN_QC_FULL_PIPELINE_20260505.md

## 5) Datatemp ID 分配更新（行为说明）
Datatemp 入口现在优先填补最小未使用 ID。如果某个 ID 在磁盘上存在但未出现在 segment_label_map.json 中，会发出警告并跳过该 ID，避免冲突。

相关脚本：
- scripts/build_dataset/run_datatemp_pipeline.py

---

# 复现完整验证流程 (2026-05-05)

1. 删除视频 063/095/105（先 dry-run 再实际运行）：
```bash
python scripts/build_dataset/delete_video_samples.py --video_ids 063,095,105 --dry_run
python scripts/build_dataset/delete_video_samples.py --video_ids 063,095,105
```

2. 删除视频 103 的 skeleton JSON 范围：
```bash
python scripts/build_dataset/delete_skeleton_json_range.py --video_id 103 --start 30 --end 33 --dry_run
python scripts/build_dataset/delete_skeleton_json_range.py --video_id 103 --start 30 --end 33
```

3. 使用 openmmlab 环境重新生成缺失骨架 JSON：
```bash
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/run_missing_skeleton_pipeline.py --video_ids 103
```

如需重新打点且不影响 datatemp_points_used.json：
```bash
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/run_missing_skeleton_pipeline.py --video_ids 103 --point_map_mode local
```

4. 为视频 103 生成全量 QC 报告：
```bash
python scripts/quality_check/run_qc_full_pipeline.py --video_ids 103 --max_frames_per_action 10
```

5. 打开报告：
- reports/skeleton_qc/<run_id>/index_full.html

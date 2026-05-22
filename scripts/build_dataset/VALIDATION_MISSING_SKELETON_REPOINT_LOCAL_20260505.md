# 验证: run_missing_skeleton_pipeline.py 重新打点（local 模式）(2026-05-05)

## 目的
删除 103 的 0030-0033 段 skeleton_sequence.json 后，使用 local 点位文件重新打点并生成骨架，不影响 datatemp_points_used.json。

## 命令
```bash
python scripts/build_dataset/delete_skeleton_json_range.py --video_id 103 --start 30 --end 33
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/run_missing_skeleton_pipeline.py --video_ids 103 --point_map_mode local
```

## 关键交互
- 脚本弹出缺失段 103_0030 的第一帧图片，按提示点击目标点位。

## 结果
- 重新生成 103_0030..103_0033 的 skeleton_sequence.json。
- 使用 local 点位文件记录：ppq_tcn_dataset/annotations/missing_skeleton_points_used.json。
- 数据集索引刷新完成。

## 关键输出
- [POINT] click target for video 103: .../103_0030/frame_002965.png
- [SKELETON] generated: 4
- [DATASET] refreshed: samples=2507

## 下次复现
1. 先删除目标段 skeleton_sequence.json。
2. 使用 openmmlab 环境运行 missing skeleton 脚本并选择 --point_map_mode local。
3. 按提示点击第一帧进行打点。

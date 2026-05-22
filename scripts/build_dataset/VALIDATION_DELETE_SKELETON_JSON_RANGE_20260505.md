# 验证: delete_skeleton_json_range.py (2026-05-05)

## 目的
删除视频 103 的 0030-0033 段的 skeleton_sequence.json 文件。

## 命令
```bash
python scripts/build_dataset/delete_skeleton_json_range.py --video_id 103 --start 30 --end 33 --dry_run
python scripts/build_dataset/delete_skeleton_json_range.py --video_id 103 --start 30 --end 33
```

## 结果
- Dry-run 确认了 4 个目标 JSON 文件。
- 实际运行删除了 103_0030..103_0033 的 skeleton_sequence.json。

## 关键输出（实际运行）
- deleted=4，missing=0

## 下次复现
1. 根据需要调整 --video_id 和 --start/--end。
2. 先运行 --dry_run 进行检查。
3. 运行实际删除后，确认 deleted 数量。

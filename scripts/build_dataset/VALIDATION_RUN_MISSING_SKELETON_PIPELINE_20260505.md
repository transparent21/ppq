# 验证: run_missing_skeleton_pipeline.py (2026-05-05)

## 目的
在删除 103 的 0030-0033 段后，重新生成缺失的 skeleton_sequence.json 文件。

## 命令
```bash
python scripts/build_dataset/run_missing_skeleton_pipeline.py --video_ids 103
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/run_missing_skeleton_pipeline.py --video_ids 103
```

## 结果
- 扫描发现 4 个缺失段：103_0030..103_0033。
- 第一次运行因缺少依赖 torch 失败。
- 使用 openmmlab 环境重新运行成功，重新生成了 4 个 JSON 文件。

## 错误（第一次尝试）
```
ModuleNotFoundError: No module named 'torch'
```

## 关键输出（成功运行）
- generated: 4
- dataset refreshed: samples=2507, missing_skeleton_files=1

## 下次复现
1. 使用上述 openmmlab Python 环境路径，或确保当前环境已安装 torch。
2. 重新运行命令。
3. 确认输出中出现 [SKELETON] generated 数量和数据集刷新信息。

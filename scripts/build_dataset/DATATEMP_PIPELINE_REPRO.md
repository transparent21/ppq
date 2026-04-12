# Datatemp 数据注入与骨架构建复现手册

本文档记录本次实际执行流程，并给出下次快速复现的最短路径。

## 1. 目标

把 Datatemp 新样本一键注入到标准数据结构，并完成以下全流程：

1. 新视频续编号注入到 `ppq_tcn_dataset/raw_data/videos`
2. 对应 hits 文档注入到 `ppq_tcn_dataset/raw_data/hit_docs`
3. 按每次击球抽帧窗口导出 segment（默认前 5 后 4，共 10 帧）
4. 逐视频先交互选点（point_first），再批量骨架生成
5. 刷新全量 `dataset.json` 与 `dataset_summary.json`

## 2. 本次环境与入口

本次使用解释器：

`D:\opt\module\software\anaconda\envs\openmmlab\python.exe`

一体化入口脚本：

`scripts/build_dataset/run_datatemp_pipeline.py`

## 3. Datatemp 准备规则

目录要求：

1. `Datatemp/<label_name>/` 下放视频文件（mp4/mov/avi/mkv/wmv/flv/m4v）
2. 推荐在同目录放 `视频同名_hits.txt`
3. `label_name` 必须存在于 `ppq_tcn_dataset/annotations/label_map.json`

说明：

1. 没有 hits 的视频会被导入并分配 ID，但会在抽帧阶段跳过
2. 导入计划会写入 `ppq_tcn_dataset/annotations/datatemp_pipeline_plan.json`

## 4. 先做安全预演（推荐）

```powershell
& "D:\opt\module\software\anaconda\envs\openmmlab\python.exe" scripts/build_dataset/run_datatemp_pipeline.py --dry_run --datatemp_root Datatemp
```

你会看到即将创建的 video_id 列表与计划文件，不会改动数据。

## 5. 正式一键执行（完整流程）

```powershell
& "D:\opt\module\software\anaconda\envs\openmmlab\python.exe" scripts/build_dataset/run_datatemp_pipeline.py --datatemp_root Datatemp --strategy point_first --interactive_point --pre_frames 5 --post_frames 4 --include_hands --include_missing
```

执行时会发生：

1. 自动续号并注入 assets
2. 自动抽帧
3. 逐视频弹窗让你点击目标人物
4. 自动写骨架 JSON
5. 自动刷新全量 dataset 索引

## 6. 交互点选操作要点

弹窗阶段每个新 video_id 会要求点一次：

1. 鼠标左键点击目标人物位置
2. Enter 确认
3. Esc 或 Q 取消

点位结果会保存到：

`ppq_tcn_dataset/annotations/datatemp_points_used.json`

## 7. 本次实跑记录（2026-04-11）

本次导入 video_id：

`027` 到 `041`

抽帧阶段已记录完成（日志可见）：

1. 027: 28 segments, 280 frames
2. 028: 14 segments, 140 frames
3. 029: 12 segments, 118 frames
4. 030: 18 segments, 180 frames
5. 031: 10 segments, 100 frames
6. 032: 9 segments, 90 frames
7. 033: 5 segments, 50 frames
8. 034: 4 segments, 40 frames
9. 035: 25 segments, 250 frames
10. 036: 22 segments, 220 frames
11. 037: 41 segments, 410 frames
12. 038: 5 segments, 50 frames
13. 039: 4 segments, 40 frames
14. 040: 20 segments, 199 frames
15. 041: 12 segments, 120 frames

## 8. 快速查看进度（可选）

查看各新视频骨架完成数：

```powershell
& "D:\opt\module\software\anaconda\envs\openmmlab\python.exe" -c "from pathlib import Path
root=Path('ppq_tcn_dataset/raw_data/frames/segments')
videos=['027','028','029','030','031','032','033','034','035','036','037','038','039','040','041']
count=0
total=0
for vid in videos:
 p=root/vid
 segs=[d for d in p.iterdir() if d.is_dir()] if p.exists() else []
 total += len(segs)
 done=sum(1 for d in segs if (d/'skeleton_sequence.json').exists())
 count += done
 print(vid, done, '/', len(segs))
print('TOTAL', count, '/', total)"
```

## 9. 下次最快复现模板

仅需两步：

1. 把新数据放进 `Datatemp/<label_name>/`（视频 + hits）
2. 执行第 5 节的一条命令

## 10. 常见问题

1. 报 `ModuleNotFoundError: torch`
   - 必须使用 openmmlab 环境解释器运行

2. 骨架阶段没有开始
   - 通常在等待你完成交互点选窗口

3. 重复注入
   - 再次执行会继续分配新 ID，不会覆盖旧数据
   - 建议先 `--dry_run` 检查

4. 想只刷新索引
   - 可单独运行：
   - `D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/build_dataset_annotations.py --include_missing`

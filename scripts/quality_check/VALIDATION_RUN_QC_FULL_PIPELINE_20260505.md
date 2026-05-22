# 验证: run_qc_full_pipeline.py (2026-05-05)

## 目的
为视频 103 的所有片段生成动态全量 QC 报告。

## 命令
```bash
python scripts/quality_check/run_qc_full_pipeline.py --video_ids 103 --max_frames_per_action 10
```

## 结果
- 生成了 samples.json 和 sampling_summary.json。
- 生成了 frame_policy=all 的 render_manifest.json。
- 生成了可播放的动态 HTML 页面。

## 输出位置
- reports/skeleton_qc/full_20260505_122854/index_full.html

## 关键输出
- total_samples=40
- ok_rows=360 / total_rows=364

## 下次复现
1. 调整 --video_ids 和 --max_frames_per_action。
2. 打开输出文件夹中的 index_full.html。

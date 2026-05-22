# Skeleton Quality Check

本目录用于做骨架数据质检：
1. 按 `video_id` 抽样动作段（默认每个视频 5 段，5 等分）
2. 将 `skeleton_sequence.json` 的骨架叠加回真实帧图
3. 生成 `index.html` + `results.csv`，支持下次继续人工复查

## 产物目录

默认输出在：

- `reports/skeleton_qc/{run_id}/samples.json`
- `reports/skeleton_qc/{run_id}/sampling_summary.json`
- `reports/skeleton_qc/{run_id}/images/*.jpg`
- `reports/skeleton_qc/{run_id}/render_manifest.json`
- `reports/skeleton_qc/{run_id}/results.csv`
- `reports/skeleton_qc/{run_id}/index.html`

## 一键执行（推荐）

```bash
D:\opt\module\software\anaconda\python.exe scripts/quality_check/run_qc_pipeline.py --all_videos --per_video 5 --frame_policy middle --resume
```

### 只检查指定视频

```bash
D:\opt\module\software\anaconda\python.exe scripts/quality_check/run_qc_pipeline.py --video_ids 001,002,010 --per_video 5 --frame_policy middle --resume
```

## 续检机制

- 使用相同 `--run_id` 再次执行并带 `--resume`
- 已填写的 `results.csv` 中 `review_status/issue_type/note` 会保留
- 新增样本会自动补进来

## 手工复查建议

- 先筛查 `results.csv` 里 `render_ok=false` 的行，排除数据缺失
- 在 `index.html` 按 `video_id` 分组看，优先看动作边界段（第一段和最后一段）
- 标注建议：
  - `review_status`: `pass` / `fail` / `uncertain`
  - `issue_type`: `wrong_person` / `joint_shift` / `missing_joints` / `frame_mismatch` / `other`

# scripts 使用总览

本目录放的是数据构建、数据打包、模型训练的命令行脚本。

## 子目录

- [build_dataset](build_dataset/README.md): 构建训练/验证数据标注、从击球标注抽帧分段、生成骨架序列
- [package](package/README.md): 打包数据集与可视化检查包（zip）
- [train](train/README.md): 训练与评估骨架动作分类模型
- [quality_check](quality_check/README.md): 骨架抽样质检（叠加回真实帧、HTML总览、可续检）

## 骨架质检入口（新增）

在项目根目录执行：

```bash
D:\opt\module\software\anaconda\python.exe scripts/quality_check/run_qc_pipeline.py --all_videos --per_video 5 --frame_policy middle --resume
```

只检查指定视频：

```bash
D:\opt\module\software\anaconda\python.exe scripts/quality_check/run_qc_pipeline.py --video_ids 001,002,010 --per_video 5 --frame_policy middle --resume
```

## Datatemp 一体化入口（新增）

当你有一批新样本放在 `Datatemp/` 下时，建议直接使用:

```bash
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/run_datatemp_pipeline.py --datatemp_root Datatemp --strategy point_first --interactive_point --pre_frames 5 --post_frames 4 --include_hands --include_missing
```

该命令会自动完成: 续编号导入、hits 同步、按 hit 抽帧、点位驱动骨架提取、全量 dataset 索引刷新。

## 推荐执行顺序（在项目根目录）

1. 构建/更新标注: 进入 `build_dataset` 流程
2. 训练模型: 进入 `train` 流程
3. 需要共享数据时打包: 进入 `package` 流程

## 环境准备

在运行脚本前，先确保 Python 环境里已安装依赖（尤其是 `torch`）：

```bash
pip install -r requirements.txt
```

你当前终端里曾出现 `ModuleNotFoundError: No module named 'torch'`，如果你使用 conda，请先激活包含 torch 的环境后再运行脚本。

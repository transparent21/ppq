# ST-GCN 固定划分训练报告

## 目标

完成一次可复现的仅使用 body 骨架的动作分类实验。验证集采用固定划分：每个类别都选取该类样本数最少的 video_id 作为验证视频。

## 划分方式

验证集计划由以下文件生成：
- `ppq_tcn_dataset/annotations/dataset_summary.json`
- `ppq_tcn_dataset/annotations/segment_label_map.json`
- `ppq_tcn_dataset/annotations/dataset.json`
- `ppq_tcn_dataset/annotations/label_map.json`

选择规则：
- 对每个类别，只在属于该类的 video_id 中，选择样本数最少的那个。
- 若并列，则按 video_id 升序选择。
- 全程按 video_id 划分，避免样本泄漏。

本次选出的验证视频如下：
- 0 backhand-block: `022`，9 个样本
- 1 backhand-flick: `020`，28 个样本
- 2 backhand-topspin: `019`，16 个样本
- 3 forehand-drive: `024`，45 个样本
- 4 forehand-flick: `025`，15 个样本
- 5 forehand-lob: `026`，37 个样本
- 6 forehand-topspin: `023`，30 个样本

验证计划文件：
- `ppq_tcn_dataset/annotations/validation_least_sample_plan.json`

## 训练设置

执行命令：

```bash
python scripts/run_stgcn_least_sample_fixed_split.py --amp
```

实际训练配置：
- 模型：ST-GCN
- Epoch：40
- Batch size：32
- 学习率：1e-3
- 权重衰减：1e-4
- 随机种子：42
- 序列长度：48
- 置信度阈值：0.2
- 去重：开启
- AMP：在 CUDA 可用时开启

输出目录：
- `runs/skeleton_action_stgcn_least_sample_fixed_40ep`

数据划分统计：
- 训练集样本数：1048
- 验证集样本数：180
- 训练集标签分布：`{0: 159, 1: 102, 2: 186, 3: 375, 4: 72, 5: 77, 6: 77}`
- 验证集标签分布：`{0: 9, 1: 28, 2: 16, 3: 45, 4: 15, 5: 37, 6: 30}`

## 结果

最佳验证轮次：第 1 轮

最佳指标：
- 验证集准确率：0.4722
- 验证集宏平均 F1：0.3339
- 验证集损失：1.9675

最终轮次指标：
- 验证集准确率：0.3167
- 验证集宏平均 F1：0.1633
- 验证集损失：4.0561

最佳混淆矩阵：

```text
true\pred,0,1,2,3,4,5,6
0,0,0,0,0,9,0,0
1,0,4,7,4,13,0,0
2,0,0,6,0,10,0,0
3,0,0,0,43,0,2,0
4,0,0,0,0,15,0,0
5,2,0,4,14,0,17,0
6,0,0,0,30,0,0,0
```

第 1 轮的各类别表现：
- 类别 0：F1 0.0000，support 9
- 类别 1：F1 0.2500，support 28
- 类别 2：F1 0.3636，support 16
- 类别 3：F1 0.6324，support 45
- 类别 4：F1 0.4839，support 15
- 类别 5：F1 0.6071，support 37
- 类别 6：F1 0.0000，support 30

## 分析

这个划分是刻意偏难的，因为每个类别的验证视频都是该类样本数最少的那个。它非常适合做泛化压力测试，但也会放大训练集和验证集之间的分布偏移。

主要观察：
- 训练集收敛很快，随后明显过拟合。训练宏 F1 到最后已经接近 0.99，但验证宏 F1 在第 1 轮后迅速下降。
- 最优 checkpoint 出现在第 1 轮，说明如果继续用这个固定划分训练，实际项目里必须配合早停。
- 类别 3 始终最容易；类别 0 和类别 6 在验证集中最弱，在最佳轮次里召回率都是 0。
- 混淆矩阵显示，多个 backhand 类别被强烈混到类别 4 和类别 3，说明这个最小样本固定划分同时暴露了动作相似性和样本不足的问题。

结论：
- 在这个任务上，准确率不如宏平均 F1 有意义，因为验证集较小，而且类别平衡只是在 video 级别成立，不是在样本级别成立。
- 这种固定划分是可复现且避免泄漏的，但它不代表真实部署场景的平均性能，更像是一种压力测试。

## 超参数建议

针对当前数据规模和类别不平衡，我建议两套配置：

### 快速验证配置
- Batch size：32
- 学习率：1e-3
- 权重衰减：1e-4
- Epoch：20 到 25
- 早停耐心：5
- 类别权重：开启
- 加权采样：可选，建议对比一次

### 更稳健的配置
- Batch size：16 或 32，视显存而定
- 学习率：5e-4 到 1e-3
- 权重衰减：1e-4 到 5e-4
- Epoch：30 到 50，并配合早停
- Label smoothing：0.05
- 时序长度：优先保持 48，也可以尝试 64
- 若少数类召回率仍接近 0，可尝试加权采样或 focal loss

补充建议：
- 保持类别权重损失开启。
- 在验证宏 F1 上加早停。
- 在下结论前，把这个固定划分与 group-stratified 划分做一次对照。
- 如果继续用 ST-GCN，建议适当降低学习率并增强正则化；如果想要小数据下更稳的基线，也建议同时比较 TCN。

## 可复现性说明

- 验证计划文件：`ppq_tcn_dataset/annotations/validation_least_sample_plan.json`
- 运行清单：`runs/skeleton_action_stgcn_least_sample_fixed_40ep/run_manifest.json`
- 训练历史：`runs/skeleton_action_stgcn_least_sample_fixed_40ep/history.json`
- 最佳模型：`runs/skeleton_action_stgcn_least_sample_fixed_40ep/best.pt`

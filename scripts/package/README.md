# package 使用说明

本目录脚本用于把数据打成 zip，方便传输、备份、评审。

## 在项目中的作用

- 产出一个排除大文件（原视频、分段图片）的轻量数据包
- 产出每个视频首个分段的图片包，用于快速人工抽检

## 脚本说明

### 1) package_dataset.py

用途: 打包 `ppq_tcn_dataset`，并自动排除:

- `raw_data/videos/` 下视频文件
- `raw_data/frames/segments/` 下图片文件

这可以显著减小包体积，同时保留标注与骨架 json。

常用命令（项目根目录执行）:

```bash
python scripts/package/package_dataset.py
```

常用参数:

- `--dest`: 输出 zip 路径（默认 `ppq_tcn_dataset_nolarge.zip`）
- `--dry-run`: 仅统计包含/排除数量

示例:

```bash
python scripts/package/package_dataset.py --dry-run
python scripts/package/package_dataset.py --dest artifacts/ppq_tcn_dataset_nolarge.zip
```

### 2) package_first_segment_images.py

用途: 对每个 `video_id` 仅打包第一个 segment 的图片，输出一个 zip。

默认输入目录:

- `ppq_tcn_dataset/raw_data/frames/segments`

默认输出目录:

- `ppq_tcn_dataset/annotations/first_segment_zips`

常用命令:

```bash
python scripts/package/package_first_segment_images.py
```

常用参数:

- `--segments_root`: 分段根目录
- `--out_dir`: zip 输出目录

示例:

```bash
python scripts/package/package_first_segment_images.py --out_dir artifacts/first_segment_zips
```

## 什么时候用

- 你要给别人发送标注与骨架数据，但不想传超大原始视频时: 用 `package_dataset.py`
- 你要让标注人员快速检查切段质量时: 用 `package_first_segment_images.py`

# 遥感图块清晰比例预测 · 模型训练与验证数据

本项目模拟卫星在回传容量有限时优先发送地表更清晰的影像。模型只读一张 RGB 图，输出一个 0 到 1 的分数。预测为 0.8 表示预计有效区域中有 80% 被标为清晰。回传时按预测分数从高到低排序。

## 数据怎么用

- train.csv 对应 train/ 下的 800 个图块，用于训练。
- validation.csv 对应 validation/ 下的 200 个图块，用于选模型、调参数和比较误差。
- 每行用 id 对应两个文件。id 后加 _RGB.npy 得到输入文件名，加 _mask.png 得到人工标注文件名。
- 训练目标直接取 clear_ratio。人工标注、云量、地点和文件名只用于核对或分析，均不作为模型特征。

三个集合取自 CloudSEN12-high 官方 train 分区。项目按原始文件顺序分段抽样，固定随机种子 20261202，以连续 20 个图块为一批分配集合，并检查同一 ROI（拍摄地点编号）只出现在一个集合。另有 200 个测试图块位于 test/，清单为 test.csv，仅用于最终评估，不用于训练或调参。请沿用现有划分。

## 读取第一张图

在“数据集”目录中运行，依赖 Python 和 NumPy。

```python
import csv
from pathlib import Path
import numpy as np

split = "train"  # 验证时改为 "validation"，测试时改为 "test"
with open(f"{split}.csv", encoding="utf-8-sig", newline="") as f:
    samples = list(csv.DictReader(f))

sample = samples[0]
rgb = np.load(Path(split) / (sample["id"] + "_RGB.npy"))
target = float(sample["clear_ratio"])
print(rgb.shape, rgb.dtype, target)
```

## 输入和参考分数

RGB 原图为 509 × 509 × 3 的 int16 数组，最后一维依次为 Sentinel-2 L1C 的 B4、B3、B2。已裁掉外围填充，保留原始波段数值。训练前转为浮点数，按遥感波段的数值范围缩放。请记录缩放、裁剪、归一化和输入尺寸，供开发板复用。若用数据估计归一化参数，只统计训练集。

人工标注为单通道 PNG。0 表示清晰，1 表示厚云，2 表示薄云，3 表示云影。统计时排除 RGB 三个通道同时为零的像素。有效区域内标为 0 的像素数除以有效像素数，即 clear_ratio。若做随机裁剪，需要用相同裁剪区域的标注重新计算分数。

清单中 valid 是有效像素数，thick、thin、shadow 分别是有效区域内厚云、薄云、云影的像素数。rgb_bytes 是 RGB 文件字节数。split 是项目分组，roi 是地点，row 是官方训练文件中从 0 开始的行号，cloud 是源数据的云量类别。

## 模型交接

建议先报告验证集平均绝对误差（预测比例与参考比例的差取绝对值，再求平均）。交接模型权重、预处理步骤和逐图预测清单，清单列名用 id、pred_clear_ratio。评估同学据此比较相同回传预算下收到的清晰像素总数。

## 来源与许可

数据由 César Aybar 等人发布。本项目提取 RGB 波段和人工标注、去除外围填充、重新分组并计算清晰比例。数据使用 CC BY-NC 4.0 许可，分享时请署名、保留许可链接、注明修改，并遵守非商业用途限制。

[CloudSEN12-high 原始数据](https://huggingface.co/datasets/csaybar/CloudSEN12-high) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

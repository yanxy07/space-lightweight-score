# 典型误判与失效模式（独立文件夹）

> 对应方案 5.2-5「典型错例与说明」、第 6 节「至少整理一个可展示的典型误判样例并说明原因」。
> 面向报告，不是给板卡同学的交付物（那份在 `../handoff_board/`）。

## 内容

| 文件 | 说明 |
|---|---|
| `典型误判说明.md` | **主文档**：方法、遮挡类别权重回归、误差分组画像、4 个案例、与规则的同源失效对照、局限 |
| `failure_cases.png` | 4 个案例图（上行原图，下行人工标注叠加），每张标了真值/预测/误差 |
| `failure_analysis.json` | 全部数字（权重系数、相关性、案例明细），便于贴进报告表格 |

## 30 秒结论

| | 厚云 a | 薄云 b | 云影 c |
|---|---|---|---|
| 人工标注口径 | 1.00 | 1.00 | 1.00 |
| MobileNetV3-Small | 1.09 | 0.84 | **0.66** |
| 亮度规则 | 0.92 | **0.28** | **0.05** |

> 拟合 `预测 ≈ 1 − a·厚云 − b·薄云 − c·云影`。系数 0 = 完全没把这类遮挡算进去。
> **模型不是会了新东西，而是把规则漏掉的薄云和云影补上了**（0.28→0.84、0.05→0.66）。

## 复现

```powershell
$py = "C:\Users\lenovo\AppData\Local\Programs\Python\Python312\python.exe"
& $py model\failure_analysis.py            # 默认输出到本文件夹
# 换一份预测清单对比别的权重/规则：
& $py model\failure_analysis.py --pred model\runs\validation_pred_ens5.csv
```

## 与其它文件夹的关系

- 数字来源：`../model/runs/validation_pred_seed3_via_predict.csv`（模型 + 规则两套预测）
- 主指标与消融：`../report_assets/01_结果总表.md`
- 图表素材：`../report_assets/figures/fig04_occlusion_weights.png`（本分析的图形版）
- 交付包：`../handoff_board/`

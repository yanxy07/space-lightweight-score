# Xavier NX 板端验证

本目录记录 MobileNetV3-Small（seed3）在 Jetson Xavier NX 上的清晰比例预测结果。测试使用 ONNX Runtime 1.19.2、CPU FP32、batch=1 和 `MODE_15W_6CORE` 功耗模式。

|文件|内容|
|---|---|
|[板端验证记录.md](./板端验证记录.md)|实验环境、数值一致性、独立测试集精度、性能和功耗测量方法。|
|[test_pred_model.csv](./test_pred_model.csv)|200 张测试图块的板端预测。列为 `id`、`pred_clear_ratio`（模型）和 `pred_rule`（亮度规则，阈值 1,650 DN）。|

## 主要结果

|指标|结果|
|---|--:|
|与 PC 参考结果的最大绝对差|1.476 × 10⁻⁶，两种输入路径均通过自检|
|独立测试集 MAE|模型 11.09 个百分点，亮度规则 31.92 个百分点|
|纯推理 / 端到端耗时（中位数）|12.72 / 31.98 ms/图|
|进程峰值常驻内存|68.9 MiB|
|模块输入平均功率|空闲 4.286 W，持续处理 7.088 W|
|估算单图能耗|模块输入 201.6 mJ/图，相对空闲增量 79.7 mJ/图|

通过 `id` 将预测结果与测试清单对齐，即可复核 MAE，或在相同字节预算下比较不同排序所回传的清晰像素量。实验使用提交 `38e9e2b` 中的 [模型交付包](https://github.com/yanxy07/space-lightweight-score/blob/38e9e2bffbdcdcb9df2bf77ec944f8473269aad3/handoff_board_v1.zip) 和 [测试清单](https://github.com/yanxy07/space-lightweight-score/blob/38e9e2bffbdcdcb9df2bf77ec944f8473269aad3/%E6%95%B0%E6%8D%AE%E9%9B%86/test.csv)。
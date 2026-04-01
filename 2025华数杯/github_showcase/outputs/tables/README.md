# tables 子目录说明

存放可复现结果数据：

- `data_with_predictions.csv`: 原始样本 + 代理预测 + 残差。
- `surrogate_coefficients.csv`: 二次代理模型系数。
- `surrogate_metrics.json`: 训练+交叉验证指标。
- `ga_history.csv`: 遗传算法逐代历史。
- `factor_main_effects.csv`: 各因素主效应强度。
- `factor_interactions.csv`: 因素两两交互强度。
- `partial_dependence.csv`: 三变量部分依赖曲线数据。
- `best_solution.json`: 最优解与归一化变量。
- `run_summary.json`: 运行摘要与产物路径。

这些文件可直接用于后续分析、答辩展示和附录材料。

# 3-results 目录说明

本目录用于说明结果产物的组织方式。当前主要结果由 `github_showcase/outputs` 自动生成。

## 结果资产入口

- 图像结果：[`../github_showcase/outputs/figures`](../github_showcase/outputs/figures)
- 动态封面：[`../github_showcase/outputs/gif`](../github_showcase/outputs/gif)
- 表格结果：[`../github_showcase/outputs/tables`](../github_showcase/outputs/tables)

## 关键结果文件

- 最优解：`best_solution.json`
- 代际历史：`ga_history.csv`
- 拟合指标：`surrogate_metrics.json`
- 因素分析：`factor_main_effects.csv`、`factor_interactions.csv`
- 总摘要：`run_summary.json`

## 建议

1. 对外展示时优先引用 `hs2025_process_story.gif` + `hs2025_cover.gif` + `03_response_surfaces.png`。
2. 论文附录可直接引用 `outputs/tables` 下 CSV/JSON 数据。
3. 每次模型调整后重新运行脚本，保持结果与代码同步。

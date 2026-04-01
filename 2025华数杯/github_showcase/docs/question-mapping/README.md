# 题目四问到代码模块的映射

## Q1 机理模型推导

- 机理过程拆分：蒸发、析出、布朗运动、碰撞并聚、吸收增大。
- 在本工程中将机理建模逻辑整理为统一叙事，并在 `docs/architecture/mechanism-model.md` 给出方程、参数语义与简化假设。
- 历史脚本的详细机理函数保留在上级目录原文件中，映射见 `docs/legacy-mapping`。
- 输出文件：`outputs/gif/hs2025_process_story.gif`（五阶段机理动态叙事）。

## Q2 参数求解与模型检验

- 应用模型：`src/hs2025_showcase/surrogate.py` 的二次代理模型。
- 训练指标：R2、RMSE、MAE。
- 检验指标：留一交叉验证 CV-R2、CV-RMSE、CV-MAE。
- 输出文件：`outputs/tables/surrogate_metrics.json`、`outputs/figures/01_surrogate_fit.png`。

## Q3 最优制备条件

- 优化器：`src/hs2025_showcase/optimizer.py`（向量化 GA）。
- 决策变量：温度 T、湿度 H、固含量 SC。
- 输出文件：`outputs/tables/best_solution.json`、`outputs/tables/ga_history.csv`、`outputs/figures/02_convergence.png`。

## Q4 影响因素分析与对比

- 因素分析模块：`src/hs2025_showcase/analysis.py`。
- 分析结果：主效应强度、交互效应强度、局部敏感度、部分依赖曲线。
- 输出文件：
  - `outputs/tables/factor_main_effects.csv`
  - `outputs/tables/factor_interactions.csv`
  - `outputs/tables/partial_dependence.csv`
  - `outputs/figures/04_factor_analysis.png`
  - `outputs/figures/05_partial_dependence.png`

## 端到端入口

- 一键运行：`python scripts/run_full_showcase.py`
- 总管线实现：`src/hs2025_showcase/pipeline.py`

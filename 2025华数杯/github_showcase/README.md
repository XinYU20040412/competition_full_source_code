# 2025 华数杯 A 题 | 高级可视化展示工程

<p align="center">
  <img src="outputs/gif/hs2025_process_story.gif" alt="Huashu Cup 2025 Mechanism Story" width="94%" />
</p>

<p align="center">
  <img src="outputs/gif/hs2025_cover.gif" alt="Huashu Cup 2025 Optimization Cover" width="94%" />
</p>

<p align="center">
  五阶段机理动态叙事 + 可复现优化管线 + 双 GIF 首页高级展示
</p>

## 快速导航（点击即跳转）

- 论文：[`../1-paper/2025年A题-主论文.pdf`](../1-paper/2025年A题-主论文.pdf)
- 附录（可编辑版）：[`../1-paper/附录.docx`](../1-paper/附录.docx)
- 主运行脚本：[`scripts/run_full_showcase.py`](scripts/run_full_showcase.py)
- 核心源码：[`src/hs2025_showcase`](src/hs2025_showcase)
- 机理公式文档：[`docs/architecture/mechanism-model.md`](docs/architecture/mechanism-model.md)
- 图像与动图：[`outputs/figures`](outputs/figures) / [`outputs/gif`](outputs/gif)
- 结构化结果：[`outputs/tables`](outputs/tables)

## 与题目四问的对应关系

1. 问题一（机理建模）：见 [`docs/architecture/README.md`](docs/architecture/README.md) 与 [`docs/architecture/mechanism-model.md`](docs/architecture/mechanism-model.md)，给出五阶段物理过程方程、参数语义与简化假设。
2. 问题二（参数求解与检验）：在 `surrogate.py` 输出 R2、RMSE、MAE 及留一交叉验证指标（CV-R2/CV-RMSE/CV-MAE）。
3. 问题三（最优制备条件）：`optimizer.py` 的向量化遗传算法输出最优 `T/H/SC` 与代际收敛历史。
4. 问题四（影响因素分析）：`analysis.py` 输出主效应强度、交互效应强度与部分依赖曲线，并自动出图。

## 展示资产总览

<p align="center">
  <img src="outputs/figures/03_response_surfaces.png" width="88%" alt="Response Surfaces" />
</p>

<p align="center">
  <img src="outputs/gif/hs2025_process_story.gif" width="88%" alt="Mechanism Story GIF" />
</p>

<p align="center">
  <img src="outputs/figures/04_factor_analysis.png" width="44%" alt="Factor Analysis" />
  <img src="outputs/figures/05_partial_dependence.png" width="44%" alt="Partial Dependence" />
</p>

## 一键运行

```bash
cd github_showcase
python scripts/run_full_showcase.py
```

可选参数（用于控制优化规模与封面动图质量）：

```bash
python scripts/run_full_showcase.py \
  --population-size 180 \
  --generations 160 \
  --gif-fps 16 \
  --gif-max-frames 120 \
  --seed 20260331
```

## 产出文件

- 图像：
  - `outputs/figures/01_surrogate_fit.png`
  - `outputs/figures/02_convergence.png`
  - `outputs/figures/03_response_surfaces.png`
  - `outputs/figures/04_factor_analysis.png`
  - `outputs/figures/05_partial_dependence.png`
- 动图：
  - `outputs/gif/hs2025_process_story.gif`
  - `outputs/gif/hs2025_cover.gif`
- 表格与摘要：
  - `outputs/tables/data_with_predictions.csv`
  - `outputs/tables/surrogate_coefficients.csv`
  - `outputs/tables/ga_history.csv`
  - `outputs/tables/factor_main_effects.csv`
  - `outputs/tables/factor_interactions.csv`
  - `outputs/tables/partial_dependence.csv`
  - `outputs/tables/best_solution.json`
  - `outputs/tables/surrogate_metrics.json`
  - `outputs/tables/run_summary.json`

## 目录说明

- `src/hs2025_showcase/`：核心可复用模块（数据、代理模型、优化、因素分析、可视化、管线）。
- `scripts/`：命令行入口。
- `outputs/`：可直接用于论文/答辩/GitHub 展示的资产。
- `docs/`：架构、优化、可视化、题目映射、遗留脚本映射。
- `legacy/`：旧代码分类记录，不破坏原始历史。

## GitHub 首页展示建议

1. 直接将本 README 设为仓库首页，顶部优先展示 `hs2025_process_story.gif`，第二屏展示 `hs2025_cover.gif`。
2. 在仓库 About 中添加关键词：`mathematical-modeling`, `genetic-algorithm`, `surrogate-model`, `scientific-visualization`。
3. 每次参数更新后仅重跑 `scripts/run_full_showcase.py`，即可自动刷新图表与动图。

# 2-code 目录说明

本目录用于统一描述代码组织逻辑，主实现已工程化收敛到 `github_showcase`。

## 推荐代码入口

- 一键运行脚本：[`../github_showcase/scripts/run_full_showcase.py`](../github_showcase/scripts/run_full_showcase.py)
- 核心模块包：[`../github_showcase/src/hs2025_showcase`](../github_showcase/src/hs2025_showcase)
- 文档总览：[`../github_showcase/docs/README.md`](../github_showcase/docs/README.md)

## 模块职责

- `data_io.py`：读取和清洗附件2实验数据。
- `surrogate.py`：二次代理模型拟合与交叉验证。
- `optimizer.py`：向量化遗传算法求最优制备条件。
- `analysis.py`：问题四因素分析（主效应/交互/部分依赖）。
- `visualization.py`：高质量静态图、机理过程故事 GIF、动态封面 GIF。
- `pipeline.py`：端到端编排，一次运行生成全部产物。

## 原始脚本说明

根目录的 `第二问.py`、`第三问.py`、`遗传算法优化.py` 等脚本保留用于历史追溯；
对外展示与复现实验建议使用 `github_showcase` 的工程化实现。

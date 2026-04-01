# hs2025_showcase 包说明

模块列表：

- `constants.py`: 项目常量与默认路径。
- `data_io.py`: 附件数据读取与清洗。
- `surrogate.py`: 二次多项式代理模型训练与指标计算。
- `optimizer.py`: 向量化遗传算法求解器。
- `analysis.py`: 问题四因素分析（主效应/交互效应/局部敏感度）。
- `visualization.py`: 静态图 + 动态 GIF 生成（优化封面 + 五阶段机理故事）。
- `pipeline.py`: 端到端运行总管线。

该包目标是将原始多脚本实验流程收敛为一套可复现、可维护、可展示的工程系统。

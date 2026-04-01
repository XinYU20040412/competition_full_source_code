# 原始脚本映射清单

## 核心物理/拟合类脚本

- `第二问.py`
- `第二问A.py`
- `第二问B.py`
- `实验.py`
- `类写法.py`
- `先后模型.py`
- `分步参数估计（物理意义分组）.py`

重构映射：

- 数据入口统一到 `src/hs2025_showcase/data_io.py`
- 建模与回归统一到 `src/hs2025_showcase/surrogate.py`
- 优化流程统一到 `src/hs2025_showcase/optimizer.py`

## 优化与因素分析类脚本

- `遗传算法优化.py`
- `untitled2.py`
- `第三问.py`
- `影响因素分析.py`

重构映射：

- 搜索逻辑统一到 `optimizer.py`
- 展示图和动画统一到 `visualization.py`

## 统计拟合与贝叶斯探索

- `n拟合.py`
- `贝叶斯参数估计（MCMC 方法）.py`
- `untitled24.py`

重构映射：

- 当前主线保留二次代理模型作为快速展示核心。
- 贝叶斯估计作为后续扩展方向，建议独立子模块实现。

## 备注

保留原脚本用于历史追溯；新的 GitHub 展示与复现实验均建议使用 `github_showcase` 内的工程化代码。

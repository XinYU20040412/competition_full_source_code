# 五阶段机理模型说明（Q1）

本文档给出 A 题机理建模的工程化表达，用于与数据驱动模型衔接，并支撑可视化叙事。

## 变量定义

- `T`: 制备温度。
- `H`: 环境湿度。
- `SC`: 固含量。
- `M`: 孔面积占比（目标优化量）。
- `C_dmf`: DMF 有效浓度。
- `C_s`, `C_c`: 环丁砜与醋酸纤维素在溶液中的浓度。
- `S_s(T)`, `S_c(T)`: 环丁砜与醋酸纤维素在 DMF 中的温度相关溶解度。
- `N`: 小液滴数密度。
- `R`: 大液滴平均半径。

## 阶段 1：DMF 蒸发动力学

采用一阶动力学近似：

`dC_dmf/dt = -k_e(T, H) * C_dmf`

其中蒸发系数可写为经验形式：

`k_e(T, H) = k0 * exp(beta_T*(T-T0)) * (1 + beta_H*(H-H0))`

物理含义：温度升高通常加速蒸发，湿度变化影响传质驱动力。

## 阶段 2：溶解度变化引发析出

当浓度超过溶解度上限时发生析出，采用分段质量平衡：

`dP/dt = alpha_s * max(C_s - S_s(T), 0) + alpha_c * max(C_c - S_c(T), 0)`

其中 `P` 为等效析出强度，`alpha_s`、`alpha_c` 为析出速率参数。

## 阶段 3：小液滴布朗运动

采用 Einstein-Stokes 扩散近似：

`<r^2> = 6*D*t`

`D = k_B*T / (6*pi*mu*R_d)`

其中 `mu` 为介质黏度，`R_d` 为液滴半径。该阶段决定小液滴的空间混合与接触概率。

## 阶段 4：小液滴碰撞并聚

采用 Smoluchowski 型并聚动力学：

`dN/dt = -K_c * N^2`

`K_c` 为等效碰撞核，受扩散、剪切和局部浓度共同影响。

## 阶段 5：大液滴吸收增长

采用质量守恒驱动的增长近似：

`dR/dt = k_g * (C_small - C_eq) / max(R, eps)`

其中 `C_small` 为周围可吸收小液滴等效浓度，`C_eq` 为平衡浓度，`k_g` 为增长系数。

## 机理到孔面积占比的映射

工程化实现中，将上述机理变量综合为可观测映射：

`M = F(T, H, SC; theta)`

其中 `theta` 为待估参数集合。考虑实验数据规模有限，本项目采用二次代理模型作为 `F` 的可识别近似，并通过交叉验证检验合理性。

## 简化假设与合理性

1. 膜厚方向非均匀性采用等效平均处理，保留对 `M` 的一阶影响。
2. 并聚和吸收过程采用等效动力学核，忽略单次碰撞微观细节。
3. 复杂多相耦合通过参数化项吸收，优先保证可辨识性与可校准性。
4. 以附件 2 的稳态结果为标定对象，不显式求解全时域多场 PDE。

## 与代码的对应

- 公式叙事动画：`outputs/gif/hs2025_process_story.gif`
- 参数估计与检验：`src/hs2025_showcase/surrogate.py`
- 最优工艺搜索：`src/hs2025_showcase/optimizer.py`
- 因素分析与对比：`src/hs2025_showcase/analysis.py`

## 文献线索（建模理论来源）

1. Einstein, A. (1905). On the movement of small particles suspended in liquids at rest.
2. Smoluchowski, M. V. (1917). Mathematical theory of coagulation kinetics.
3. Bird, R. B., Stewart, W. E., Lightfoot, E. N. Transport Phenomena.
4. Crank, J. The Mathematics of Diffusion.
5. Flory, P. J. Principles of Polymer Chemistry.

说明：以上文献用于机理建模思路与方程来源说明，具体参数以附件实验数据回归标定为准。

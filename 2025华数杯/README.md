# 2025 华数杯 A 题项目总览

<p align="center">
  <img src="github_showcase/outputs/gif/hs2025_process_story.gif" alt="2025 Huashu Cup Process Story" width="94%" />
</p>

<p align="center">
  <img src="github_showcase/outputs/gif/hs2025_cover.gif" alt="2025 Huashu Cup Optimization Cover" width="94%" />
</p>

<p align="center">
  多孔膜光反射性能优化与控制 | 机理过程动态叙事 | 论文一键跳转 | GitHub 首页高级展示
</p>

## 一键跳转

- 主论文 PDF：[`1-paper/2025年A题-主论文.pdf`](1-paper/2025年A题-主论文.pdf)
- 附录（可编辑版）：[`1-paper/附录.docx`](1-paper/附录.docx)
- 展示工程主页：[`github_showcase/README.md`](github_showcase/README.md)
- 核心源码入口：[`github_showcase/src/hs2025_showcase`](github_showcase/src/hs2025_showcase)
- 结果资产入口：[`github_showcase/outputs`](github_showcase/outputs)

## 目录结构

- `1-paper/`：论文与附录文件。
- `2-code/`：代码组织说明与实现入口索引。
- `3-results/`：结果组织说明与展示资产索引。
- `github_showcase/`：可复现的工程化实现（推荐对外展示入口）。
- 根目录旧脚本：保留历史建模过程，用于追溯与对比。

## 你在 GitHub 首页会看到什么

1. 顶部动态封面 GIF（优化路径 + 收敛过程 + 当前代参数）。
2. 五阶段机理过程故事 GIF（蒸发 -> 析出 -> 布朗 -> 碰撞并聚 -> 吸收增大）。
3. 响应面、拟合诊断、因素分析、部分依赖等核心图像。
4. 论文与附录的直接跳转，不需要翻目录。
5. 结果数据表（CSV/JSON）可直接下载复核。

## 复现实验（推荐）

```bash
cd github_showcase
python scripts/run_full_showcase.py
```

可选高质量展示参数：

```bash
python scripts/run_full_showcase.py --population-size 180 --generations 160 --gif-fps 16 --gif-max-frames 120
```

## 四问对应说明入口

- 架构与机理叙事：[`github_showcase/docs/architecture/README.md`](github_showcase/docs/architecture/README.md)
- 优化策略：[`github_showcase/docs/optimization/README.md`](github_showcase/docs/optimization/README.md)
- 可视化方案：[`github_showcase/docs/visualization/README.md`](github_showcase/docs/visualization/README.md)
- 四问到代码映射：[`github_showcase/docs/question-mapping/README.md`](github_showcase/docs/question-mapping/README.md)

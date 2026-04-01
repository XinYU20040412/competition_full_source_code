# scripts 目录说明

当前脚本：

- `run_full_showcase.py`: 一键执行完整流程（数据读取、建模、优化、可视化、结果导出）。

推荐用法：

```bash
python scripts/run_full_showcase.py
```

可通过命令行参数覆盖种群规模、迭代代数、随机种子。

常用参数：

- `--population-size`、`--generations`：控制优化强度。
- `--gif-fps`、`--gif-max-frames`：控制封面动图流畅度与体积。

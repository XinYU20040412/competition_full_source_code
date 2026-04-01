from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import run_factor_analysis
from .constants import (
    DEFAULT_BOUNDS,
    DEFAULT_DATA_PATH,
    DEFAULT_SHEET,
    FEATURE_COLUMNS,
    OUTPUT_DIR,
    RANDOM_SEED,
    TARGET_COLUMN,
)
from .data_io import load_dataset, save_dataframe
from .optimizer import GAConfig, GeneticOptimizer
from .surrogate import PolynomialSurrogate
from .visualization import (
    create_cover_gif,
    create_mechanism_story_gif,
    plot_convergence,
    plot_factor_analysis,
    plot_partial_dependence,
    plot_response_surfaces,
    plot_surrogate_fit,
)


@dataclass
class PipelineConfig:
    data_path: Path = DEFAULT_DATA_PATH
    sheet_name: str = DEFAULT_SHEET
    output_dir: Path = OUTPUT_DIR
    random_seed: int = RANDOM_SEED
    generations: int = 140
    population_size: int = 160
    gif_fps: int = 14
    gif_max_frames: int = 90


def _build_bounds(df) -> np.ndarray:
    bounds = []
    for col in FEATURE_COLUMNS:
        lo_data = float(df[col].min())
        hi_data = float(df[col].max())
        lo_default, hi_default = DEFAULT_BOUNDS[col]
        lo = min(lo_data, lo_default)
        hi = max(hi_data, hi_default)
        bounds.append((lo, hi))
    return np.array(bounds, dtype=float)


def _save_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run_pipeline(config: PipelineConfig) -> dict[str, Any]:
    fig_dir = config.output_dir / "figures"
    gif_dir = config.output_dir / "gif"
    table_dir = config.output_dir / "tables"

    fig_dir.mkdir(parents=True, exist_ok=True)
    gif_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(config.data_path, config.sheet_name)

    surrogate = PolynomialSurrogate(degree=2)
    surrogate.fit(df)
    pred = surrogate.predict(df[FEATURE_COLUMNS].to_numpy(dtype=float))

    enriched = df.copy()
    enriched["M_pred"] = pred
    enriched["residual"] = enriched["M_pred"] - enriched[TARGET_COLUMN]
    save_dataframe(enriched, table_dir / "data_with_predictions.csv")

    coef_table = surrogate.coefficients_table()
    save_dataframe(coef_table, table_dir / "surrogate_coefficients.csv")
    _save_json(surrogate.metrics_dict(), table_dir / "surrogate_metrics.json")

    bounds = _build_bounds(df)

    ga_config = GAConfig(
        population_size=config.population_size,
        generations=config.generations,
        random_seed=config.random_seed,
    )

    optimizer = GeneticOptimizer(
        objective=lambda x: surrogate.predict(x),
        bounds=bounds,
        config=ga_config,
    )
    ga_result = optimizer.run()

    save_dataframe(ga_result.history, table_dir / "ga_history.csv")

    best_solution = {
        "best_fitness": ga_result.best_fitness,
        "best_T": float(ga_result.best_real[0]),
        "best_H": float(ga_result.best_real[1]),
        "best_SC": float(ga_result.best_real[2]),
        "best_normalized": ga_result.best_normalized.tolist(),
    }
    _save_json(best_solution, table_dir / "best_solution.json")

    factor_result = run_factor_analysis(
        model=surrogate,
        bounds=bounds,
        reference_point=ga_result.best_real,
    )
    save_dataframe(factor_result.main_effects, table_dir / "factor_main_effects.csv")
    save_dataframe(factor_result.interaction_effects, table_dir / "factor_interactions.csv")
    save_dataframe(factor_result.partial_dependence, table_dir / "partial_dependence.csv")

    fit_png = fig_dir / "01_surrogate_fit.png"
    conv_png = fig_dir / "02_convergence.png"
    surface_png = fig_dir / "03_response_surfaces.png"
    factor_png = fig_dir / "04_factor_analysis.png"
    partial_png = fig_dir / "05_partial_dependence.png"
    cover_gif = gif_dir / "hs2025_cover.gif"
    process_gif = gif_dir / "hs2025_process_story.gif"

    plot_surrogate_fit(df, pred, fit_png)
    plot_convergence(ga_result.history, conv_png)
    plot_response_surfaces(surrogate, bounds, ga_result.best_real, surface_png)
    plot_factor_analysis(factor_result.main_effects, factor_result.interaction_effects, factor_png)
    plot_partial_dependence(factor_result.partial_dependence, ga_result.best_real, partial_png)
    create_cover_gif(
        surrogate,
        bounds,
        ga_result.history,
        ga_result.trajectory_real,
        cover_gif,
        fps=config.gif_fps,
        max_frames=config.gif_max_frames,
    )
    create_mechanism_story_gif(
        bounds=bounds,
        best_real=ga_result.best_real,
        best_fitness=ga_result.best_fitness,
        output_path=process_gif,
        fps=config.gif_fps,
        frames_per_stage=max(12, config.gif_max_frames // 5),
    )

    strongest_main = factor_result.main_effects.iloc[0]
    strongest_interaction = factor_result.interaction_effects.iloc[0]

    summary = {
        "data_points": int(len(df)),
        "metrics": surrogate.metrics_dict(),
        "best_solution": best_solution,
        "factor_analysis": {
            "top_main_effect": {
                "feature": str(strongest_main["feature"]),
                "effect_range": float(strongest_main["effect_range"]),
                "local_sensitivity": float(strongest_main["local_sensitivity"]),
            },
            "top_interaction": {
                "pair": str(strongest_interaction["pair"]),
                "interaction_max_abs": float(strongest_interaction["interaction_max_abs"]),
            },
        },
        "artifacts": {
            "fit_png": str(fit_png),
            "convergence_png": str(conv_png),
            "surface_png": str(surface_png),
            "factor_png": str(factor_png),
            "partial_png": str(partial_png),
            "cover_gif": str(cover_gif),
            "process_gif": str(process_gif),
        },
    }
    _save_json(summary, table_dir / "run_summary.json")
    return summary

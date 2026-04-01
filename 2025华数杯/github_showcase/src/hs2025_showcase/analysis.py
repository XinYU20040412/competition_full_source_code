from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .constants import FEATURE_COLUMNS


@dataclass
class FactorAnalysisResult:
    main_effects: pd.DataFrame
    interaction_effects: pd.DataFrame
    partial_dependence: pd.DataFrame


def _predict_scalar(model, point: np.ndarray) -> float:
    value = model.predict(np.asarray(point, dtype=float).reshape(1, -1))[0]
    return float(value)


def _central_gradient(model, point: np.ndarray, bounds: np.ndarray, step_ratio: float = 1e-3) -> np.ndarray:
    grad = np.zeros_like(point, dtype=float)
    for idx in range(point.size):
        lo = float(bounds[idx, 0])
        hi = float(bounds[idx, 1])
        width = max(1e-8, hi - lo)
        step = max(width * step_ratio, 1e-4)

        x_plus = point.copy()
        x_minus = point.copy()
        x_plus[idx] = min(hi, point[idx] + step)
        x_minus[idx] = max(lo, point[idx] - step)

        effective_step = max(1e-8, x_plus[idx] - x_minus[idx])
        grad[idx] = (_predict_scalar(model, x_plus) - _predict_scalar(model, x_minus)) / effective_step
    return grad


def run_factor_analysis(
    model,
    bounds: np.ndarray,
    reference_point: np.ndarray,
    grid_n: int = 160,
    interaction_n: int = 80,
) -> FactorAnalysisResult:
    reference = np.asarray(reference_point, dtype=float).copy()
    bounds = np.asarray(bounds, dtype=float)

    if reference.shape[0] != len(FEATURE_COLUMNS):
        raise ValueError("reference_point dimension does not match feature count.")

    gradient = _central_gradient(model, reference, bounds)
    ref_value = _predict_scalar(model, reference)

    main_rows: list[dict[str, float | str]] = []
    partial_frames: list[pd.DataFrame] = []

    for idx, feature in enumerate(FEATURE_COLUMNS):
        grid = np.linspace(bounds[idx, 0], bounds[idx, 1], grid_n)
        points = np.repeat(reference.reshape(1, -1), grid_n, axis=0)
        points[:, idx] = grid
        pred = model.predict(points)

        local_sensitivity = float(gradient[idx])
        trend = "increasing" if local_sensitivity > 1e-8 else "decreasing" if local_sensitivity < -1e-8 else "flat"

        main_rows.append(
            {
                "feature": feature,
                "effect_range": float(np.max(pred) - np.min(pred)),
                "effect_std": float(np.std(pred)),
                "local_sensitivity": local_sensitivity,
                "trend_near_best": trend,
            }
        )

        partial_frames.append(
            pd.DataFrame(
                {
                    "feature": feature,
                    "x": grid,
                    "predicted_M": pred,
                    "reference_M": ref_value,
                }
            )
        )

    main_effects = pd.DataFrame(main_rows).sort_values("effect_range", ascending=False).reset_index(drop=True)
    partial_dependence = pd.concat(partial_frames, ignore_index=True)

    inter_rows: list[dict[str, float | str]] = []
    for i, j in combinations(range(len(FEATURE_COLUMNS)), 2):
        xi = np.linspace(bounds[i, 0], bounds[i, 1], interaction_n)
        xj = np.linspace(bounds[j, 0], bounds[j, 1], interaction_n)
        xx_i, xx_j = np.meshgrid(xi, xj)

        points_ij = np.repeat(reference.reshape(1, -1), interaction_n * interaction_n, axis=0)
        points_ij[:, i] = xx_i.ravel()
        points_ij[:, j] = xx_j.ravel()
        pred_ij = model.predict(points_ij).reshape(interaction_n, interaction_n)

        points_i = np.repeat(reference.reshape(1, -1), interaction_n, axis=0)
        points_i[:, i] = xi
        pred_i = model.predict(points_i)

        points_j = np.repeat(reference.reshape(1, -1), interaction_n, axis=0)
        points_j[:, j] = xj
        pred_j = model.predict(points_j)

        additive = pred_j[:, np.newaxis] + pred_i[np.newaxis, :] - ref_value
        synergy = pred_ij - additive

        inter_rows.append(
            {
                "pair": f"{FEATURE_COLUMNS[i]}-{FEATURE_COLUMNS[j]}",
                "interaction_std": float(np.std(synergy)),
                "interaction_range": float(np.max(synergy) - np.min(synergy)),
                "interaction_max_abs": float(np.max(np.abs(synergy))),
            }
        )

    interaction_effects = pd.DataFrame(inter_rows).sort_values("interaction_max_abs", ascending=False).reset_index(drop=True)

    return FactorAnalysisResult(
        main_effects=main_effects,
        interaction_effects=interaction_effects,
        partial_dependence=partial_dependence,
    )

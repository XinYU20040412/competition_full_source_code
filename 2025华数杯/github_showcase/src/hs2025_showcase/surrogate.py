from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

from .constants import FEATURE_COLUMNS, TARGET_COLUMN


@dataclass
class SurrogateMetrics:
    r2: float
    rmse: float
    mae: float
    cv_r2: float
    cv_rmse: float
    cv_mae: float


class PolynomialSurrogate:
    """Quadratic surrogate model for fast optimization and visualization."""

    def __init__(self, degree: int = 2):
        self.degree = degree
        self.poly = PolynomialFeatures(degree=degree, include_bias=True)
        self.reg = LinearRegression()
        self.is_fitted = False
        self.metrics: SurrogateMetrics | None = None

    def fit(self, df: pd.DataFrame) -> SurrogateMetrics:
        x = df[FEATURE_COLUMNS].to_numpy(dtype=float)
        y = df[TARGET_COLUMN].to_numpy(dtype=float)

        x_poly = self.poly.fit_transform(x)
        self.reg.fit(x_poly, y)

        pred = self.reg.predict(x_poly)
        cv_pred = cross_val_predict(LinearRegression(), x_poly, y, cv=LeaveOneOut())

        metrics = SurrogateMetrics(
            r2=float(r2_score(y, pred)),
            rmse=float(np.sqrt(mean_squared_error(y, pred))),
            mae=float(mean_absolute_error(y, pred)),
            cv_r2=float(r2_score(y, cv_pred)),
            cv_rmse=float(np.sqrt(mean_squared_error(y, cv_pred))),
            cv_mae=float(mean_absolute_error(y, cv_pred)),
        )
        self.metrics = metrics
        self.is_fitted = True
        return metrics

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Surrogate model is not fitted.")
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return self.reg.predict(self.poly.transform(x))

    def predict_dataframe(self, df: pd.DataFrame) -> pd.Series:
        pred = self.predict(df[FEATURE_COLUMNS].to_numpy(dtype=float))
        return pd.Series(pred, name="M_pred")

    def coefficients_table(self) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Surrogate model is not fitted.")
        names = self.poly.get_feature_names_out(FEATURE_COLUMNS)
        values = self.reg.coef_.copy()
        values[0] = self.reg.intercept_
        return pd.DataFrame({"term": names, "coefficient": values})

    def metrics_dict(self) -> Dict[str, float]:
        if self.metrics is None:
            raise RuntimeError("Metrics are unavailable before fit.")
        return {
            "r2": self.metrics.r2,
            "rmse": self.metrics.rmse,
            "mae": self.metrics.mae,
            "cv_r2": self.metrics.cv_r2,
            "cv_rmse": self.metrics.cv_rmse,
            "cv_mae": self.metrics.cv_mae,
        }

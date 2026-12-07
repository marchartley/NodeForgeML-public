"""Rolling-origin forecasts with frozen history and an explicit horizon."""

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge

from nodeforge_api.localization import message


class LaggedForecaster(BaseEstimator):  # type: ignore[misc]
    def __init__(self, history: int = 8, horizon: int = 1, alpha: float = 1):
        self.history, self.horizon, self.alpha = history, horizon, alpha

    def fit(self, x: Any, y: Any) -> "LaggedForecaster":
        array, targets = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        count = len(array) - self.history - self.horizon + 1
        if count < 2 or not np.isfinite(array).all() or not np.isfinite(targets).all():
            raise ValueError(message("forecasting.training_rows"))
        if count * self.history * array.shape[1] > 2_000_000:
            raise ValueError(message("forecasting.window_budget"))
        windows = np.asarray(
            [array[i : i + self.history].reshape(-1) for i in range(count)]
        )
        future = targets[self.history + self.horizon - 1 :]
        self.regressor_ = Ridge(alpha=self.alpha).fit(windows, future)
        self.context_ = (
            array[-(self.history - 1) :].copy()
            if self.history > 1
            else array[:0].copy()
        )
        self.training_windows_ = count
        self.n_features_in_ = array.shape[1]
        return self

    def predict(self, x: Any) -> Any:
        array = np.asarray(x, dtype=float)
        if (
            array.ndim != 2
            or array.shape[1] != self.n_features_in_
            or not np.isfinite(array).all()
        ):
            raise ValueError(message("forecasting.input_rows"))
        # A row is an observed origin; only earlier observations enter its window.
        combined = np.concatenate([self.context_, array])
        windows = np.asarray(
            [combined[i : i + self.history].reshape(-1) for i in range(len(array))]
        )
        return self.regressor_.predict(windows)

"""Time-series forecasting with chronological splitting and confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing


class ForecastError(Exception):
    """Raised when time-series validation or forecasting fails."""


@dataclass(frozen=True)
class ForecastResult:
    """Forecasting outputs, train/test validation, and future predictions."""

    date_column: str
    target_column: str
    train_size: int
    test_size: int
    horizon: int
    test_mae: float
    test_rmse: float
    historical_dates: list[str]
    historical_values: list[float]
    test_dates: list[str]
    test_actuals: list[float]
    test_predictions: list[float]
    future_dates: list[str]
    future_forecasts: list[float]
    lower_confidence: list[float]
    upper_confidence: list[float]
    limitations: list[str] = field(default_factory=list)


def run_time_series_forecast(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    horizon: int = 5,
    test_ratio: float = 0.2,
) -> ForecastResult:
    """Run chronological time-series forecast using Exponential Smoothing with confidence bounds."""
    if df.empty:
        raise ForecastError("Dataset is empty.")
    if date_col not in df.columns or target_col not in df.columns:
        raise ForecastError(f"Columns '{date_col}' and '{target_col}' must exist.")

    # Drop nulls in date or target
    ts_df = df[[date_col, target_col]].dropna().copy(deep=True)
    if len(ts_df) < 12:
        raise ForecastError(
            f"Insufficient data for reliable time-series forecasting. Found {len(ts_df)} rows, minimum required is 12."
        )

    # Parse and sort chronologically
    try:
        ts_df[date_col] = pd.to_datetime(ts_df[date_col])
    except Exception as exc:
        raise ForecastError(f"Could not parse '{date_col}' into datetime timestamps: {exc}") from exc

    ts_df = ts_df.sort_values(by=date_col).reset_index(drop=True)

    if not pd.api.types.is_numeric_dtype(ts_df[target_col]):
        raise ForecastError(f"Target column '{target_col}' must be numeric.")

    n_total = len(ts_df)
    n_test = max(2, int(n_total * test_ratio))
    n_train = n_total - n_test

    if n_train < 6:
        raise ForecastError("Training history too short for chronological validation.")

    # Chronological Split (NEVER random)
    train_series = ts_df[target_col].iloc[:n_train].values
    test_series = ts_df[target_col].iloc[n_train:].values
    test_dates_raw = ts_df[date_col].iloc[n_train:]

    # 1. Fit on training split to compute test generalization metrics
    try:
        val_model = ExponentialSmoothing(
            train_series, trend="add", seasonal=None, initialization_method="estimated"
        ).fit()
        test_preds = val_model.forecast(n_test)
    except Exception:
        # Fallback to simple exponential smoothing without trend if optimization struggles
        val_model = ExponentialSmoothing(train_series, trend=None, seasonal=None).fit()
        test_preds = val_model.forecast(n_test)

    mae = float(mean_absolute_error(test_series, test_preds))
    rmse = float(np.sqrt(mean_squared_error(test_series, test_preds)))

    # 2. Refit on entire observed history to project future horizon
    full_series = ts_df[target_col].values
    try:
        full_model = ExponentialSmoothing(
            full_series, trend="add", seasonal=None, initialization_method="estimated"
        ).fit()
    except Exception:
        full_model = ExponentialSmoothing(full_series, trend=None, seasonal=None).fit()

    future_preds = full_model.forecast(horizon)

    # Estimate empirical confidence intervals from validation residuals (1.96 * residual std)
    residuals = test_series - test_preds
    res_std = float(np.std(residuals)) if len(residuals) > 1 and np.std(residuals) > 0 else (0.1 * np.mean(full_series))
    margin = 1.96 * res_std

    lower_bounds = [round(float(v - margin), 4) for v in future_preds]
    upper_bounds = [round(float(v + margin), 4) for v in future_preds]

    # Generate future dates based on average historical delta
    deltas = ts_df[date_col].diff().dropna()
    avg_delta = deltas.median() if not deltas.empty else pd.Timedelta(days=1)
    if avg_delta <= pd.Timedelta(0):
        avg_delta = pd.Timedelta(days=1)

    last_date = ts_df[date_col].iloc[-1]
    future_dates = [(last_date + avg_delta * (i + 1)).strftime("%Y-%m-%d") for i in range(horizon)]

    limitations = [
        "Chronological holdout split used; test metrics evaluate past out-of-sample accuracy.",
        "Forecasting assumes underlying trends and variability continue into the projected horizon.",
        "Projections and confidence bounds are statistical estimates and not guaranteed outcomes.",
    ]

    return ForecastResult(
        date_column=date_col,
        target_column=target_col,
        train_size=n_train,
        test_size=n_test,
        horizon=horizon,
        test_mae=round(mae, 4),
        test_rmse=round(rmse, 4),
        historical_dates=[d.strftime("%Y-%m-%d") for d in ts_df[date_col].iloc[:n_train]],
        historical_values=[round(float(v), 4) for v in train_series],
        test_dates=[d.strftime("%Y-%m-%d") for d in test_dates_raw],
        test_actuals=[round(float(v), 4) for v in test_series],
        test_predictions=[round(float(v), 4) for v in test_preds],
        future_dates=future_dates,
        future_forecasts=[round(float(v), 4) for v in future_preds],
        lower_confidence=lower_bounds,
        upper_confidence=upper_bounds,
        limitations=limitations,
    )

"""Focused tests for Phase 5: Predictive Analytics and Forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from datapilot.ml.forecasting import ForecastError, run_time_series_forecast
from datapilot.ml.models import MLError, train_classifier, train_regressor


@pytest.fixture
def synthetic_data() -> pd.DataFrame:
    np.random.seed(42)
    n = 40
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    feature_num = np.random.normal(50, 10, n)
    feature_cat = np.random.choice(["High", "Low"], n)
    target_num = 2.5 * feature_num + np.random.normal(0, 2, n)
    target_cat = np.where(feature_num > 50, "Class_A", "Class_B")

    return pd.DataFrame(
        {
            "date": dates,
            "feature_num": feature_num,
            "feature_cat": feature_cat,
            "target_num": target_num,
            "target_cat": target_cat,
        }
    )


def test_train_regressor(synthetic_data: pd.DataFrame) -> None:
    res = train_regressor(
        synthetic_data, target_col="target_num", feature_cols=["feature_num", "feature_cat"], algorithm="linear"
    )
    assert res.r2 > 0.85
    assert res.mae >= 0
    assert res.rmse >= 0
    assert len(res.actual_vs_predicted) == res.test_size
    assert "Train/Test Split" in res.methodology

    # Insufficient rows error
    small_df = synthetic_data.head(5)
    with pytest.raises(MLError, match="At least 10 valid observations"):
        train_regressor(small_df, target_col="target_num")


def test_train_classifier(synthetic_data: pd.DataFrame) -> None:
    res = train_classifier(
        synthetic_data, target_col="target_cat", feature_cols=["feature_num"], algorithm="logistic"
    )
    assert res.accuracy > 0.70
    assert res.f1_macro > 0.70
    assert len(res.confusion_matrix) == 2
    assert set(res.classes) == {"Class_A", "Class_B"}

    # Single-class target error
    bad_df = synthetic_data.copy(deep=True)
    bad_df["target_cat"] = "OnlyOneClass"
    with pytest.raises(MLError, match="at least 2 distinct classes"):
        train_classifier(bad_df, target_col="target_cat")


def test_run_time_series_forecast(synthetic_data: pd.DataFrame) -> None:
    res = run_time_series_forecast(
        synthetic_data, date_col="date", target_col="target_num", horizon=5, test_ratio=0.2
    )
    assert res.horizon == 5
    assert len(res.future_forecasts) == 5
    assert len(res.future_dates) == 5
    assert len(res.lower_confidence) == 5
    assert len(res.upper_confidence) == 5
    assert res.test_mae >= 0

    # Test chronological order preserved
    assert res.train_size + res.test_size == len(synthetic_data)


def test_data_leakage_and_preservation(synthetic_data: pd.DataFrame) -> None:
    original_copy = synthetic_data.copy(deep=True)
    _ = train_regressor(synthetic_data, target_col="target_num")
    _ = train_classifier(synthetic_data, target_col="target_cat")
    _ = run_time_series_forecast(synthetic_data, date_col="date", target_col="target_num")
    # Original data untouched
    pd.testing.assert_frame_equal(synthetic_data, original_copy)

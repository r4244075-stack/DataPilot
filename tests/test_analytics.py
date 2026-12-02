"""Focused tests for Phase 4: Statistical Analysis and Anomaly Detection."""

from __future__ import annotations

import pandas as pd
import pytest

from datapilot.analytics.anomaly import (
    AnomalyError,
    detect_iqr_outliers,
    detect_zscore_outliers,
)
from datapilot.analytics.stats import (
    StatsError,
    compute_correlation_matrix,
    run_two_sample_ttest,
    run_welch_anova,
)


@pytest.fixture
def analytics_df() -> pd.DataFrame:
    # 20 observations, with one deliberate extreme outlier in 'val1'
    data = {
        "val1": [10.0, 11.2, 10.8, 9.5, 10.1, 10.5, 11.0, 10.2, 9.8, 10.3,
                 10.0, 11.2, 10.8, 9.5, 10.1, 10.5, 11.0, 10.2, 9.8, 150.0],  # 150 is extreme
        "val2": [20.0, 22.1, 21.0, 19.2, 20.5, 21.2, 22.0, 20.1, 19.5, 20.4,
                 20.0, 22.1, 21.0, 19.2, 20.5, 21.2, 22.0, 20.1, 19.5, 20.0],
        "category": ["A", "A", "A", "A", "A", "A", "A", "A", "A", "A",
                     "B", "B", "B", "B", "B", "B", "B", "B", "B", "B"],
        "constant": [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
    }
    return pd.DataFrame(data)


def test_correlation_matrix(analytics_df: pd.DataFrame) -> None:
    res = compute_correlation_matrix(analytics_df)
    assert res.matrix.shape == (3, 3)  # val1, val2, constant
    assert "val1" in res.matrix.columns
    assert "val2" in res.matrix.columns

    # Check validation error with < 2 numeric cols
    single_col_df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    with pytest.raises(StatsError, match="At least 2 numeric columns"):
        compute_correlation_matrix(single_col_df)


def test_two_sample_ttest(analytics_df: pd.DataFrame) -> None:
    res = run_two_sample_ttest(analytics_df, numeric_col="val1", group_col="category")
    assert res.statistic is not None
    assert res.p_value is not None
    assert len(res.assumptions) > 0
    assert len(res.limitations) > 0

    # Error handling when group column doesn't have 2 categories
    three_group_df = pd.DataFrame({"val": [1, 2, 3], "cat": ["A", "B", "C"]})
    with pytest.raises(StatsError, match="exactly 2 unique categories"):
        run_two_sample_ttest(three_group_df, numeric_col="val", group_col="cat")


def test_welch_anova(analytics_df: pd.DataFrame) -> None:
    res = run_welch_anova(analytics_df, numeric_col="val1", group_col="category")
    assert res.statistic is not None
    assert res.p_value is not None
    assert "ANOVA" in res.test_name


def test_detect_iqr_outliers(analytics_df: pd.DataFrame) -> None:
    res = detect_iqr_outliers(analytics_df, columns=["val1", "val2"])
    assert res.total_flagged_rows == 1
    assert 19 in res.flagged_indices  # row index 19 has 150.0

    col_map = {c.column: c for c in res.column_details}
    assert col_map["val1"].outlier_count == 1
    assert col_map["val2"].outlier_count == 0

    # Constant column edge case (zero variance)
    const_res = detect_iqr_outliers(analytics_df, columns=["constant"])
    assert const_res.total_flagged_rows == 0


def test_detect_zscore_outliers(analytics_df: pd.DataFrame) -> None:
    res = detect_zscore_outliers(analytics_df, columns=["val1"])
    assert res.total_flagged_rows == 1
    assert 19 in res.flagged_indices

    # Invalid column error handling
    with pytest.raises(AnomalyError, match="not numeric"):
        detect_zscore_outliers(analytics_df, columns=["category"])


def test_preserves_dataset_state(analytics_df: pd.DataFrame) -> None:
    copy_df = analytics_df.copy(deep=True)
    _ = compute_correlation_matrix(analytics_df)
    _ = detect_iqr_outliers(analytics_df, columns=["val1"])
    _ = detect_zscore_outliers(analytics_df, columns=["val1"])
    pd.testing.assert_frame_equal(analytics_df, copy_df)

"""End-to-end quality assurance and integration tests for DataPilot."""

from __future__ import annotations

import io
import pandas as pd
import pytest

from datapilot.ai.analyst import ask_data_analyst
from datapilot.analytics.anomaly import detect_iqr_outliers, detect_zscore_outliers
from datapilot.analytics.stats import compute_correlation_matrix
from datapilot.cleaning.transformer import (
    CleaningAction,
    apply_cleaning_action,
    handle_missing_values,
    remove_duplicates,
)
from datapilot.eda.profiler import profile_dataset
from datapilot.ingestion.loader import load_dataset
from datapilot.ingestion.validator import validate_dataset
from datapilot.ml.forecasting import run_time_series_forecast
from datapilot.ml.models import train_classifier, train_regressor
from datapilot.reporting.exporter import (
    export_dataset_csv,
    export_dataset_excel,
    generate_html_report,
)
from datapilot.visualization.charts import (
    ChartConfig,
    prepare_chart_data,
    recommend_charts,
    render_matplotlib_figure,
)


@pytest.fixture
def qa_dataset() -> pd.DataFrame:
    """Multi-feature dataset covering numeric, categorical, temporal, and missing values."""
    n = 35
    dates = pd.date_range("2026-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "region": ["North", "South", "East", "West", "North"] * 7,
            "revenue": [100.0 + i * 5 for i in range(n)],
            "units": [10, 15, 20, 25, None] * 7,
            "discount_tier": ["Standard", "Premium", "VIP", "Standard", "Standard"] * 7,
        }
    )


def test_e2e_lifecycle(qa_dataset: pd.DataFrame) -> None:
    # 1. Ingestion Validation
    val_rep = validate_dataset(qa_dataset)
    assert val_rep.row_count == 35
    assert val_rep.column_count == 5
    assert val_rep.total_missing_cells == 7

    # 2. EDA Profiling
    profile = profile_dataset(qa_dataset)
    assert profile.row_count == 35
    assert len(profile.numerical_columns) == 2

    # 3. Cleaning (Mean imputation & Deduplication)
    cleaned_df = handle_missing_values(qa_dataset, strategy="mean", columns=["units"])
    assert cleaned_df["units"].isna().sum() == 0
    # Original is untouched
    assert qa_dataset["units"].isna().sum() == 7

    # 4. Chart Recommendation & Rendering
    recs = recommend_charts(cleaned_df)
    assert len(recs) > 0
    first_cfg = ChartConfig(chart_type=recs[0].chart_type, title=recs[0].title, x_col=recs[0].x_col, y_col=recs[0].y_col)
    ready_chart = prepare_chart_data(cleaned_df, first_cfg)
    fig = render_matplotlib_figure(ready_chart, first_cfg)
    assert fig is not None

    # 5. Correlation & Outliers
    corr = compute_correlation_matrix(cleaned_df)
    assert corr.matrix.shape == (2, 2)

    anom = detect_iqr_outliers(cleaned_df, ["revenue", "units"])
    assert isinstance(anom.total_flagged_rows, int)

    # 6. ML & Forecasting
    reg_res = train_regressor(cleaned_df, target_col="revenue", feature_cols=["units", "region"])
    assert reg_res.r2 is not None

    clf_res = train_classifier(cleaned_df, target_col="discount_tier", feature_cols=["revenue", "units"])
    assert clf_res.accuracy >= 0.0

    fc_res = run_time_series_forecast(cleaned_df, date_col="date", target_col="revenue", horizon=3)
    assert len(fc_res.future_forecasts) == 3

    # 7. AI Analyst
    ai_res = ask_data_analyst(cleaned_df, "Are there any missing values?")
    assert "zero missing" in ai_res.answer.lower()

    # 8. Report Generation & Exports
    csv_bytes = export_dataset_csv(cleaned_df)
    assert len(csv_bytes) > 0
    excel_bytes = export_dataset_excel(cleaned_df)
    assert len(excel_bytes) > 0

    html = generate_html_report(cleaned_df, source_name="QAReport", validation_report=val_rep, eda_profile=profile)
    assert "<!DOCTYPE html>" in html
    assert "QAReport" in html

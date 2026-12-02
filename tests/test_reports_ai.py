"""Focused tests for Phase 6 (AI Analyst) and Phase 7 (Reports and Exports)."""

from __future__ import annotations

import io
import pandas as pd
import pytest

from datapilot.ai.analyst import ask_data_analyst
from datapilot.analytics.anomaly import detect_iqr_outliers
from datapilot.analytics.stats import compute_correlation_matrix
from datapilot.eda.profiler import profile_dataset
from datapilot.ingestion.validator import validate_dataset
from datapilot.reporting.exporter import (
    export_dataset_csv,
    export_dataset_excel,
    generate_html_report,
)


@pytest.fixture
def sample_report_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "price": [10.0, 20.0, 30.0, 40.0, 50.0],
            "category": ["A", "B", "A", "B", "A"],
            "score": [1.0, 2.0, None, 4.0, 5.0],
        }
    )


def test_ai_analyst_intents(sample_report_df: pd.DataFrame) -> None:
    # 1. Missing values
    res_miss = ask_data_analyst(sample_report_df, "Are there any missing values?")
    assert res_miss.intent == "missing_values"
    assert "1 missing" in res_miss.answer.lower()
    assert len(res_miss.evidence) > 0

    # 2. Duplicates
    res_dup = ask_data_analyst(sample_report_df, "Tell me about duplicate records")
    assert res_dup.intent == "duplicates"
    assert "no exact duplicate" in res_dup.answer.lower()

    # 3. Correlations
    res_corr = ask_data_analyst(sample_report_df, "What is the correlation between variables?")
    assert res_corr.intent == "correlation"
    assert len(res_corr.suggested_questions) > 0

    # 4. Outliers
    res_anom = ask_data_analyst(sample_report_df, "Find any outliers or anomalies")
    assert res_anom.intent == "anomalies"

    # 5. Column query
    res_col = ask_data_analyst(sample_report_df, "What about the price column?")
    assert res_col.intent == "column_inspection"
    assert "price" in res_col.answer.lower()

    # 6. General query
    res_gen = ask_data_analyst(sample_report_df, "Summarize this dataset")
    assert res_gen.intent == "dataset_overview"


def test_export_dataset_csv_and_excel(sample_report_df: pd.DataFrame) -> None:
    csv_bytes = export_dataset_csv(sample_report_df)
    assert len(csv_bytes) > 0
    read_csv = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(read_csv) == 5

    excel_bytes = export_dataset_excel(sample_report_df)
    assert len(excel_bytes) > 0
    read_excel = pd.read_excel(io.BytesIO(excel_bytes), engine="openpyxl")
    assert len(read_excel) == 5


def test_generate_html_report(sample_report_df: pd.DataFrame) -> None:
    val_rep = validate_dataset(sample_report_df)
    eda_prof = profile_dataset(sample_report_df)
    corr_res = compute_correlation_matrix(sample_report_df)
    anom_res = detect_iqr_outliers(sample_report_df, ["price"])

    html = generate_html_report(
        sample_report_df,
        source_name="TestReport",
        validation_report=val_rep,
        eda_profile=eda_prof,
        correlation_res=corr_res,
        anomaly_res=anom_res,
    )

    assert "<!DOCTYPE html>" in html
    assert "TestReport" in html
    assert "Dataset Overview" in html
    assert "Data Quality" in html
    assert "Anomaly Detection" in html
    assert "DataPilot AI Analyst Agent" in html

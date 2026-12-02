"""Anomaly and outlier detection using IQR and Z-Score statistics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class AnomalyError(Exception):
    """Raised when anomaly detection parameters or data are invalid."""


@dataclass(frozen=True)
class ColumnAnomalyDetail:
    """Outlier metrics for a specific column."""

    column: str
    outlier_count: int
    outlier_pct: float
    lower_bound: float | None
    upper_bound: float | None
    outlier_indices: list[int]
    sample_values: list[float]


@dataclass(frozen=True)
class AnomalyResult:
    """Overall dataset anomaly detection summary."""

    method: str
    method_explanation: str
    total_flagged_rows: int
    flagged_rows_pct: float
    flagged_indices: list[int]
    column_details: list[ColumnAnomalyDetail] = field(default_factory=list)


def detect_iqr_outliers(
    df: pd.DataFrame, columns: list[str], multiplier: float = 1.5
) -> AnomalyResult:
    """Detect anomalies using the Interquartile Range (IQR) method: [Q1 - k*IQR, Q3 + k*IQR]."""
    if df.empty:
        raise AnomalyError("Dataset is empty.")
    if not columns:
        raise AnomalyError("At least one numerical column must be selected.")

    all_flagged_indices: set[int] = set()
    col_details: list[ColumnAnomalyDetail] = []
    total_rows = len(df)

    for col in columns:
        if col not in df.columns:
            raise AnomalyError(f"Column '{col}' not found in dataset.")
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise AnomalyError(f"Column '{col}' is not numeric. Anomaly detection requires numeric data.")

        series = df[col].dropna()
        if len(series) < 4:
            col_details.append(
                ColumnAnomalyDetail(
                    column=col,
                    outlier_count=0,
                    outlier_pct=0.0,
                    lower_bound=None,
                    upper_bound=None,
                    outlier_indices=[],
                    sample_values=[],
                )
            )
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1

        # Constant column check
        if iqr == 0.0:
            col_details.append(
                ColumnAnomalyDetail(
                    column=col,
                    outlier_count=0,
                    outlier_pct=0.0,
                    lower_bound=round(q1, 4),
                    upper_bound=round(q3, 4),
                    outlier_indices=[],
                    sample_values=[],
                )
            )
            continue

        lower = q1 - (multiplier * iqr)
        upper = q3 + (multiplier * iqr)

        outliers = series[(series < lower) | (series > upper)]
        outlier_indices = list(outliers.index)
        all_flagged_indices.update(outlier_indices)

        col_details.append(
            ColumnAnomalyDetail(
                column=col,
                outlier_count=len(outlier_indices),
                outlier_pct=round((len(outlier_indices) / total_rows) * 100.0, 2),
                lower_bound=round(lower, 4),
                upper_bound=round(upper, 4),
                outlier_indices=outlier_indices,
                sample_values=[round(float(v), 4) for v in outliers.head(5)],
            )
        )

    flagged_list = sorted(all_flagged_indices)
    return AnomalyResult(
        method="IQR (Interquartile Range)",
        method_explanation=(
            f"Flags observations that fall below Q1 - {multiplier}*IQR or above Q3 + {multiplier}*IQR. "
            "Non-parametric and robust against skewed distributions. Outliers represent statistical anomalies, not confirmed errors."
        ),
        total_flagged_rows=len(flagged_list),
        flagged_rows_pct=round((len(flagged_list) / total_rows) * 100.0, 2),
        flagged_indices=flagged_list,
        column_details=col_details,
    )


def detect_zscore_outliers(
    df: pd.DataFrame, columns: list[str], threshold: float = 3.0
) -> AnomalyResult:
    """Detect anomalies using standard score |(x - mean) / std| > threshold."""
    if df.empty:
        raise AnomalyError("Dataset is empty.")
    if not columns:
        raise AnomalyError("At least one numerical column must be selected.")

    all_flagged_indices: set[int] = set()
    col_details: list[ColumnAnomalyDetail] = []
    total_rows = len(df)

    for col in columns:
        if col not in df.columns:
            raise AnomalyError(f"Column '{col}' not found in dataset.")
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise AnomalyError(f"Column '{col}' is not numeric.")

        series = df[col].dropna()
        if len(series) < 3:
            col_details.append(
                ColumnAnomalyDetail(
                    column=col,
                    outlier_count=0,
                    outlier_pct=0.0,
                    lower_bound=None,
                    upper_bound=None,
                    outlier_indices=[],
                    sample_values=[],
                )
            )
            continue

        mean = float(series.mean())
        std = float(series.std())

        if std == 0.0 or np.isnan(std):
            col_details.append(
                ColumnAnomalyDetail(
                    column=col,
                    outlier_count=0,
                    outlier_pct=0.0,
                    lower_bound=round(mean, 4),
                    upper_bound=round(mean, 4),
                    outlier_indices=[],
                    sample_values=[],
                )
            )
            continue

        lower = mean - (threshold * std)
        upper = mean + (threshold * std)

        z_scores = np.abs((series - mean) / std)
        outliers = series[z_scores > threshold]
        outlier_indices = list(outliers.index)
        all_flagged_indices.update(outlier_indices)

        col_details.append(
            ColumnAnomalyDetail(
                column=col,
                outlier_count=len(outlier_indices),
                outlier_pct=round((len(outlier_indices) / total_rows) * 100.0, 2),
                lower_bound=round(lower, 4),
                upper_bound=round(upper, 4),
                outlier_indices=outlier_indices,
                sample_values=[round(float(v), 4) for v in outliers.head(5)],
            )
        )

    flagged_list = sorted(all_flagged_indices)
    return AnomalyResult(
        method="Z-Score (Standard Deviation)",
        method_explanation=(
            f"Flags values that deviate more than {threshold} standard deviations from the sample mean. "
            "Assumes approximately bell-shaped/normal data. Outliers represent statistical extremities, not confirmed data corruption."
        ),
        total_flagged_rows=len(flagged_list),
        flagged_rows_pct=round((len(flagged_list) / total_rows) * 100.0, 2),
        flagged_indices=flagged_list,
        column_details=col_details,
    )

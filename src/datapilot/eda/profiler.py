"""Descriptive statistics, categorical frequency summaries, and quality insights."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NumericalSummary:
    """Descriptive statistics for a numeric column."""

    column: str
    count: int
    mean: float | None
    std: float | None
    min: float | None
    p25: float | None
    median: float | None
    p75: float | None
    max: float | None
    skew: float | None


@dataclass(frozen=True)
class CategoricalSummary:
    """Categorical frequency and cardinality summary."""

    column: str
    count: int
    unique_count: int
    top_value: str | None
    top_freq: int
    top_pct: float
    frequencies: list[tuple[str, int, float]]


@dataclass(frozen=True)
class DatasetEDAProfile:
    """Complete EDA profile of a dataset."""

    row_count: int
    column_count: int
    numerical_columns: list[NumericalSummary] = field(default_factory=list)
    categorical_columns: list[CategoricalSummary] = field(default_factory=list)
    missing_value_summary: list[dict[str, object]] = field(default_factory=list)
    duplicate_rows: int = 0
    data_quality_insights: list[str] = field(default_factory=list)


def profile_dataset(df: pd.DataFrame) -> DatasetEDAProfile:
    """Generate comprehensive descriptive and structural EDA profile."""
    row_count, col_count = df.shape
    if row_count == 0 or col_count == 0:
        return DatasetEDAProfile(
            row_count=row_count,
            column_count=col_count,
            data_quality_insights=["Dataset is empty (0 rows or 0 columns)."],
        )

    # 1. Numerical Summaries
    num_cols: list[NumericalSummary] = []
    numeric_df = df.select_dtypes(include=[np.number])
    for col_name in numeric_df.columns:
        series = df[col_name].dropna()
        if len(series) == 0:
            num_cols.append(
                NumericalSummary(
                    column=str(col_name),
                    count=0,
                    mean=None,
                    std=None,
                    min=None,
                    p25=None,
                    median=None,
                    p75=None,
                    max=None,
                    skew=None,
                )
            )
            continue

        desc = series.describe()
        skew_val = float(series.skew()) if len(series) >= 3 else None
        num_cols.append(
            NumericalSummary(
                column=str(col_name),
                count=int(desc.get("count", 0)),
                mean=round(float(desc.get("mean", 0.0)), 4) if pd.notna(desc.get("mean")) else None,
                std=round(float(desc.get("std", 0.0)), 4) if pd.notna(desc.get("std")) else None,
                min=round(float(desc.get("min", 0.0)), 4) if pd.notna(desc.get("min")) else None,
                p25=round(float(desc.get("25%", 0.0)), 4) if pd.notna(desc.get("25%")) else None,
                median=round(float(desc.get("50%", 0.0)), 4) if pd.notna(desc.get("50%")) else None,
                p75=round(float(desc.get("75%", 0.0)), 4) if pd.notna(desc.get("75%")) else None,
                max=round(float(desc.get("max", 0.0)), 4) if pd.notna(desc.get("max")) else None,
                skew=round(skew_val, 4) if skew_val is not None and not np.isnan(skew_val) else None,
            )
        )

    # 2. Categorical & Low-Cardinality Summaries
    cat_cols: list[CategoricalSummary] = []
    non_numeric_df = df.select_dtypes(exclude=[np.number])
    for col_name in non_numeric_df.columns:
        series = df[col_name].dropna().astype(str)
        count = len(series)
        unique_cnt = series.nunique()
        if count == 0:
            cat_cols.append(
                CategoricalSummary(
                    column=str(col_name),
                    count=0,
                    unique_count=0,
                    top_value=None,
                    top_freq=0,
                    top_pct=0.0,
                    frequencies=[],
                )
            )
            continue

        counts = series.value_counts(dropna=False)
        top_val = str(counts.index[0])
        top_freq = int(counts.iloc[0])
        top_pct = round((top_freq / count) * 100.0, 2)

        freq_list: list[tuple[str, int, float]] = []
        for val, f in counts.head(10).items():
            freq_list.append((str(val), int(f), round((int(f) / count) * 100.0, 2)))

        cat_cols.append(
            CategoricalSummary(
                column=str(col_name),
                count=count,
                unique_count=unique_cnt,
                top_value=top_val,
                top_freq=top_freq,
                top_pct=top_pct,
                frequencies=freq_list,
            )
        )

    # 3. Missing Value Analysis
    missing_summary: list[dict[str, object]] = []
    for col in df.columns:
        miss_cnt = int(df[col].isna().sum())
        miss_pct = round((miss_cnt / row_count) * 100.0, 2)
        missing_summary.append(
            {
                "column": str(col),
                "dtype": str(df[col].dtype),
                "missing_count": miss_cnt,
                "missing_pct": miss_pct,
            }
        )

    # 4. Duplicate Rows
    try:
        dup_count = int(df.duplicated().sum())
    except TypeError:
        normalized = df.map(lambda val: repr(val) if isinstance(val, (list, dict, set)) else val)
        dup_count = int(normalized.duplicated().sum())

    # 5. Data Quality Insights
    insights: list[str] = []
    if dup_count > 0:
        insights.append(
            f"Found {dup_count:,} duplicate row(s) ({(dup_count / row_count) * 100:.1f}% of total data)."
        )

    high_missing = [m for m in missing_summary if m["missing_pct"] >= 40.0]
    if high_missing:
        col_list = ", ".join([f"'{m['column']}' ({m['missing_pct']}%)" for m in high_missing])
        insights.append(f"High missingness (>=40%) detected in: {col_list}.")

    all_constant = [col for col in df.columns if df[col].nunique(dropna=True) == 1]
    if all_constant:
        insights.append(f"Constant/zero-variance column(s) detected: {', '.join(map(str, all_constant))}.")

    high_cardinality = [c for c in cat_cols if c.count > 20 and (c.unique_count / c.count) >= 0.95]
    if high_cardinality:
        names = ", ".join([c.column for c in high_cardinality])
        insights.append(f"Potential high-cardinality ID-like column(s): {names}.")

    if not insights:
        insights.append("No critical data-quality anomalies detected (no high missingness or duplicates).")

    return DatasetEDAProfile(
        row_count=row_count,
        column_count=col_count,
        numerical_columns=num_cols,
        categorical_columns=cat_cols,
        missing_value_summary=missing_summary,
        duplicate_rows=dup_count,
        data_quality_insights=insights,
    )

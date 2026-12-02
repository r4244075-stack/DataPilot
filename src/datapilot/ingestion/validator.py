"""Dataset schema inspection and validation without mutating the source DataFrame."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class ColumnSummary:
    """Metadata and missingness summary for a single column."""

    name: str
    dtype: str
    non_null_count: int
    missing_count: int
    missing_pct: float


@dataclass(frozen=True)
class DatasetValidationReport:
    """Validation metrics and warnings for an ingested dataset."""

    row_count: int
    column_count: int
    columns: list[ColumnSummary]
    total_missing_cells: int
    duplicate_row_count: int
    is_empty: bool
    warnings: list[str] = field(default_factory=list)


def _count_duplicate_rows(df: pd.DataFrame) -> int:
    """Count exact duplicate rows, falling back cleanly if unhashable objects exist."""
    if df.empty:
        return 0
    try:
        return int(df.duplicated().sum())
    except TypeError:
        normalized = df.map(lambda val: repr(val) if isinstance(val, (list, dict, set)) else val)
        return int(normalized.duplicated().sum())


def validate_dataset(df: pd.DataFrame) -> DatasetValidationReport:
    """Inspect a DataFrame and return counts, schema metadata, and validation warnings."""
    row_count, column_count = df.shape
    is_empty = row_count == 0 or column_count == 0

    warnings: list[str] = []
    if column_count == 0:
        warnings.append("Dataset has no columns.")
    elif row_count == 0:
        warnings.append("Dataset contains headers but has 0 rows.")

    column_summaries: list[ColumnSummary] = []
    total_missing_cells = 0
    all_null_cols: list[str] = []
    high_missing_cols: list[str] = []
    unnamed_cols: list[str] = []

    seen_names: dict[str, int] = {}
    duplicate_col_names: list[str] = []

    for idx in range(column_count):
        col_name = str(df.columns[idx])
        series = df.iloc[:, idx]

        seen_names[col_name] = seen_names.get(col_name, 0) + 1
        if seen_names[col_name] == 2:
            duplicate_col_names.append(col_name)

        if col_name.startswith("Unnamed:") or not col_name.strip():
            unnamed_cols.append(col_name or f"column_{idx}")

        missing_count = int(series.isna().sum())
        non_null_count = row_count - missing_count
        missing_pct = round((missing_count / row_count) * 100.0, 2) if row_count > 0 else 0.0
        total_missing_cells += missing_count

        if row_count > 0:
            if missing_count == row_count:
                all_null_cols.append(col_name)
            elif missing_pct >= 50.0:
                high_missing_cols.append(col_name)

        column_summaries.append(
            ColumnSummary(
                name=col_name,
                dtype=str(series.dtype),
                non_null_count=non_null_count,
                missing_count=missing_count,
                missing_pct=missing_pct,
            )
        )

    duplicate_row_count = _count_duplicate_rows(df)

    if duplicate_col_names:
        warnings.append(f"Duplicate column names detected: {', '.join(duplicate_col_names)}.")
    if unnamed_cols:
        warnings.append(f"Unnamed column(s) detected: {', '.join(unnamed_cols)}.")
    if total_missing_cells > 0:
        warnings.append(f"Dataset contains {total_missing_cells} missing value(s).")
    if all_null_cols:
        warnings.append(f"Column(s) completely empty (100% missing): {', '.join(all_null_cols)}.")
    if high_missing_cols:
        warnings.append(f"Column(s) with >=50% missing values: {', '.join(high_missing_cols)}.")
    if duplicate_row_count > 0:
        warnings.append(f"Dataset contains {duplicate_row_count} duplicate row(s).")

    return DatasetValidationReport(
        row_count=row_count,
        column_count=column_count,
        columns=column_summaries,
        total_missing_cells=total_missing_cells,
        duplicate_row_count=duplicate_row_count,
        is_empty=is_empty,
        warnings=warnings,
    )

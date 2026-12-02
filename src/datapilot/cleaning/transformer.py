"""Deterministic, reversible data cleaning transformers and preview diffs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd


class CleaningError(Exception):
    """Raised when a cleaning operation fails validation or execution."""


@dataclass(frozen=True)
class CleaningDiff:
    """Before/after impact analysis of a cleaning operation."""

    action_description: str
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    missing_before: int
    missing_after: int
    duplicates_before: int
    duplicates_after: int
    affected_columns: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CleaningAction:
    """Specification for a discrete cleaning operation."""

    action_type: Literal["missing_values", "remove_duplicates", "cast_dtype", "rename_column"]
    params: dict[str, Any]


def _count_duplicates(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    try:
        return int(df.duplicated().sum())
    except TypeError:
        normalized = df.map(lambda val: repr(val) if isinstance(val, (list, dict, set)) else val)
        return int(normalized.duplicated().sum())


def handle_missing_values(
    df: pd.DataFrame,
    strategy: Literal["drop_rows", "drop_col", "mean", "median", "mode", "custom"],
    columns: list[str] | None = None,
    custom_value: Any = None,
) -> pd.DataFrame:
    """Handle missing values according to selected strategy on specified columns."""
    result = df.copy(deep=True)
    target_cols = columns if columns is not None else list(df.columns)
    for col in target_cols:
        if col not in result.columns:
            raise CleaningError(f"Target column '{col}' does not exist in dataset.")

    if strategy == "drop_rows":
        return result.dropna(subset=target_cols).reset_index(drop=True)

    if strategy == "drop_col":
        return result.drop(columns=target_cols)

    for col in target_cols:
        series = result[col]
        if series.isna().sum() == 0:
            continue

        if strategy == "mean":
            if not pd.api.types.is_numeric_dtype(series):
                raise CleaningError(f"Cannot compute mean for non-numeric column '{col}'.")
            val = series.mean()
            result[col] = series.fillna(val)

        elif strategy == "median":
            if not pd.api.types.is_numeric_dtype(series):
                raise CleaningError(f"Cannot compute median for non-numeric column '{col}'.")
            val = series.median()
            result[col] = series.fillna(val)

        elif strategy == "mode":
            mode_vals = series.mode(dropna=True)
            if mode_vals.empty:
                raise CleaningError(f"Cannot compute mode for column '{col}' (all values null).")
            result[col] = series.fillna(mode_vals.iloc[0])

        elif strategy == "custom":
            if custom_value is None:
                raise CleaningError("A custom replacement value must be provided.")
            # If target column is numeric and custom value is string representation of number, cast safely
            target_val = custom_value
            if pd.api.types.is_numeric_dtype(series) and isinstance(custom_value, str):
                try:
                    target_val = float(custom_value) if "." in custom_value else int(custom_value)
                except ValueError:
                    raise CleaningError(
                        f"Custom value '{custom_value}' cannot be assigned to numeric column '{col}'."
                    )
            result[col] = series.fillna(target_val)

        else:
            raise CleaningError(f"Unsupported missing value strategy '{strategy}'.")

    return result


def remove_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: Literal["first", "last"] = "first",
) -> pd.DataFrame:
    """Remove duplicate rows based on all or a subset of columns."""
    result = df.copy(deep=True)
    if subset:
        for col in subset:
            if col not in result.columns:
                raise CleaningError(f"Column '{col}' does not exist.")
    try:
        return result.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    except TypeError:
        # Unhashable values
        normalized = result.copy(deep=True)
        cols_to_check = subset if subset else list(result.columns)
        for c in cols_to_check:
            normalized[c] = normalized[c].map(
                lambda v: repr(v) if isinstance(v, (list, dict, set)) else v
            )
        indices = normalized.drop_duplicates(subset=subset, keep=keep).index
        return result.loc[indices].reset_index(drop=True)


def cast_column_dtype(
    df: pd.DataFrame,
    column: str,
    target_dtype: Literal["int", "float", "str", "bool", "datetime"],
) -> pd.DataFrame:
    """Safely cast a column to target data type with validation."""
    if column not in df.columns:
        raise CleaningError(f"Column '{column}' does not exist.")

    result = df.copy(deep=True)
    series = result[column]

    try:
        if target_dtype == "int":
            # Round numeric floats or parse strings
            numeric = pd.to_numeric(series, errors="coerce")
            result[column] = numeric.astype("Int64")
        elif target_dtype == "float":
            result[column] = pd.to_numeric(series, errors="coerce").astype(float)
        elif target_dtype == "str":
            result[column] = series.astype(str)
        elif target_dtype == "bool":
            # Map standard truthy/falsy strings
            result[column] = series.map(
                lambda v: True
                if str(v).lower() in ("true", "1", "yes", "t")
                else (False if str(v).lower() in ("false", "0", "no", "f") else np.nan)
            ).astype("boolean")
        elif target_dtype == "datetime":
            result[column] = pd.to_datetime(series, errors="coerce")
        else:
            raise CleaningError(f"Unsupported target dtype '{target_dtype}'.")
    except Exception as exc:
        raise CleaningError(f"Failed to cast '{column}' to {target_dtype}: {exc}") from exc

    return result


def rename_column(df: pd.DataFrame, old_name: str, new_name: str) -> pd.DataFrame:
    """Rename a column with validation against empty or duplicate names."""
    if old_name not in df.columns:
        raise CleaningError(f"Column '{old_name}' not found.")
    clean_new = new_name.strip()
    if not clean_new:
        raise CleaningError("New column name cannot be empty.")
    if clean_new in df.columns and clean_new != old_name:
        raise CleaningError(f"Column '{clean_new}' already exists in the dataset.")

    result = df.copy(deep=True)
    return result.rename(columns={old_name: clean_new})


def apply_cleaning_action(df: pd.DataFrame, action: CleaningAction) -> pd.DataFrame:
    """Dispatch a CleaningAction on a DataFrame."""
    p = action.params
    if action.action_type == "missing_values":
        return handle_missing_values(
            df,
            strategy=p["strategy"],
            columns=p.get("columns"),
            custom_value=p.get("custom_value"),
        )
    elif action.action_type == "remove_duplicates":
        return remove_duplicates(df, subset=p.get("subset"), keep=p.get("keep", "first"))
    elif action.action_type == "cast_dtype":
        return cast_column_dtype(df, column=p["column"], target_dtype=p["target_dtype"])
    elif action.action_type == "rename_column":
        return rename_column(df, old_name=p["old_name"], new_name=p["new_name"])
    else:
        raise CleaningError(f"Unknown cleaning action type '{action.action_type}'.")


def preview_cleaning_action(
    df: pd.DataFrame, action: CleaningAction
) -> tuple[pd.DataFrame, CleaningDiff]:
    """Execute action on a copy and compute before/after diff metrics."""
    cleaned_df = apply_cleaning_action(df, action)

    # Determine affected columns
    p = action.params
    affected: list[str] = []
    if "columns" in p and p["columns"]:
        affected = list(p["columns"])
    elif "column" in p:
        affected = [str(p["column"])]
    elif "old_name" in p:
        affected = [str(p["old_name"]), str(p.get("new_name", ""))]
    elif "subset" in p and p["subset"]:
        affected = list(p["subset"])

    desc = f"Action: {action.action_type} with parameters {action.params}"

    diff = CleaningDiff(
        action_description=desc,
        rows_before=len(df),
        rows_after=len(cleaned_df),
        cols_before=len(df.columns),
        cols_after=len(cleaned_df.columns),
        missing_before=int(df.isna().sum().sum()),
        missing_after=int(cleaned_df.isna().sum().sum()),
        duplicates_before=_count_duplicates(df),
        duplicates_after=_count_duplicates(cleaned_df),
        affected_columns=affected,
    )
    return cleaned_df, diff

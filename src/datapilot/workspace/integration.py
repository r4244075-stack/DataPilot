"""Dataset integration engine supporting previewed joins and union/append operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from datapilot.workspace.registry import DatasetEntry

JoinType = Literal["inner", "left", "right", "outer"]


class IntegrationError(Exception):
    """Raised when dataset join or append operation fails validation."""


@dataclass(frozen=True)
class JoinPreviewResult:
    """Pre-execution impact simulation for a candidate dataset join."""

    left_name: str
    right_name: str
    left_key: str
    right_key: str
    how: JoinType
    expected_rows: int
    left_matched_rows: int
    left_unmatched_rows: int
    right_matched_rows: int
    right_unmatched_rows: int
    left_duplicate_keys: int
    right_duplicate_keys: int
    is_multiplication_risk: bool
    overlapping_nonkey_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sample_preview: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class AppendPreviewResult:
    """Pre-execution impact simulation for a candidate row append/union."""

    left_name: str
    right_name: str
    total_expected_rows: int
    shared_columns: list[str]
    left_only_columns: list[str]
    right_only_columns: list[str]
    sample_preview: pd.DataFrame = field(default_factory=pd.DataFrame)


def preview_join(
    left_entry: DatasetEntry,
    right_entry: DatasetEntry,
    left_key: str,
    right_key: str,
    how: JoinType = "inner",
) -> JoinPreviewResult:
    """Simulate join execution to evaluate matching, key duplication, and multiplication risk."""
    df_l = left_entry.working_df
    df_r = right_entry.working_df

    if left_key not in df_l.columns:
        raise IntegrationError(f"Join key '{left_key}' not found in left dataset '{left_entry.name}'.")
    if right_key not in df_r.columns:
        raise IntegrationError(f"Join key '{right_key}' not found in right dataset '{right_entry.name}'.")

    # Assess key cardinality
    s_l = df_l[left_key].dropna().astype(str)
    s_r = df_r[right_key].dropna().astype(str)

    dups_l = int(s_l.duplicated().sum())
    dups_r = int(s_r.duplicated().sum())
    multiplication_risk = dups_l > 0 and dups_r > 0

    set_l = set(s_l)
    set_r = set(s_r)
    common_keys = set_l.intersection(set_r)

    l_matched = int(df_l[left_key].astype(str).isin(common_keys).sum())
    l_unmatched = len(df_l) - l_matched
    r_matched = int(df_r[right_key].astype(str).isin(common_keys).sum())
    r_unmatched = len(df_r) - r_matched

    # Check non-key column naming overlaps
    nonkey_l = set(df_l.columns) - {left_key}
    nonkey_r = set(df_r.columns) - {right_key}
    overlap_cols = sorted(list(nonkey_l.intersection(nonkey_r)))

    # Execute candidate sample merge
    merged_sample = execute_join(left_entry, right_entry, left_key, right_key, how=how)
    expected_rows = len(merged_sample)

    warnings: list[str] = []
    if multiplication_risk:
        warnings.append(
            f"Both datasets contain duplicate join keys ({dups_l} on left, {dups_r} on right). Potential Cartesian row multiplication!"
        )
    if l_unmatched > 0 and how in ("inner", "right"):
        warnings.append(f"{l_unmatched} row(s) from '{left_entry.name}' will be omitted by {how.upper()} join.")
    if r_unmatched > 0 and how in ("inner", "left"):
        warnings.append(f"{r_unmatched} row(s) from '{right_entry.name}' will be omitted by {how.upper()} join.")
    if overlap_cols:
        warnings.append(f"Non-key column name collisions will be suffixed: {', '.join(overlap_cols)}.")

    return JoinPreviewResult(
        left_name=left_entry.name,
        right_name=right_entry.name,
        left_key=left_key,
        right_key=right_key,
        how=how,
        expected_rows=expected_rows,
        left_matched_rows=l_matched,
        left_unmatched_rows=l_unmatched,
        right_matched_rows=r_matched,
        right_unmatched_rows=r_unmatched,
        left_duplicate_keys=dups_l,
        right_duplicate_keys=dups_r,
        is_multiplication_risk=multiplication_risk,
        overlapping_nonkey_columns=overlap_cols,
        warnings=warnings,
        sample_preview=merged_sample.head(10),
    )


def execute_join(
    left_entry: DatasetEntry,
    right_entry: DatasetEntry,
    left_key: str,
    right_key: str,
    how: JoinType = "inner",
) -> pd.DataFrame:
    """Execute merge operation producing a clean merged DataFrame without mutating inputs."""
    df_l = left_entry.working_df.copy(deep=True)
    df_r = right_entry.working_df.copy(deep=True)

    # Cast join keys to uniform string representation to avoid type mismatch failure
    df_l[left_key] = df_l[left_key].astype(str)
    df_r[right_key] = df_r[right_key].astype(str)

    suffixes = (f"_{left_entry.dataset_id[:4]}", f"_{right_entry.dataset_id[:4]}")
    merged = pd.merge(
        df_l,
        df_r,
        left_on=left_key,
        right_on=right_key,
        how=how,
        suffixes=suffixes,
    )
    return merged


def preview_append(
    top_entry: DatasetEntry,
    bottom_entry: DatasetEntry,
) -> AppendPreviewResult:
    """Simulate union/append operation evaluating schema alignment."""
    df1 = top_entry.working_df
    df2 = bottom_entry.working_df

    cols1 = set(df1.columns)
    cols2 = set(df2.columns)

    shared = sorted(list(cols1.intersection(cols2)))
    left_only = sorted(list(cols1 - cols2))
    right_only = sorted(list(cols2 - cols1))

    appended = execute_append(top_entry, bottom_entry)

    return AppendPreviewResult(
        left_name=top_entry.name,
        right_name=bottom_entry.name,
        total_expected_rows=len(appended),
        shared_columns=shared,
        left_only_columns=left_only,
        right_only_columns=right_only,
        sample_preview=appended.head(10),
    )


def execute_append(
    top_entry: DatasetEntry,
    bottom_entry: DatasetEntry,
) -> pd.DataFrame:
    """Concatenate two datasets vertically with clean index reset."""
    df1 = top_entry.working_df.copy(deep=True)
    df2 = bottom_entry.working_df.copy(deep=True)
    return pd.concat([df1, df2], axis=0, ignore_index=True)

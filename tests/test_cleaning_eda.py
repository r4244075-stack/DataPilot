"""Focused tests for Phase 2: Exploratory Data Analysis and Data Cleaning."""

from __future__ import annotations

import pandas as pd
import pytest

from datapilot.cleaning.transformer import (
    CleaningAction,
    CleaningError,
    apply_cleaning_action,
    cast_column_dtype,
    handle_missing_values,
    preview_cleaning_action,
    remove_duplicates,
    rename_column,
)
from datapilot.eda.profiler import profile_dataset


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 2, 4, 5],
            "age": [20.0, 30.0, 30.0, None, 50.0],
            "city": ["NY", "SF", "SF", "LA", None],
            "is_active": ["true", "false", "false", "true", "yes"],
        }
    )


def test_eda_profiler(sample_df: pd.DataFrame) -> None:
    profile = profile_dataset(sample_df)

    assert profile.row_count == 5
    assert profile.column_count == 4
    assert profile.duplicate_rows == 1

    # Check numerical summary
    num_map = {n.column: n for n in profile.numerical_columns}
    assert "age" in num_map
    assert num_map["age"].count == 4
    assert num_map["age"].min == 20.0
    assert num_map["age"].max == 50.0

    # Check categorical summary
    cat_map = {c.column: c for c in profile.categorical_columns}
    assert "city" in cat_map
    assert cat_map["city"].top_value == "SF"
    assert cat_map["city"].top_freq == 2

    # Quality insights
    assert any("duplicate" in ins.lower() for ins in profile.data_quality_insights)


def test_handle_missing_values_drop_rows(sample_df: pd.DataFrame) -> None:
    original_copy = sample_df.copy(deep=True)
    res = handle_missing_values(sample_df, strategy="drop_rows", columns=["age"])
    assert len(res) == 4
    assert 4 not in res["id"].values
    # Check original dataset preservation
    pd.testing.assert_frame_equal(sample_df, original_copy)


def test_handle_missing_values_drop_col(sample_df: pd.DataFrame) -> None:
    res = handle_missing_values(sample_df, strategy="drop_col", columns=["city"])
    assert "city" not in res.columns
    assert len(res.columns) == 3


def test_handle_missing_values_imputation(sample_df: pd.DataFrame) -> None:
    # Mean imputation
    res_mean = handle_missing_values(sample_df, strategy="mean", columns=["age"])
    assert res_mean["age"].isna().sum() == 0
    assert res_mean.loc[3, "age"] == 32.5  # (20+30+30+50)/4 = 32.5

    # Median imputation
    res_median = handle_missing_values(sample_df, strategy="median", columns=["age"])
    assert res_median.loc[3, "age"] == 30.0

    # Mode imputation
    res_mode = handle_missing_values(sample_df, strategy="mode", columns=["city"])
    assert res_mode["city"].isna().sum() == 0
    assert res_mode.loc[4, "city"] == "SF"

    # Custom value
    res_custom = handle_missing_values(
        sample_df, strategy="custom", columns=["city"], custom_value="Unknown"
    )
    assert res_custom.loc[4, "city"] == "Unknown"

    # Non-numeric mean error validation
    with pytest.raises(CleaningError, match="non-numeric"):
        handle_missing_values(sample_df, strategy="mean", columns=["city"])


def test_remove_duplicates(sample_df: pd.DataFrame) -> None:
    original_copy = sample_df.copy(deep=True)
    res = remove_duplicates(sample_df)
    assert len(res) == 4
    # Preserves original
    pd.testing.assert_frame_equal(sample_df, original_copy)


def test_cast_column_dtype(sample_df: pd.DataFrame) -> None:
    # Cast to int
    res_int = cast_column_dtype(sample_df, column="age", target_dtype="int")
    assert str(res_int["age"].dtype) == "Int64"

    # Cast to bool
    res_bool = cast_column_dtype(sample_df, column="is_active", target_dtype="bool")
    assert str(res_bool["is_active"].dtype) == "boolean"

    # Non-existent column error
    with pytest.raises(CleaningError, match="does not exist"):
        cast_column_dtype(sample_df, column="nonexistent", target_dtype="int")


def test_rename_column(sample_df: pd.DataFrame) -> None:
    res = rename_column(sample_df, old_name="city", new_name="location")
    assert "location" in res.columns
    assert "city" not in res.columns

    # Invalid new name errors
    with pytest.raises(CleaningError, match="cannot be empty"):
        rename_column(sample_df, old_name="city", new_name="  ")

    with pytest.raises(CleaningError, match="already exists"):
        rename_column(sample_df, old_name="city", new_name="age")


def test_preview_cleaning_action(sample_df: pd.DataFrame) -> None:
    action = CleaningAction(
        action_type="missing_values",
        params={"strategy": "custom", "columns": ["city"], "custom_value": "Austin"},
    )
    cleaned, diff = preview_cleaning_action(sample_df, action)

    assert diff.missing_before == 2  # 1 in age, 1 in city
    assert diff.missing_after == 1   # city filled, age remains
    assert diff.rows_before == diff.rows_after == 5
    assert cleaned.loc[4, "city"] == "Austin"
    # Ensure sample_df not mutated
    assert pd.isna(sample_df.loc[4, "city"])

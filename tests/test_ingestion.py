"""Focused tests for Phase 1 data ingestion and validation."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from datapilot.ingestion import (
    DatasetLoadError,
    list_excel_sheets,
    list_sqlite_tables,
    load_dataset,
    load_sqlite_table,
    validate_dataset,
)


def test_load_csv_bytes_and_encoding_fallback() -> None:
    csv_bytes = "name,city,score\nAlice,São Paulo,10\nBob,Zürich,\n".encode("latin-1")
    df = load_dataset(csv_bytes, filename="sample.csv")

    assert df.shape == (2, 3)
    assert list(df.columns) == ["name", "city", "score"]
    assert df.loc[0, "city"] == "São Paulo"
    assert pd.isna(df.loc[1, "score"])


def test_load_excel_sheets_and_selection() -> None:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"a": [1, 2]}).to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame({"b": ["x", "y", "z"]}).to_excel(writer, sheet_name="Details", index=False)

    raw = buf.getvalue()
    sheets = list_excel_sheets(raw, filename="workbook.xlsx")
    assert sheets == ["Summary", "Details"]

    df_details = load_dataset(raw, filename="workbook.xlsx", sheet_name="Details")
    assert df_details.shape == (3, 1)
    assert list(df_details.columns) == ["b"]


def test_load_json_and_parquet() -> None:
    json_bytes = b'[{"id": 1, "val": 10.5}, {"id": 2, "val": null}]'
    df_json = load_dataset(json_bytes, filename="records.json")
    assert df_json.shape == (2, 2)
    assert pd.isna(df_json.loc[1, "val"])

    parquet_buf = io.BytesIO()
    df_json.to_parquet(parquet_buf, engine="pyarrow", index=False)
    df_parquet = load_dataset(parquet_buf.getvalue(), filename="records.parquet")
    assert df_parquet.equals(df_json)


def test_sqlite_list_and_load_from_path_and_bytes(tmp_path: Path) -> None:
    db_path = tmp_path / "analytics.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE orders (id INTEGER, amount REAL)")
        conn.execute("INSERT INTO orders VALUES (1, 25.5), (2, NULL), (1, 25.5)")
        conn.execute("CREATE TABLE customers (id INTEGER, name TEXT)")
        conn.execute("INSERT INTO customers VALUES (10, 'Ada')")

    assert list_sqlite_tables(db_path) == ["customers", "orders"]

    df_orders = load_sqlite_table(db_path, "orders")
    assert df_orders.shape == (3, 2)

    db_bytes = db_path.read_bytes()
    assert list_sqlite_tables(db_bytes) == ["customers", "orders"]
    df_customers = load_dataset(db_bytes, filename="analytics.sqlite", table_name="customers")
    assert df_customers.to_dict(orient="records") == [{"id": 10, "name": "Ada"}]


def test_invalid_files_and_errors(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError, match="Unsupported file format"):
        load_dataset(b"hello", filename="notes.txt")

    with pytest.raises(DatasetLoadError, match="empty"):
        load_dataset(b"   \n ", filename="empty.csv")

    with pytest.raises(DatasetLoadError, match="Invalid JSON"):
        load_dataset(b"{not valid json", filename="bad.json")

    with pytest.raises(DatasetLoadError, match="Excel workbook"):
        list_excel_sheets(b"not an excel file", filename="bad.xlsx")

    bad_db = tmp_path / "corrupt.db"
    bad_db.write_bytes(b"not sqlite")
    with pytest.raises(DatasetLoadError, match="SQLite"):
        list_sqlite_tables(bad_db)

    valid_db = tmp_path / "valid.db"
    with sqlite3.connect(valid_db) as conn:
        conn.execute("CREATE TABLE items (id INTEGER)")
    with pytest.raises(DatasetLoadError, match="not found"):
        load_sqlite_table(valid_db, "missing_table")


def test_validate_empty_dataset() -> None:
    empty_df = pd.DataFrame()
    report = validate_dataset(empty_df)
    assert report.is_empty is True
    assert report.row_count == 0
    assert report.column_count == 0
    assert report.duplicate_row_count == 0
    assert any("no columns" in w.lower() for w in report.warnings)

    header_only = pd.DataFrame(columns=["a", "b"])
    header_report = validate_dataset(header_only)
    assert header_report.is_empty is True
    assert header_report.row_count == 0
    assert header_report.column_count == 2
    assert any("0 rows" in w.lower() for w in header_report.warnings)


def test_validate_missing_duplicates_and_preserves_original_data() -> None:
    df = pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "score": [10.0, 10.0, None, None],
            "empty_col": [None, None, None, None],
        }
    )
    snapshot = df.copy(deep=True)

    report = validate_dataset(df)

    assert report.is_empty is False
    assert report.row_count == 4
    assert report.column_count == 3
    assert report.total_missing_cells == 6
    assert report.duplicate_row_count == 1

    col_map = {col.name: col for col in report.columns}
    assert col_map["score"].missing_count == 2
    assert col_map["score"].missing_pct == 50.0
    assert col_map["empty_col"].missing_count == 4
    assert col_map["empty_col"].missing_pct == 100.0

    assert any("missing value" in w.lower() for w in report.warnings)
    assert any("duplicate row" in w.lower() for w in report.warnings)
    assert any("100% missing" in w.lower() for w in report.warnings)

    # Ensure original DataFrame is completely unmodified
    pd.testing.assert_frame_equal(df, snapshot)


def test_validate_unhashable_json_values_duplicates() -> None:
    df = pd.DataFrame({"id": [1, 1], "tags": [["a", "b"], ["a", "b"]]})
    report = validate_dataset(df)
    assert report.duplicate_row_count == 1

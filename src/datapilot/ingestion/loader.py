"""Reusable dataset loading utilities for CSV, Excel, JSON, Parquet, and SQLite."""

from __future__ import annotations

import io
import json
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator

import pandas as pd

TABULAR_EXTENSIONS = {".csv", ".xlsx", ".xlsm", ".json", ".parquet"}
SQLITE_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}
SUPPORTED_EXTENSIONS = TABULAR_EXTENSIONS | SQLITE_EXTENSIONS

_CSV_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


class DatasetLoadError(Exception):
    """Raised when an uploaded file or database table cannot be loaded."""


def _read_bytes(source: bytes | BinaryIO | str | Path) -> bytes:
    """Read raw bytes from bytes, file-like stream, or filesystem path."""
    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise DatasetLoadError(f"File not found: {path}")
        return path.read_bytes()
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        if isinstance(data, str):
            return data.encode("utf-8")
        return bytes(data)
    raise DatasetLoadError("Unsupported input source type.")


def _infer_extension(source: bytes | BinaryIO | str | Path, filename: str | None) -> str:
    """Resolve lowercase file suffix from filename or path."""
    if filename:
        ext = Path(filename).suffix.lower()
    elif isinstance(source, (str, Path)):
        ext = Path(source).suffix.lower()
    elif hasattr(source, "name") and isinstance(source.name, str):
        ext = Path(source.name).suffix.lower()
    else:
        raise DatasetLoadError("Filename with extension is required for stream or bytes input.")

    if not ext:
        raise DatasetLoadError("File extension is missing; cannot determine file format.")
    if ext == ".xls":
        raise DatasetLoadError(
            "Legacy .xls format is not supported. Please save the workbook as .xlsx or .csv."
        )
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DatasetLoadError(f"Unsupported file format '{ext}'. Supported formats: {supported}.")
    return ext


@contextmanager
def _sqlite_connection(db_source: bytes | BinaryIO | str | Path) -> Iterator[sqlite3.Connection]:
    """Yield a read-only SQLite connection from a path or raw bytes/stream."""
    temp_path: Path | None = None
    try:
        if isinstance(db_source, (str, Path)):
            path = Path(db_source)
            if not path.exists() or not path.is_file():
                raise DatasetLoadError(f"SQLite database file not found: {path}")
            target_path = path
        else:
            raw = _read_bytes(db_source)
            if not raw:
                raise DatasetLoadError("SQLite database file is empty.")
            with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tmp:
                tmp.write(raw)
                temp_path = Path(tmp.name)
            target_path = temp_path

        conn = sqlite3.connect(f"file:{target_path}?mode=ro", uri=True)
        try:
            # Verify header / schema readability immediately.
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1")
            yield conn
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        raise DatasetLoadError(f"Invalid or corrupted SQLite database: {exc}") from exc
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def list_excel_sheets(
    source: bytes | BinaryIO | str | Path,
    filename: str | None = None,
) -> list[str]:
    """Return available sheet names in an Excel (.xlsx / .xlsm) workbook."""
    ext = _infer_extension(source, filename)
    if ext not in {".xlsx", ".xlsm"}:
        raise DatasetLoadError(f"Expected an Excel (.xlsx/.xlsm) file, got '{ext}'.")

    raw = _read_bytes(source)
    if not raw:
        raise DatasetLoadError("Excel file is empty.")

    try:
        with pd.ExcelFile(io.BytesIO(raw), engine="openpyxl") as excel_file:
            sheets = list(excel_file.sheet_names)
    except Exception as exc:
        raise DatasetLoadError(f"Failed to read Excel workbook: {exc}") from exc

    if not sheets:
        raise DatasetLoadError("Excel workbook contains no sheets.")
    return sheets


def list_sqlite_tables(db_source: bytes | BinaryIO | str | Path) -> list[str]:
    """Return user table names from a SQLite database."""
    with _sqlite_connection(db_source) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        ).fetchall()
    tables = [row[0] for row in rows]
    if not tables:
        raise DatasetLoadError("SQLite database contains no user tables.")
    return tables


def load_sqlite_table(
    db_source: bytes | BinaryIO | str | Path,
    table_name: str,
) -> pd.DataFrame:
    """Load a specific table from a SQLite database without modifying stored data."""
    if not table_name:
        raise DatasetLoadError("A table name must be selected to load from SQLite.")

    tables = list_sqlite_tables(db_source)
    if table_name not in tables:
        raise DatasetLoadError(f"Table '{table_name}' was not found in the SQLite database.")

    quoted_table = '"' + table_name.replace('"', '""') + '"'
    with _sqlite_connection(db_source) as conn:
        try:
            return pd.read_sql_query(f"SELECT * FROM {quoted_table}", conn)
        except Exception as exc:
            raise DatasetLoadError(f"Failed to load SQLite table '{table_name}': {exc}") from exc


def _load_csv(raw: bytes) -> pd.DataFrame:
    """Load CSV bytes with encoding fallback and clear error reporting."""
    if not raw.strip():
        raise DatasetLoadError("CSV file is empty.")

    last_decode_error: UnicodeDecodeError | None = None
    for encoding in _CSV_ENCODINGS:
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_decode_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DatasetLoadError("CSV file contains no parseable data.") from exc
        except Exception as exc:
            raise DatasetLoadError(f"Failed to parse CSV file: {exc}") from exc

    raise DatasetLoadError(f"Unable to decode CSV file: {last_decode_error}")


def _load_json(raw: bytes) -> pd.DataFrame:
    """Load tabular JSON (records, columns, or newline-delimited JSON)."""
    if not raw.strip():
        raise DatasetLoadError("JSON file is empty.")

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetLoadError(f"JSON file must be UTF-8 encoded: {exc}") from exc

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            return pd.read_json(io.StringIO(text), lines=True)
        except Exception as exc:
            raise DatasetLoadError(f"Invalid JSON format: {exc}") from exc

    if isinstance(parsed, list):
        if not parsed:
            return pd.DataFrame()
        if all(isinstance(item, dict) for item in parsed):
            return pd.DataFrame(parsed)
        return pd.DataFrame({"value": parsed})

    if isinstance(parsed, dict):
        if not parsed:
            return pd.DataFrame()
        try:
            return pd.DataFrame(parsed)
        except ValueError:
            return pd.json_normalize(parsed)

    raise DatasetLoadError("JSON root must be an array of records, an object, or JSON Lines.")


def load_dataset(
    source: bytes | BinaryIO | str | Path,
    filename: str | None = None,
    sheet_name: str | int | None = 0,
    table_name: str | None = None,
) -> pd.DataFrame:
    """Load a dataset from CSV, Excel, JSON, Parquet, or SQLite into a DataFrame."""
    ext = _infer_extension(source, filename)

    if ext in SQLITE_EXTENSIONS:
        if table_name is None:
            tables = list_sqlite_tables(source)
            if len(tables) == 1:
                table_name = tables[0]
            else:
                raise DatasetLoadError(
                    "SQLite database has multiple tables. Please specify a table_name."
                )
        return load_sqlite_table(source, table_name)

    raw = _read_bytes(source)
    if ext == ".csv":
        return _load_csv(raw)

    if ext in {".xlsx", ".xlsm"}:
        if not raw:
            raise DatasetLoadError("Excel file is empty.")
        try:
            target_sheet = 0 if sheet_name is None else sheet_name
            return pd.read_excel(io.BytesIO(raw), sheet_name=target_sheet, engine="openpyxl")
        except Exception as exc:
            raise DatasetLoadError(f"Failed to load Excel sheet '{sheet_name}': {exc}") from exc

    if ext == ".json":
        return _load_json(raw)

    if ext == ".parquet":
        if not raw:
            raise DatasetLoadError("Parquet file is empty.")
        try:
            return pd.read_parquet(io.BytesIO(raw), engine="pyarrow")
        except Exception as exc:
            raise DatasetLoadError(f"Failed to load Parquet file: {exc}") from exc

    raise DatasetLoadError(f"Unsupported file format: {ext}")

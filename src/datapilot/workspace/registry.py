"""Multi-dataset workspace registry and metadata models for DataPilot."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterator

import pandas as pd

from datapilot.eda.profiler import DatasetEDAProfile, profile_dataset
from datapilot.ingestion.validator import DatasetValidationReport, validate_dataset


def sanitize_dataset_id(name: str) -> str:
    """Generate a clean slug identifier from a dataset name."""
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return clean or f"ds_{uuid.uuid4().hex[:6]}"


@dataclass
class DatasetEntry:
    """Represents an independent dataset inside the DataPilot workspace."""

    dataset_id: str
    name: str
    source_filename: str
    format_type: str
    original_df: pd.DataFrame
    working_df: pd.DataFrame
    sheet_or_table: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    lineage: list[str] = field(default_factory=list)
    validation_report: DatasetValidationReport | None = None
    eda_profile: DatasetEDAProfile | None = None

    def refresh_diagnostics(self) -> None:
        """Recompute validation metrics and EDA profile on the working DataFrame."""
        self.validation_report = validate_dataset(self.working_df)
        self.eda_profile = profile_dataset(self.working_df)

    def reset_working_copy(self) -> None:
        """Reset the working dataset to a fresh deep copy of the original uploaded dataset."""
        self.working_df = self.original_df.copy(deep=True)
        self.refresh_diagnostics()

    @property
    def row_count(self) -> int:
        return len(self.working_df)

    @property
    def column_count(self) -> int:
        return len(self.working_df.columns)

    @property
    def memory_kb(self) -> float:
        return round(float(self.working_df.memory_usage(deep=True).sum() / 1024.0), 2)


class WorkspaceRegistry:
    """In-memory dataset registry maintaining stable IDs, isolation, and lineage."""

    def __init__(self) -> None:
        self._datasets: dict[str, DatasetEntry] = {}
        self._active_id: str | None = None

    def __len__(self) -> int:
        return len(self._datasets)

    def __iter__(self) -> Iterator[DatasetEntry]:
        return iter(self._datasets.values())

    def contains(self, dataset_id: str) -> bool:
        return dataset_id in self._datasets

    def list_datasets(self) -> list[DatasetEntry]:
        return list(self._datasets.values())

    def get(self, dataset_id: str) -> DatasetEntry | None:
        return self._datasets.get(dataset_id)

    def get_active(self) -> DatasetEntry | None:
        if self._active_id and self._active_id in self._datasets:
            return self._datasets[self._active_id]
        if self._datasets:
            first_id = next(iter(self._datasets))
            self._active_id = first_id
            return self._datasets[first_id]
        return None

    def set_active(self, dataset_id: str) -> None:
        if dataset_id not in self._datasets:
            raise KeyError(f"Dataset '{dataset_id}' does not exist in workspace.")
        self._active_id = dataset_id

    def register(
        self,
        name: str,
        df: pd.DataFrame,
        source_filename: str,
        format_type: str,
        sheet_or_table: str | None = None,
        lineage: list[str] | None = None,
    ) -> DatasetEntry:
        """Register a new dataset preserving a deep copy of original data."""
        base_id = sanitize_dataset_id(name)
        dataset_id = base_id
        counter = 1
        while dataset_id in self._datasets:
            dataset_id = f"{base_id}_{counter}"
            counter += 1

        original_copy = df.copy(deep=True)
        working_copy = df.copy(deep=True)

        entry = DatasetEntry(
            dataset_id=dataset_id,
            name=name,
            source_filename=source_filename,
            format_type=format_type,
            original_df=original_copy,
            working_df=working_copy,
            sheet_or_table=sheet_or_table,
            lineage=lineage or [f"Ingested from '{source_filename}' ({format_type.upper()})"],
        )
        entry.refresh_diagnostics()
        self._datasets[dataset_id] = entry

        if self._active_id is None:
            self._active_id = dataset_id
        return entry

    def remove(self, dataset_id: str) -> bool:
        """Safely remove a dataset from the workspace registry."""
        if dataset_id in self._datasets:
            del self._datasets[dataset_id]
            if self._active_id == dataset_id:
                self._active_id = next(iter(self._datasets)) if self._datasets else None
            return True
        return False

    def clear(self) -> None:
        self._datasets.clear()
        self._active_id = None

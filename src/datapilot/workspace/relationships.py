"""Automatic relationship detection and schema compatibility analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from datapilot.workspace.registry import DatasetEntry


def _normalize_name(name: str) -> str:
    """Normalize column names for fuzzy key matching (e.g. employee_id -> employeeid)."""
    return re.sub(r"[^a-zA-Z0-9]+", "", str(name).lower())


@dataclass(frozen=True)
class SuggestedRelationship:
    """Predicted foreign key or shared entity relationship between two datasets."""

    left_dataset_id: str
    left_dataset_name: str
    left_column: str
    right_dataset_id: str
    right_dataset_name: str
    right_column: str
    confidence: float
    reason: str
    left_has_duplicates: bool
    left_has_nulls: bool
    right_has_duplicates: bool
    right_has_nulls: bool
    overlap_ratio: float


def detect_relationships(datasets: Sequence[DatasetEntry]) -> list[SuggestedRelationship]:
    """Scan all pairwise dataset combinations to infer candidate join relationships."""
    if len(datasets) < 2:
        return []

    suggestions: list[SuggestedRelationship] = []

    for i in range(len(datasets)):
        for j in range(i + 1, len(datasets)):
            ds1 = datasets[i]
            ds2 = datasets[j]

            df1 = ds1.working_df
            df2 = ds2.working_df

            if df1.empty or df2.empty:
                continue

            for col1 in df1.columns:
                norm1 = _normalize_name(col1)
                s1 = df1[col1].dropna()
                if len(s1) == 0:
                    continue

                for col2 in df2.columns:
                    norm2 = _normalize_name(col2)
                    s2 = df2[col2].dropna()
                    if len(s2) == 0:
                        continue

                    # Name Match Scoring
                    name_score = 0.0
                    reason_parts = []
                    if norm1 == norm2:
                        name_score = 0.65
                        reason_parts.append(f"Identical normalized column name ('{col1}')")
                    elif (
                        (norm1.endswith("id") and norm2.endswith("id"))
                        or (norm1.endswith("code") and norm2.endswith("code"))
                        or (norm1.endswith("code") and "dept" in norm2)
                        or (norm2.endswith("code") and "dept" in norm1)
                        or (norm1 in norm2 or norm2 in norm1)
                    ):
                        name_score = 0.50
                        reason_parts.append(f"Matching entity identifier pattern ('{col1}' ~ '{col2}')")

                    if name_score == 0.0:
                        continue

                    # Type & Overlap Analysis
                    vals1 = set(s1.astype(str).unique())
                    vals2 = set(s2.astype(str).unique())

                    intersection = vals1.intersection(vals2)
                    if not intersection:
                        continue

                    min_distinct = min(len(vals1), len(vals2))
                    overlap_ratio = round(len(intersection) / float(min_distinct), 3) if min_distinct > 0 else 0.0

                    # Adjust confidence based on value intersection
                    confidence = name_score + (overlap_ratio * 0.35)
                    confidence = min(0.99, round(confidence, 2))

                    reason_parts.append(f"{len(intersection)} overlapping values ({int(overlap_ratio * 100)}% coverage)")

                    # Null and duplicate diagnostics
                    left_has_dups = bool(df1[col1].duplicated().any())
                    left_has_nulls = bool(df1[col1].isna().any())
                    right_has_dups = bool(df2[col2].duplicated().any())
                    right_has_nulls = bool(df2[col2].isna().any())

                    suggestions.append(
                        SuggestedRelationship(
                            left_dataset_id=ds1.dataset_id,
                            left_dataset_name=ds1.name,
                            left_column=str(col1),
                            right_dataset_id=ds2.dataset_id,
                            right_dataset_name=ds2.name,
                            right_column=str(col2),
                            confidence=confidence,
                            reason="; ".join(reason_parts),
                            left_has_duplicates=left_has_dups,
                            left_has_nulls=left_has_nulls,
                            right_has_duplicates=right_has_dups,
                            right_has_nulls=right_has_nulls,
                            overlap_ratio=overlap_ratio,
                        )
                    )

    # Sort descending by confidence score
    suggestions.sort(key=lambda s: s.confidence, reverse=True)
    return suggestions

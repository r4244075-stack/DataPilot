"""Workspace-level multi-dataset data quality and referential integrity auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import pandas as pd

from datapilot.workspace.registry import DatasetEntry
from datapilot.workspace.relationships import SuggestedRelationship


@dataclass(frozen=True)
class IntegrityIssue:
    """Reported referential integrity or cross-dataset anomaly."""

    severity: str  # 'HIGH', 'MEDIUM', 'INFO'
    category: str
    description: str
    source_dataset: str
    target_dataset: str | None = None
    affected_count: int = 0
    sample_values: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class WorkspaceQualityReport:
    """Aggregated workspace quality assessment."""

    total_datasets: int
    issues: list[IntegrityIssue] = field(default_factory=list)
    relationships_audited: int = 0


def audit_workspace_quality(
    datasets: Sequence[DatasetEntry],
    relationships: Sequence[SuggestedRelationship] | None = None,
) -> WorkspaceQualityReport:
    """Run comprehensive referential integrity and consistency checks across workspace datasets."""
    issues: list[IntegrityIssue] = []

    ds_map = {ds.dataset_id: ds for ds in datasets}

    # 1. Primary Key Duplication Audits
    for ds in datasets:
        df = ds.working_df
        for col in df.columns:
            name_lower = str(col).lower()
            if name_lower.endswith("_id") or name_lower == "id" or name_lower.endswith("code"):
                dups = df[df[col].duplicated(keep=False)]
                if not dups.empty:
                    cnt = int(dups[col].nunique())
                    samples = [str(x) for x in dups[col].dropna().unique()[:5]]
                    issues.append(
                        IntegrityIssue(
                            severity="HIGH" if name_lower in ("id", f"{ds.dataset_id}_id") else "MEDIUM",
                            category="Duplicate Key / Identifier",
                            description=f"Column '{col}' in '{ds.name}' contains duplicate values despite ID/Key naming pattern.",
                            source_dataset=ds.name,
                            affected_count=cnt,
                            sample_values=samples,
                        )
                    )

    # 2. Referential Integrity across suggested relationships
    if relationships:
        for rel in relationships:
            left_ds = ds_map.get(rel.left_dataset_id)
            right_ds = ds_map.get(rel.right_dataset_id)
            if not left_ds or not right_ds:
                continue

            s_left = left_ds.working_df[rel.left_column].dropna().astype(str)
            s_right = right_ds.working_df[rel.right_column].dropna().astype(str)

            set_left = set(s_left)
            set_right = set(s_right)

            # Check unreferenced keys (orphan records)
            unmatched_in_right = set_left - set_right
            if unmatched_in_right:
                issues.append(
                    IntegrityIssue(
                        severity="MEDIUM",
                        category="Referential Integrity Gap",
                        description=(
                            f"Values in '{left_ds.name}.{rel.left_column}' are missing from target '{right_ds.name}.{rel.right_column}' "
                            f"(Potential orphan records)."
                        ),
                        source_dataset=left_ds.name,
                        target_dataset=right_ds.name,
                        affected_count=len(unmatched_in_right),
                        sample_values=list(unmatched_in_right)[:5],
                    )
                )

            # Inconsistent Data Types for matching keys
            dtype_l = str(left_ds.working_df[rel.left_column].dtype)
            dtype_r = str(right_ds.working_df[rel.right_column].dtype)
            if dtype_l != dtype_r:
                issues.append(
                    IntegrityIssue(
                        severity="INFO",
                        category="Type Inconsistency",
                        description=f"Relationship '{left_ds.name}.{rel.left_column}' ({dtype_l}) and '{right_ds.name}.{rel.right_column}' ({dtype_r}) have differing column data types.",
                        source_dataset=left_ds.name,
                        target_dataset=right_ds.name,
                        affected_count=0,
                        sample_values=[dtype_l, dtype_r],
                    )
                )

    return WorkspaceQualityReport(
        total_datasets=len(datasets),
        issues=issues,
        relationships_audited=len(relationships) if relationships else 0,
    )

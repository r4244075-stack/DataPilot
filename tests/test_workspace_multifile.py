"""Comprehensive unit and integration tests for Phase 10 & 11 multi-file workspace."""

from __future__ import annotations

import io
import sqlite3
import pandas as pd
import pytest

from datapilot.ai.analyst import ask_workspace_analyst
from datapilot.reporting.workspace_report import generate_workspace_report
from datapilot.workspace.integration import (
    IntegrationError,
    execute_append,
    execute_join,
    preview_append,
    preview_join,
)
from datapilot.workspace.quality import audit_workspace_quality
from datapilot.workspace.registry import DatasetEntry, WorkspaceRegistry
from datapilot.workspace.relationships import detect_relationships


@pytest.fixture
def workspace_fixture() -> WorkspaceRegistry:
    """Fixture providing realistic multi-table relational schema: Employees, Departments, Attendance."""
    registry = WorkspaceRegistry()

    # 1. Employees Dataset
    df_emp = pd.DataFrame(
        {
            "employee_id": [101, 102, 103, 104],
            "name": ["Alice Smith", "Bob Jones", "Charlie Brown", "Diana Prince"],
            "dept_code": ["ENG", "HR", "ENG", "MKT"],
            "salary": [95000, 65000, 105000, 80000],
        }
    )
    registry.register(name="Employees", df=df_emp, source_filename="employees.csv", format_type="csv")

    # 2. Departments Dataset
    df_dept = pd.DataFrame(
        {
            "department_code": ["ENG", "HR", "MKT", "FIN"],
            "department_name": ["Engineering", "Human Resources", "Marketing", "Finance"],
            "budget": [500000, 150000, 250000, 300000],
        }
    )
    registry.register(name="Departments", df=df_dept, source_filename="departments.xlsx", format_type="xlsx")

    # 3. Attendance Dataset (Contains one orphan employee_id 999)
    df_att = pd.DataFrame(
        {
            "employee_id": [101, 102, 103, 999],
            "days_present": [220, 210, 215, 180],
            "days_absent": [5, 15, 10, 45],
        }
    )
    registry.register(name="Attendance", df=df_att, source_filename="attendance.parquet", format_type="parquet")

    return registry


def test_workspace_registry_lifecycle(workspace_fixture: WorkspaceRegistry) -> None:
    assert len(workspace_fixture) == 3
    assert workspace_fixture.contains("employees")
    assert workspace_fixture.contains("departments")
    assert workspace_fixture.contains("attendance")

    active = workspace_fixture.get_active()
    assert active is not None
    assert active.dataset_id == "employees"

    # Switch active
    workspace_fixture.set_active("departments")
    assert workspace_fixture.get_active().dataset_id == "departments"

    # Deep copy verification: modifying working copy does NOT mutate original_df
    dept_entry = workspace_fixture.get("departments")
    dept_entry.working_df.loc[0, "budget"] = 999999
    assert dept_entry.working_df.loc[0, "budget"] == 999999
    assert dept_entry.original_df.loc[0, "budget"] == 500000

    # Reset working copy
    dept_entry.reset_working_copy()
    assert dept_entry.working_df.loc[0, "budget"] == 500000

    # Removal
    removed = workspace_fixture.remove("attendance")
    assert removed is True
    assert len(workspace_fixture) == 2
    assert not workspace_fixture.contains("attendance")


def test_automatic_relationship_detection(workspace_fixture: WorkspaceRegistry) -> None:
    rels = detect_relationships(workspace_fixture.list_datasets())
    assert len(rels) >= 2

    # Expect employee_id matching between Employees & Attendance
    emp_att_rel = next(
        (
            r
            for r in rels
            if (r.left_dataset_id == "employees" and r.right_dataset_id == "attendance")
            or (r.left_dataset_id == "attendance" and r.right_dataset_id == "employees")
        ),
        None,
    )
    assert emp_att_rel is not None
    assert emp_att_rel.confidence >= 0.70

    # Expect dept_code ↔ department_code matching between Employees & Departments
    emp_dept_rel = next(
        (
            r
            for r in rels
            if (r.left_dataset_id == "employees" and r.right_dataset_id == "departments")
            or (r.left_dataset_id == "departments" and r.right_dataset_id == "employees")
        ),
        None,
    )
    assert emp_dept_rel is not None
    assert emp_dept_rel.confidence >= 0.70


def test_dataset_integration_joins(workspace_fixture: WorkspaceRegistry) -> None:
    ds_emp = workspace_fixture.get("employees")
    ds_dept = workspace_fixture.get("departments")

    # Preview Join
    preview = preview_join(ds_emp, ds_dept, left_key="dept_code", right_key="department_code", how="inner")
    assert preview.expected_rows == 4
    assert preview.left_matched_rows == 4
    assert preview.is_multiplication_risk is False

    # Execute Join
    merged = execute_join(ds_emp, ds_dept, left_key="dept_code", right_key="department_code", how="inner")
    assert len(merged) == 4
    assert "department_name" in merged.columns
    assert "salary" in merged.columns

    # Left join with unreferenced key (FIN in departments has no employees)
    merged_outer = execute_join(ds_dept, ds_emp, left_key="department_code", right_key="dept_code", how="left")
    assert len(merged_outer) == 5  # 4 matched + FIN with NaN


def test_dataset_integration_append() -> None:
    ds1 = DatasetEntry(
        dataset_id="q1",
        name="Q1",
        source_filename="q1.csv",
        format_type="csv",
        original_df=pd.DataFrame({"id": [1, 2], "rev": [100, 200]}),
        working_df=pd.DataFrame({"id": [1, 2], "rev": [100, 200]}),
    )
    ds2 = DatasetEntry(
        dataset_id="q2",
        name="Q2",
        source_filename="q2.csv",
        format_type="csv",
        original_df=pd.DataFrame({"id": [3, 4], "rev": [300, 400], "notes": ["a", "b"]}),
        working_df=pd.DataFrame({"id": [3, 4], "rev": [300, 400], "notes": ["a", "b"]}),
    )
    prev = preview_append(ds1, ds2)
    assert prev.total_expected_rows == 4
    assert set(prev.shared_columns) == {"id", "rev"}
    assert prev.right_only_columns == ["notes"]

    appended = execute_append(ds1, ds2)
    assert len(appended) == 4
    assert list(appended["id"]) == [1, 2, 3, 4]


def test_cross_dataset_quality_audit(workspace_fixture: WorkspaceRegistry) -> None:
    rels = detect_relationships(workspace_fixture.list_datasets())
    qa_report = audit_workspace_quality(workspace_fixture.list_datasets(), rels)

    assert qa_report.total_datasets == 3
    # Orphan record 999 in Attendance should be flagged as referential integrity gap
    orphan_issue = next((i for i in qa_report.issues if "orphan" in i.description.lower()), None)
    assert orphan_issue is not None
    assert "attendance" in orphan_issue.source_dataset.lower() or "employees" in orphan_issue.source_dataset.lower()


def test_multi_dataset_ai_analyst(workspace_fixture: WorkspaceRegistry) -> None:
    # 1. Cross-table aggregation query: department salary
    resp_sal = ask_workspace_analyst(workspace_fixture, "Which department has the highest average salary?")
    assert "Engineering" in resp_sal.answer or "ENG" in resp_sal.answer
    assert resp_sal.supporting_data is not None

    # 2. Cross-table headcount query
    resp_count = ask_workspace_analyst(workspace_fixture, "Compare employee counts across departments")
    assert "ENG" in resp_count.answer or "Engineering" in resp_count.answer
    assert resp_count.supporting_data is not None


def test_workspace_consolidated_report(workspace_fixture: WorkspaceRegistry) -> None:
    rels = detect_relationships(workspace_fixture.list_datasets())
    qa_report = audit_workspace_quality(workspace_fixture.list_datasets(), rels)
    html = generate_workspace_report(workspace_fixture.list_datasets(), rels, qa_report)

    assert "<!DOCTYPE html>" in html
    assert "DataPilot Multi-Dataset Workspace Report" in html
    assert "Employees" in html
    assert "Departments" in html
    assert "Attendance" in html

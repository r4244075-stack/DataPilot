"""Safe, deterministic natural language analytics query parser and analyst."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from datapilot.analytics.anomaly import detect_iqr_outliers
from datapilot.analytics.stats import compute_correlation_matrix
from datapilot.eda.profiler import profile_dataset
from datapilot.workspace.integration import execute_join
from datapilot.workspace.registry import DatasetEntry, WorkspaceRegistry
from datapilot.workspace.relationships import SuggestedRelationship, detect_relationships


@dataclass(frozen=True)
class AnalystResponse:
    """Natural-language analyst answer with supporting evidence and suggested follow-ups."""

    intent: str
    answer: str
    evidence: list[str] = field(default_factory=list)
    suggested_questions: list[str] = field(default_factory=list)
    supporting_data: pd.DataFrame | None = None


def ask_data_analyst(df: pd.DataFrame, question: str) -> AnalystResponse:
    """Analyze a user natural language question safely without executing arbitrary code."""
    if df.empty:
        return AnalystResponse(
            intent="empty_dataset",
            answer="The current working dataset is empty. Please load or restore a dataset first.",
            evidence=["Dataset shape is (0, 0)."],
            suggested_questions=["How do I load a CSV or Excel file?"],
        )

    q = question.strip().lower()
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    cat_cols = list(df.select_dtypes(exclude=[np.number]).columns)

    # Match target column if mentioned
    matched_col = None
    for col in df.columns:
        if str(col).lower() in q:
            matched_col = str(col)
            break

    # Intent 1: Missing values & data quality
    if any(k in q for k in ["missing", "null", "empty", "na", "quality"]):
        total_missing = int(df.isna().sum().sum())
        total_cells = df.size
        pct = round((total_missing / total_cells) * 100.0, 2) if total_cells > 0 else 0.0
        missing_by_col = df.isna().sum()
        cols_with_missing = missing_by_col[missing_by_col > 0]

        evidence = [
            f"Total cells: {total_cells:,}",
            f"Total missing cells: {total_missing:,} ({pct}%)",
        ]
        if not cols_with_missing.empty:
            top_missing = [f"'{c}' ({cnt} nulls)" for c, cnt in cols_with_missing.items()]
            evidence.append(f"Columns with missing values: {', '.join(top_missing)}")
            ans = f"The dataset contains {total_missing:,} missing values across {len(cols_with_missing)} column(s)."
        else:
            ans = "The dataset has zero missing values. All cells are completely populated."

        return AnalystResponse(
            intent="missing_values",
            answer=ans,
            evidence=evidence,
            suggested_questions=[
                "Are there any duplicate rows in this data?",
                "What are the numerical summaries?",
                "Are there any outliers in the dataset?",
            ],
            supporting_data=pd.DataFrame({"Column": cols_with_missing.index, "Missing Count": cols_with_missing.values})
            if not cols_with_missing.empty
            else None,
        )

    # Intent 2: Duplicates
    if any(k in q for k in ["duplicate", "repeated", "redundant", "unique rows"]):
        try:
            dup_cnt = int(df.duplicated().sum())
        except TypeError:
            norm = df.map(lambda v: repr(v) if isinstance(v, (list, dict, set)) else v)
            dup_cnt = int(norm.duplicated().sum())
        pct = round((dup_cnt / len(df)) * 100.0, 2)
        ans = (
            f"There are {dup_cnt:,} exact duplicate rows ({pct}% of the dataset)."
            if dup_cnt > 0
            else "No exact duplicate rows were detected in the working dataset."
        )
        return AnalystResponse(
            intent="duplicates",
            answer=ans,
            evidence=[f"Total rows inspected: {len(df):,}", f"Duplicate row count: {dup_cnt:,}"],
            suggested_questions=[
                "How do I remove duplicate rows in the Cleaning tab?",
                "What are the dataset dimensions and columns?",
            ],
        )

    # Intent 3: Correlation & Relationships
    if any(k in q for k in ["correlation", "correlated", "relationship", "association", "pearson"]):
        if len(num_cols) < 2:
            return AnalystResponse(
                intent="correlation",
                answer="Cannot compute correlations because fewer than 2 numeric columns exist.",
                evidence=[f"Numeric columns found: {num_cols}"],
                suggested_questions=["What columns exist in this dataset?"],
            )
        corr_res = compute_correlation_matrix(df, threshold=0.4)
        if corr_res.strong_correlations:
            top = corr_res.strong_correlations[0]
            ans = f"The strongest correlation is between '{top['col1']}' and '{top['col2']}' (r = {top['correlation']}, {top['direction']} correlation)."
            evidence = [
                f"{p['col1']} & {p['col2']}: r = {p['correlation']} ({p['direction']})"
                for p in corr_res.strong_correlations[:5]
            ]
        else:
            ans = "No pairs exhibit strong correlation (|r| >= 0.4). All numeric features appear relatively independent."
            evidence = ["Calculated pairwise Pearson correlation matrix."]

        return AnalystResponse(
            intent="correlation",
            answer=ans,
            evidence=evidence,
            suggested_questions=[
                "Are there any outliers in these columns?",
                "Can I build a regression model on these variables?",
            ],
            supporting_data=pd.DataFrame(corr_res.strong_correlations)
            if corr_res.strong_correlations
            else None,
        )

    # Intent 4: Outliers & Anomalies
    if any(k in q for k in ["outlier", "anomaly", "anomalies", "extreme", "abnormal"]):
        if not num_cols:
            return AnalystResponse(
                intent="anomalies",
                answer="Anomaly detection requires numeric columns, but none are available.",
                evidence=[],
                suggested_questions=["What columns exist in this dataset?"],
            )
        anom = detect_iqr_outliers(df, num_cols[: min(len(num_cols), 5)])
        evidence = [
            f"Method: IQR (1.5x multiplier)",
            f"Flagged rows: {anom.total_flagged_rows:,} ({anom.flagged_rows_pct}%)",
        ]
        for d in anom.column_details:
            if d.outlier_count > 0:
                evidence.append(f"Column '{d.column}': {d.outlier_count} outliers outside [{d.lower_bound}, {d.upper_bound}]")

        ans = (
            f"Found {anom.total_flagged_rows:,} record(s) exhibiting statistical extremity ({anom.flagged_rows_pct}% of dataset). "
            "Note: Statistical outliers are not confirmed data errors."
        )
        return AnalystResponse(
            intent="anomalies",
            answer=ans,
            evidence=evidence,
            suggested_questions=[
                "How do I filter or inspect outliers?",
                "What is the distribution of the numeric columns?",
            ],
        )

    # Intent 5: Specific Column Query
    if matched_col is not None:
        series = df[matched_col]
        evidence = [
            f"Column name: '{matched_col}'",
            f"Data type: {series.dtype}",
            f"Non-null count: {series.count():,} of {len(df):,}",
            f"Missing count: {series.isna().sum():,}",
        ]
        if pd.api.types.is_numeric_dtype(series):
            s_clean = series.dropna()
            evidence.extend(
                [
                    f"Mean: {s_clean.mean():.4f}",
                    f"Median: {s_clean.median():.4f}",
                    f"Min: {s_clean.min():.4f}",
                    f"Max: {s_clean.max():.4f}",
                    f"Std Dev: {s_clean.std():.4f}",
                ]
            )
            ans = f"Column '{matched_col}' is numeric ranging from {s_clean.min():.2f} to {s_clean.max():.2f} with mean {s_clean.mean():.2f}."
        else:
            top_vals = series.value_counts().head(3)
            val_str = ", ".join([f"'{k}' ({v})" for k, v in top_vals.items()])
            evidence.append(f"Unique categories: {series.nunique():,}")
            evidence.append(f"Top values: {val_str}")
            ans = f"Column '{matched_col}' is categorical with {series.nunique():,} unique values. Most frequent: {val_str}."

        return AnalystResponse(
            intent="column_inspection",
            answer=ans,
            evidence=evidence,
            suggested_questions=[
                f"What is the distribution of {matched_col}?",
                "What are the overall dataset patterns?",
            ],
        )

    # Intent 6: Overall Summary / Dataset Overview (Default)
    prof = profile_dataset(df)
    ans = (
        f"The dataset contains {prof.row_count:,} rows and {prof.column_count:,} columns "
        f"({len(num_cols)} numeric, {len(cat_cols)} non-numeric). "
        f"There are {prof.duplicate_rows:,} duplicate rows."
    )
    evidence = [
        f"Dimensions: {prof.row_count:,} rows x {prof.column_count:,} cols",
        f"Numeric columns: {', '.join(map(str, num_cols[:4])) or 'None'}",
        f"Categorical columns: {', '.join(map(str, cat_cols[:4])) or 'None'}",
    ]
    for ins in prof.data_quality_insights[:3]:
        evidence.append(f"Insight: {ins}")

    return AnalystResponse(
        intent="dataset_overview",
        answer=ans,
        evidence=evidence,
        suggested_questions=[
            "Are there any missing values?",
            "What correlations exist between features?",
            "Are there anomalies or outliers in numeric columns?",
        ],
    )


def ask_workspace_analyst(
    registry: WorkspaceRegistry, question: str
) -> AnalystResponse:
    """Analyze a multi-dataset question using verified relationships or active datasets."""
    datasets = registry.list_datasets()
    if not datasets:
        return AnalystResponse(
            intent="empty_workspace",
            answer="There are no datasets loaded in the workspace. Upload or import files to begin.",
            evidence=["Workspace has 0 datasets."],
            suggested_questions=["How do I upload multiple CSV or Excel files?"],
        )

    q = question.strip().lower()

    # 1. Check if user is asking across datasets or about specific entities
    # Identify mentioned datasets
    mentioned_ds = [ds for ds in datasets if ds.name.lower() in q or ds.dataset_id in q]

    # Check for multi-dataset signals
    is_multi_query = any(k in q for k in ["compare", "across", "between", "department", "dept", "salary", "employee", "relationship"])

    # If single dataset mentioned specifically and NOT asking a cross-dataset question:
    if len(mentioned_ds) == 1 and not is_multi_query:
        target_ds = mentioned_ds[0]
        resp = ask_data_analyst(target_ds.working_df, question)
        return AnalystResponse(
            intent=f"{resp.intent} ({target_ds.name})",
            answer=f"[{target_ds.name}] {resp.answer}",
            evidence=[f"Dataset: {target_ds.name}"] + resp.evidence,
            suggested_questions=resp.suggested_questions,
            supporting_data=resp.supporting_data,
        )

    # 2. Multi-dataset query (e.g. employee count by department, average salary by department)
    # Detect available relationships
    relationships = detect_relationships(datasets)

    if any(k in q for k in ["department", "dept"]) and any(k in q for k in ["salary", "pay", "compensation", "earn"]):
        # Find dataset with salary and dataset with department
        ds_sal = next((ds for ds in datasets if any("salary" in c.lower() for c in ds.working_df.columns)), None)
        ds_dept = next((ds for ds in datasets if any("department" in c.lower() or "dept" in c.lower() for c in ds.working_df.columns)), None)

        if ds_sal and ds_dept:
            if ds_sal.dataset_id == ds_dept.dataset_id:
                # Same dataset
                df = ds_sal.working_df
                sal_col = next(c for c in df.columns if "salary" in c.lower())
                dept_col = next(c for c in df.columns if "department" in c.lower() or "dept" in c.lower())
                agg = df.groupby(dept_col)[sal_col].mean().round(2).sort_values(ascending=False)
                top_dept = agg.index[0]
                top_val = agg.iloc[0]
                ans = f"Department '{top_dept}' has the highest average {sal_col} (${top_val:,.2f})."
                res_df = agg.reset_index().rename(columns={sal_col: f"Average {sal_col}"})
                return AnalystResponse(
                    intent="multi_dataset_aggregation",
                    answer=ans,
                    evidence=[
                        f"Dataset: '{ds_sal.name}'",
                        f"Target Metric: {sal_col}",
                        f"Grouping: {dept_col}",
                        f"Computed means across {len(agg)} distinct department(s).",
                    ],
                    suggested_questions=[
                        "What is the distribution of salaries across all employees?",
                        "Compare employee counts across departments.",
                    ],
                    supporting_data=res_df,
                )
            else:
                # Cross-table join query
                # Look for confirmed relationship
                rel = next(
                    (
                        r
                        for r in relationships
                        if (r.left_dataset_id == ds_sal.dataset_id and r.right_dataset_id == ds_dept.dataset_id)
                        or (r.left_dataset_id == ds_dept.dataset_id and r.right_dataset_id == ds_sal.dataset_id)
                    ),
                    None,
                )
                if rel:
                    merged = execute_join(ds_sal, ds_dept, rel.left_column, rel.right_column, how="inner")
                    sal_col = next(c for c in merged.columns if "salary" in c.lower())
                    dept_col = next(c for c in merged.columns if "department_name" in c.lower() or "dept_name" in c.lower() or "department" in c.lower())
                    agg = merged.groupby(dept_col)[sal_col].mean().round(2).sort_values(ascending=False)
                    top_dept = agg.index[0]
                    top_val = agg.iloc[0]
                    ans = f"Using relationship '{rel.left_column}' ↔ '{rel.right_column}', Department '{top_dept}' has the highest average {sal_col} (${top_val:,.2f})."
                    return AnalystResponse(
                        intent="cross_dataset_relationship_aggregation",
                        answer=ans,
                        evidence=[
                            f"Integrated '{ds_sal.name}' with '{ds_dept.name}' on '{rel.left_column}' = '{rel.right_column}'.",
                            f"Total matched rows analyzed: {len(merged):,}",
                        ],
                        suggested_questions=["Compare employee counts across departments."],
                        supporting_data=agg.reset_index().rename(columns={sal_col: f"Average {sal_col}"}),
                    )

    # 3. Employee counts by department
    if any(k in q for k in ["employee", "headcount", "count", "staff"]) and any(k in q for k in ["department", "dept"]):
        ds_emp = next((ds for ds in datasets if any("employee" in c.lower() or "emp_id" in c.lower() for c in ds.working_df.columns)), None)
        if ds_emp:
            df = ds_emp.working_df
            dept_col = next((c for c in df.columns if "department" in c.lower() or "dept" in c.lower()), None)
            if dept_col:
                counts = df[dept_col].value_counts()
                top_d = counts.index[0]
                top_c = counts.iloc[0]
                ans = f"Department '{top_d}' has the highest employee count ({top_c} employees)."
                return AnalystResponse(
                    intent="cross_dataset_headcount",
                    answer=ans,
                    evidence=[f"Aggregated column '{dept_col}' in dataset '{ds_emp.name}'."],
                    suggested_questions=["Which department has the highest average salary?"],
                    supporting_data=counts.reset_index().rename(columns={"count": "Headcount", dept_col: "Department"}),
                )

    # Fallback to active dataset analysis if general question
    active = registry.get_active()
    if active:
        sub_resp = ask_data_analyst(active.working_df, question)
        return AnalystResponse(
            intent=f"{sub_resp.intent} ({active.name})",
            answer=f"[{active.name}] {sub_resp.answer}",
            evidence=[f"Evaluated on active dataset '{active.name}'."] + sub_resp.evidence,
            suggested_questions=sub_resp.suggested_questions,
            supporting_data=sub_resp.supporting_data,
        )

    return AnalystResponse(
        intent="unresolved_workspace_query",
        answer="Could not resolve the multi-dataset query. Please specify the dataset names or combine them in the Data Integration tab first.",
        evidence=[f"Available datasets: {', '.join([ds.name for ds in datasets])}"],
        suggested_questions=["Give me an overall summary of this dataset"],
    )


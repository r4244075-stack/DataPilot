"""Streamlit entrypoint for DataPilot AI Analyst Agent - Multi-File Workspace."""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from datapilot.ai import ask_data_analyst, ask_workspace_analyst
from datapilot.analytics import (
    compute_correlation_matrix,
    detect_iqr_outliers,
    detect_zscore_outliers,
    run_two_sample_ttest,
    run_welch_anova,
)
from datapilot.cleaning import (
    CleaningAction,
    apply_cleaning_action,
    preview_cleaning_action,
)
from datapilot.config import APP_NAME, VERSION
from datapilot.eda import profile_dataset
from datapilot.ingestion import (
    DatasetLoadError,
    DatasetValidationReport,
    list_excel_sheets,
    list_sqlite_tables,
    load_dataset,
    validate_dataset,
)
from datapilot.ml import (
    run_time_series_forecast,
    train_classifier,
    train_regressor,
)
from datapilot.reporting import (
    export_dataset_csv,
    export_dataset_excel,
    generate_html_report,
    generate_workspace_report,
)
from datapilot.visualization import (
    ChartConfig,
    ChartError,
    prepare_chart_data,
    recommend_charts,
    render_matplotlib_figure,
)
from datapilot.workspace import (
    DatasetEntry,
    IntegrationError,
    WorkspaceRegistry,
    audit_workspace_quality,
    detect_relationships,
    execute_append,
    execute_join,
    preview_append,
    preview_join,
)

_UPLOAD_TYPES = ["csv", "xlsx", "xlsm", "json", "parquet", "db", "sqlite", "sqlite3"]


def _init_workspace_state() -> WorkspaceRegistry:
    """Ensure workspace registry exists in Streamlit session state."""
    if "workspace" not in st.session_state:
        st.session_state["workspace"] = WorkspaceRegistry()
    return st.session_state["workspace"]


def _get_active_entry() -> DatasetEntry | None:
    workspace: WorkspaceRegistry = _init_workspace_state()
    return workspace.get_active()


def _render_sidebar(workspace: WorkspaceRegistry) -> str:
    """Render sidebar navigation and quick dataset switcher."""
    st.sidebar.title(f"📊 {APP_NAME}")
    st.sidebar.caption(f"v{VERSION} | Multi-File Intelligence Workspace")

    datasets = workspace.list_datasets()
    st.sidebar.markdown(f"**Workspace Datasets:** `{len(datasets)}`")

    if datasets:
        ds_names = [ds.name for ds in datasets]
        active = workspace.get_active()
        active_idx = ds_names.index(active.name) if active and active.name in ds_names else 0
        chosen_ds_name = st.sidebar.selectbox("Active Dataset", options=ds_names, index=active_idx)
        selected_entry = next(d for d in datasets if d.name == chosen_ds_name)
        workspace.set_active(selected_entry.dataset_id)

        st.sidebar.caption(f"Shape: {selected_entry.row_count:,} rows × {selected_entry.column_count:,} cols")
        st.sidebar.caption(f"Format: {selected_entry.format_type.upper()} ({selected_entry.memory_kb:.1f} KB)")
    else:
        st.sidebar.info("No datasets loaded yet.")

    st.sidebar.divider()
    nav_sections = [
        "1. Workspace Overview",
        "2. Datasets & Ingestion",
        "3. Data Integration Studio",
        "4. Cross-Dataset Quality",
        "5. Exploratory Analysis",
        "6. Data Cleaning",
        "7. Visualizations",
        "8. Statistical Analysis",
        "9. Machine Learning",
        "10. AI Analyst",
        "11. Reports & Exports",
    ]
    return st.sidebar.radio("Navigation", options=nav_sections)


# ---------------- SECTION 1: WORKSPACE OVERVIEW ---------------- #
def _render_section_overview(workspace: WorkspaceRegistry) -> None:
    st.header("1. Workspace Overview")
    st.caption("Central dashboard for multi-file dataset inventory, relationships, and workspace health.")

    datasets = workspace.list_datasets()
    if not datasets:
        st.info("The workspace is currently empty. Go to **Datasets & Ingestion** to upload or load datasets.")
        return

    relationships = detect_relationships(datasets)
    qa_report = audit_workspace_quality(datasets, relationships)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Datasets", len(datasets))
    m2.metric("Total Rows", f"{sum(d.row_count for d in datasets):,}")
    m3.metric("Detected Relationships", len(relationships))
    m4.metric("Integrity Flags", len(qa_report.issues))

    st.subheader("Dataset Inventory")
    inv_data = [
        {
            "Dataset": d.name,
            "Format": d.format_type.upper(),
            "Rows": f"{d.row_count:,}",
            "Columns": d.column_count,
            "Memory (KB)": d.memory_kb,
            "Sheet/Table": d.sheet_or_table or "-",
            "Lineage": " → ".join(d.lineage),
        }
        for d in datasets
    ]
    st.dataframe(pd.DataFrame(inv_data), use_container_width=True, hide_index=True)

    if relationships:
        st.subheader("🔗 Inferred Relationships")
        rel_data = [
            {
                "Left Dataset & Column": f"{r.left_dataset_name}.{r.left_column}",
                "Right Dataset & Column": f"{r.right_dataset_name}.{r.right_column}",
                "Confidence": f"{int(r.confidence * 100)}%",
                "Rationale": r.reason,
            }
            for r in relationships
        ]
        st.dataframe(pd.DataFrame(rel_data), use_container_width=True, hide_index=True)


# ---------------- SECTION 2: DATASETS & INGESTION ---------------- #
def _render_section_datasets(workspace: WorkspaceRegistry) -> None:
    st.header("2. Datasets & Ingestion")
    st.caption("Upload multiple files (CSV, Excel, JSON, Parquet, SQLite) and manage workspace datasets.")

    source_mode = st.radio("Ingestion Source", options=["Upload Files", "Local SQLite Database"], horizontal=True)

    if source_mode == "Upload Files":
        uploaded_files = st.file_uploader(
            "Choose one or more dataset files",
            type=_UPLOAD_TYPES,
            accept_multiple_files=True,
        )
        if uploaded_files:
            for uploaded in uploaded_files:
                raw_bytes = uploaded.getvalue()
                ext = Path(uploaded.name).suffix.lower()
                base_name = Path(uploaded.name).stem

                try:
                    if ext in {".xlsx", ".xlsm"}:
                        sheets = list_excel_sheets(raw_bytes, filename=uploaded.name)
                        st.markdown(f"**Excel Workbook: `{uploaded.name}`**")
                        chosen_sheets = st.multiselect(
                            f"Select sheets to load from '{uploaded.name}':",
                            options=sheets,
                            default=sheets[:1],
                            key=f"sheets_{uploaded.name}",
                        )
                        if st.button(f"Load Selected Sheets from {uploaded.name}", key=f"btn_xl_{uploaded.name}"):
                            for s in chosen_sheets:
                                df = load_dataset(raw_bytes, filename=uploaded.name, sheet_name=s)
                                ds_name = f"{base_name}_{s}"
                                workspace.register(
                                    name=ds_name,
                                    df=df,
                                    source_filename=uploaded.name,
                                    format_type="xlsx",
                                    sheet_or_table=s,
                                )
                            st.success(f"Loaded {len(chosen_sheets)} sheet(s) into workspace!")
                            st.rerun()

                    elif ext in {".db", ".sqlite", ".sqlite3"}:
                        tables = list_sqlite_tables(raw_bytes)
                        chosen_tables = st.multiselect(
                            f"Select tables to load from '{uploaded.name}':",
                            options=tables,
                            default=tables[:1],
                            key=f"tables_{uploaded.name}",
                        )
                        if st.button(f"Load Selected Tables from {uploaded.name}", key=f"btn_sql_{uploaded.name}"):
                            for t in chosen_tables:
                                df = load_dataset(raw_bytes, filename=uploaded.name, table_name=t)
                                workspace.register(
                                    name=f"{base_name}_{t}",
                                    df=df,
                                    source_filename=uploaded.name,
                                    format_type="sqlite",
                                    sheet_or_table=t,
                                )
                            st.success(f"Loaded {len(chosen_tables)} table(s) into workspace!")
                            st.rerun()

                    else:
                        ds_name = base_name
                        if not workspace.contains(ds_name):
                            df = load_dataset(raw_bytes, filename=uploaded.name)
                            workspace.register(
                                name=ds_name,
                                df=df,
                                source_filename=uploaded.name,
                                format_type=ext.lstrip("."),
                            )
                            st.success(f"Loaded '{uploaded.name}' ({len(df):,} rows)")
                            st.rerun()
                except DatasetLoadError as exc:
                    st.error(f"Error loading '{uploaded.name}': {exc}")

    else:
        db_path_str = st.text_input("Local SQLite Database Path", placeholder="e.g. data/analytics.db")
        if db_path_str.strip():
            try:
                db_p = Path(db_path_str.strip())
                tables = list_sqlite_tables(db_p)
                chosen_tables = st.multiselect("Select Tables", options=tables, default=tables[:1])
                if st.button("Load SQLite Tables", type="primary"):
                    for t in chosen_tables:
                        df = load_dataset(db_p, table_name=t)
                        workspace.register(
                            name=f"{db_p.stem}_{t}",
                            df=df,
                            source_filename=db_p.name,
                            format_type="sqlite",
                            sheet_or_table=t,
                        )
                    st.success(f"Loaded {len(chosen_tables)} table(s) into workspace!")
                    st.rerun()
            except DatasetLoadError as exc:
                st.error(f"SQLite loading error: {exc}")

    # Dataset Manager Table and Removal
    datasets = workspace.list_datasets()
    if datasets:
        st.divider()
        st.subheader("Manage Datasets")
        for ds in datasets:
            with st.expander(f"📁 {ds.name} ({ds.row_count:,} rows, {ds.column_count} cols)", expanded=False):
                c1, c2, c3 = st.columns([2, 2, 1])
                c1.write(f"**Source:** `{ds.source_filename}` ({ds.format_type.upper()})")
                c2.write(f"**Lineage:** {' → '.join(ds.lineage)}")
                with c3:
                    if st.button("🗑️ Remove", key=f"del_{ds.dataset_id}"):
                        workspace.remove(ds.dataset_id)
                        st.warning(f"Removed '{ds.name}' from workspace.")
                        st.rerun()

                st.dataframe(ds.working_df.head(10), use_container_width=True)


# ---------------- SECTION 3: DATA INTEGRATION STUDIO ---------------- #
def _render_section_integration(workspace: WorkspaceRegistry) -> None:
    st.header("3. Dataset Integration Studio")
    st.caption("Combine datasets via Inner, Left, Right, Outer Joins, or Union/Append with pre-execution safety previews.")

    datasets = workspace.list_datasets()
    if len(datasets) < 2:
        st.info("At least two datasets are required to perform integration. Upload more files in **Datasets & Ingestion**.")
        return

    ds_map = {ds.name: ds for ds in datasets}
    ds_names = list(ds_map.keys())

    op_type = st.radio("Integration Operation", options=["Join Datasets", "Append / Union Rows"], horizontal=True)

    if op_type == "Join Datasets":
        c1, c2, c3 = st.columns(3)
        with c1:
            left_name = st.selectbox("Left Dataset", options=ds_names, index=0, key="join_left")
        with c2:
            right_options = [n for n in ds_names if n != left_name]
            right_name = st.selectbox("Right Dataset", options=right_options, index=0, key="join_right")
        with c3:
            how = st.selectbox("Join Type", options=["inner", "left", "right", "outer"], key="join_how")

        left_entry = ds_map[left_name]
        right_entry = ds_map[right_name]

        k1, k2, k3 = st.columns(3)
        with k1:
            left_key = st.selectbox("Left Matching Key", options=list(left_entry.working_df.columns), key="join_l_key")
        with k2:
            right_key = st.selectbox("Right Matching Key", options=list(right_entry.working_df.columns), key="join_r_key")
        with k3:
            out_name = st.text_input("Output Dataset Name", value=f"{left_name}_{right_name}_{how}")

        if st.button("Preview Join Impact", type="primary"):
            try:
                prev = preview_join(left_entry, right_entry, left_key=left_key, right_key=right_key, how=how)
                st.session_state["join_preview"] = (prev, out_name, left_entry, right_entry, left_key, right_key, how)
            except Exception as exc:
                st.error(f"Join preview failed: {exc}")

        if "join_preview" in st.session_state:
            prev, out_name_val, l_ent, r_ent, l_k, r_k, h_val = st.session_state["join_preview"]
            st.subheader("🔍 Join Impact Analysis")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Expected Rows", f"{prev.expected_rows:,}")
            m2.metric("Left Matches", f"{prev.left_matched_rows:,} / {len(l_ent.working_df):,}")
            m3.metric("Right Matches", f"{prev.right_matched_rows:,} / {len(r_ent.working_df):,}")
            m4.metric("Multiplication Risk", "YES ⚠️" if prev.is_multiplication_risk else "None ✅")

            if prev.warnings:
                for w in prev.warnings:
                    st.warning(f"⚠️ {w}")

            st.caption("Sample Result Preview (first 10 rows):")
            st.dataframe(prev.sample_preview, use_container_width=True)

            if st.button(f"✅ Save as Derived Dataset '{out_name_val}'", type="primary"):
                merged = execute_join(l_ent, r_ent, left_key=l_k, right_key=r_k, how=h_val)
                lineage = [f"Joined '{l_ent.name}' and '{r_ent.name}' via {h_val.upper()} ({l_k} = {r_k})"]
                workspace.register(
                    name=out_name_val,
                    df=merged,
                    source_filename=f"derived_{l_ent.name}_{r_ent.name}",
                    format_type="derived",
                    lineage=lineage,
                )
                st.session_state.pop("join_preview", None)
                st.success(f"Saved derived dataset '{out_name_val}' with {len(merged):,} rows!")
                st.rerun()

    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            top_name = st.selectbox("First Dataset", options=ds_names, index=0, key="app_top")
        with c2:
            bottom_options = [n for n in ds_names if n != top_name]
            bottom_name = st.selectbox("Second Dataset", options=bottom_options, index=0, key="app_bottom")
        with c3:
            out_name = st.text_input("Output Dataset Name", value=f"{top_name}_{bottom_name}_union")

        top_entry = ds_map[top_name]
        bottom_entry = ds_map[bottom_name]

        if st.button("Preview Append Impact", type="primary"):
            prev_app = preview_append(top_entry, bottom_entry)
            st.session_state["append_preview"] = (prev_app, out_name, top_entry, bottom_entry)

        if "append_preview" in st.session_state:
            prev_app, out_n, t_ent, b_ent = st.session_state["append_preview"]
            st.subheader("🔍 Append Impact Analysis")
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Output Rows", f"{prev_app.total_expected_rows:,}")
            m2.metric("Shared Columns", len(prev_app.shared_columns))
            m3.metric("Differing Columns", len(prev_app.left_only_columns) + len(prev_app.right_only_columns))

            if prev_app.left_only_columns:
                st.info(f"Columns unique to '{t_ent.name}': {', '.join(prev_app.left_only_columns)}")
            if prev_app.right_only_columns:
                st.info(f"Columns unique to '{b_ent.name}': {', '.join(prev_app.right_only_columns)}")

            st.dataframe(prev_app.sample_preview, use_container_width=True)

            if st.button(f"✅ Save Appended Dataset '{out_n}'", type="primary"):
                appended = execute_append(t_ent, b_ent)
                lineage = [f"Appended/Union rows from '{t_ent.name}' and '{b_ent.name}'"]
                workspace.register(
                    name=out_n,
                    df=appended,
                    source_filename=f"derived_{t_ent.name}_{b_ent.name}",
                    format_type="derived",
                    lineage=lineage,
                )
                st.session_state.pop("append_preview", None)
                st.success(f"Saved appended dataset '{out_n}'!")
                st.rerun()


# ---------------- SECTION 4: CROSS-DATASET DATA QUALITY ---------------- #
def _render_section_quality(workspace: WorkspaceRegistry) -> None:
    st.header("4. Cross-Dataset Data Quality & Referential Integrity")
    st.caption("Audits foreign key integrity, missing keys, type inconsistencies, and duplicate identifiers.")

    datasets = workspace.list_datasets()
    if not datasets:
        st.info("No datasets loaded.")
        return

    relationships = detect_relationships(datasets)
    qa_report = audit_workspace_quality(datasets, relationships)

    c1, c2 = st.columns(2)
    c1.metric("Datasets Audited", qa_report.total_datasets)
    c2.metric("Relationships Inspected", qa_report.relationships_audited)

    if qa_report.issues:
        st.subheader("Detected Quality & Integrity Flags")
        for idx, issue in enumerate(qa_report.issues):
            severity_badge = "🔴" if issue.severity == "HIGH" else ("🟡" if issue.severity == "MEDIUM" else "ℹ️")
            with st.expander(f"{severity_badge} [{issue.severity}] {issue.category} — {issue.source_dataset}", expanded=True):
                st.write(issue.description)
                if issue.affected_count > 0:
                    st.caption(f"Affected distinct count: **{issue.affected_count:,}**")
                if issue.sample_values:
                    st.caption(f"Sample values: `{', '.join(issue.sample_values)}`")
    else:
        st.success("✅ No referential integrity violations or duplicate key anomalies detected across workspace datasets.")


# ---------------- SECTIONS 5–9: CORE SINGLE/ACTIVE DATASET MODULES ---------------- #
def _render_section_eda(entry: DatasetEntry) -> None:
    st.header(f"5. Exploratory Data Analysis — `{entry.name}`")
    entry.refresh_diagnostics()
    profile = entry.eda_profile

    st.subheader("Data Quality Insights")
    for insight in profile.data_quality_insights:
        st.info(f"💡 {insight}")

    col1, col2 = st.columns(2)
    col1.metric("Working Rows", f"{profile.row_count:,}")
    col2.metric("Working Columns", f"{profile.column_count:,}")

    tab_num, tab_cat, tab_miss = st.tabs(["Numerical Summaries", "Categorical Summaries", "Missingness & Duplicates"])
    with tab_num:
        if profile.numerical_columns:
            st.dataframe(pd.DataFrame([asdict(n) for n in profile.numerical_columns]), use_container_width=True, hide_index=True)
        else:
            st.info("No numeric columns present.")
    with tab_cat:
        if profile.categorical_columns:
            st.dataframe(pd.DataFrame([asdict(c) for c in profile.categorical_columns]), use_container_width=True, hide_index=True)
        else:
            st.info("No categorical columns present.")
    with tab_miss:
        st.dataframe(pd.DataFrame(profile.missing_value_summary), use_container_width=True, hide_index=True)


def _render_section_cleaning(entry: DatasetEntry) -> None:
    st.header(f"6. Interactive Data Cleaning — `{entry.name}`")
    st.caption("Apply guided transformations to the working copy with mandatory preview before applying.")

    r_col1, r_col2 = st.columns([3, 1])
    with r_col1:
        st.write(f"Current Working Shape: **{entry.row_count:,} rows**, **{entry.column_count:,} columns**")
    with r_col2:
        if st.button("🔄 Reset to Original Data", type="secondary"):
            entry.reset_working_copy()
            st.success("Working dataset reset to original uploaded version!")
            st.rerun()

    clean_op = st.selectbox(
        "Select Cleaning Operation",
        options=["Handle Missing Values", "Remove Duplicate Rows", "Change Column Data Type", "Rename Column"],
    )

    action: CleaningAction | None = None
    if clean_op == "Handle Missing Values":
        strategy = st.selectbox("Missing Value Strategy", options=["drop_rows", "drop_col", "mean", "median", "mode", "custom"])
        all_cols = list(entry.working_df.columns)
        selected_cols = st.multiselect("Select Target Column(s)", options=all_cols, default=all_cols)
        custom_val = st.text_input("Custom Replacement Value", value="Unknown") if strategy == "custom" else None
        if selected_cols:
            action = CleaningAction("missing_values", {"strategy": strategy, "columns": selected_cols, "custom_value": custom_val})

    elif clean_op == "Remove Duplicate Rows":
        subset_cols = st.multiselect("Duplicate Check Columns", options=list(entry.working_df.columns))
        keep_opt = st.radio("Keep", options=["first", "last"], horizontal=True)
        action = CleaningAction("remove_duplicates", {"subset": subset_cols or None, "keep": keep_opt})

    elif clean_op == "Change Column Data Type":
        target_col = st.selectbox("Select Column to Cast", options=list(entry.working_df.columns))
        target_dtype = st.selectbox("Target Data Type", options=["int", "float", "str", "bool", "datetime"])
        action = CleaningAction("cast_dtype", {"column": target_col, "target_dtype": target_dtype})

    elif clean_op == "Rename Column":
        old_col = st.selectbox("Column to Rename", options=list(entry.working_df.columns))
        new_col_name = st.text_input("New Column Name", value=old_col)
        if new_col_name.strip() and new_col_name.strip() != old_col:
            action = CleaningAction("rename_column", {"old_name": old_col, "new_name": new_col_name.strip()})

    if action is not None and st.button("Preview Cleaning Changes", type="primary"):
        try:
            cand_df, diff = preview_cleaning_action(entry.working_df, action)
            st.session_state["pending_clean_preview"] = (cand_df, diff)
        except Exception as exc:
            st.error(f"Cannot preview: {exc}")

    if "pending_clean_preview" in st.session_state:
        cand_df, diff = st.session_state["pending_clean_preview"]
        st.subheader("🔍 Impact Analysis")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Rows", f"{diff.rows_after:,}", delta=f"{diff.rows_after - diff.rows_before:,}")
        d2.metric("Columns", f"{diff.cols_after:,}", delta=f"{diff.cols_after - diff.cols_before:,}")
        d3.metric("Missing", f"{diff.missing_after:,}", delta=f"{diff.missing_after - diff.missing_before:,}", delta_color="inverse")
        d4.metric("Duplicates", f"{diff.duplicates_after:,}", delta=f"{diff.duplicates_after - diff.duplicates_before:,}", delta_color="inverse")

        st.dataframe(cand_df.head(10), use_container_width=True)
        if st.button("✅ Apply Changes to Working Dataset", type="primary"):
            entry.working_df = cand_df.copy(deep=True)
            entry.refresh_diagnostics()
            st.session_state.pop("pending_clean_preview", None)
            st.success("Applied to working copy!")
            st.rerun()


def _render_section_visualizations(entry: DatasetEntry) -> None:
    st.header(f"7. Visualizations — `{entry.name}`")
    viz_df = entry.working_df

    recs = recommend_charts(viz_df)
    if recs:
        st.subheader("💡 Recommended Charts")
        cols = st.columns(min(len(recs), 3))
        for idx, rec in enumerate(recs[:3]):
            with cols[idx]:
                st.markdown(f"**{rec.title}** (`{rec.chart_type}`)")
                cfg = ChartConfig(rec.chart_type, rec.title, rec.x_col, rec.y_col)
                try:
                    p_df = prepare_chart_data(viz_df, cfg)
                    fig = render_matplotlib_figure(p_df, cfg)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                except ChartError as exc:
                    st.warning(str(exc))

    st.subheader("🛠️ Custom Chart Builder")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        c_type = st.selectbox("Chart Type", options=["bar", "line", "pie", "histogram", "scatter", "box"])
    with c2:
        x_target = st.selectbox("X-Axis", options=list(viz_df.columns))
    with c3:
        y_opts = ["None"] + list(viz_df.columns)
        y_choice = st.selectbox("Y-Axis", options=y_opts)
        y_target = None if y_choice == "None" else y_choice
    with c4:
        c_title = st.text_input("Title", value=f"{c_type.capitalize()} of {x_target}")

    custom_cfg = ChartConfig(c_type, c_title, x_target, y_target)
    try:
        ready = prepare_chart_data(viz_df, custom_cfg)
        fig_c = render_matplotlib_figure(ready, custom_cfg)
        st.pyplot(fig_c, use_container_width=True)
        plt.close(fig_c)
    except ChartError as exc:
        st.error(str(exc))


def _render_section_stats(entry: DatasetEntry) -> None:
    st.header(f"8. Statistical Analysis & Anomaly Detection — `{entry.name}`")
    df = entry.working_df

    tab_corr, tab_tests, tab_anom = st.tabs(["Correlation Matrix", "Hypothesis Tests", "Anomaly Detection"])
    with tab_corr:
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        if len(num_cols) >= 2:
            method = st.radio("Method", options=["pearson", "spearman"], horizontal=True)
            corr_res = compute_correlation_matrix(df, method=method)
            st.session_state[f"corr_{entry.dataset_id}"] = corr_res
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(corr_res.matrix, annot=True, cmap="coolwarm", center=0, ax=ax, fmt=".2f")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("At least 2 numeric columns required.")

    with tab_tests:
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        cat_cols = list(df.select_dtypes(exclude=[np.number]).columns)
        if num_cols and cat_cols:
            test_type = st.selectbox("Test", options=["Welch's Two-Sample t-test", "One-Way ANOVA"])
            m_col = st.selectbox("Metric", options=num_cols)
            g_col = st.selectbox("Group", options=cat_cols)
            if st.button("Run Test"):
                res = run_two_sample_ttest(df, m_col, g_col) if test_type.startswith("Welch") else run_welch_anova(df, m_col, g_col)
                st.markdown(f"**Result:** {res.summary} (p = {res.p_value})")

    with tab_anom:
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        if num_cols:
            target_anom = st.multiselect("Columns for Outliers", options=num_cols, default=num_cols[:2])
            if target_anom:
                anom_res = detect_iqr_outliers(df, target_anom)
                st.session_state[f"anom_{entry.dataset_id}"] = anom_res
                st.metric("Flagged Rows", f"{anom_res.total_flagged_rows:,} ({anom_res.flagged_rows_pct}%)")


def _render_section_ml(entry: DatasetEntry) -> None:
    st.header(f"9. Machine Learning & Forecasting — `{entry.name}`")
    df = entry.working_df

    tab_reg, tab_clf, tab_ts = st.tabs(["Regression", "Classification", "Time-Series Forecasting"])
    with tab_reg:
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        if num_cols:
            tgt = st.selectbox("Target", options=num_cols)
            feats = [c for c in df.columns if c != tgt]
            if st.button("Train Regressor"):
                reg = train_regressor(df, target_col=tgt, feature_cols=feats)
                st.session_state[f"ml_{entry.dataset_id}"] = reg
                st.success(f"Trained {reg.model_name}! R² = {reg.r2}, RMSE = {reg.rmse}")

    with tab_clf:
        all_cols = list(df.columns)
        tgt_c = st.selectbox("Classification Target", options=all_cols)
        feats_c = [c for c in df.columns if c != tgt_c]
        if st.button("Train Classifier"):
            clf = train_classifier(df, target_col=tgt_c, feature_cols=feats_c)
            st.session_state[f"ml_{entry.dataset_id}"] = clf
            st.success(f"Trained {clf.model_name}! Accuracy = {clf.accuracy}")

    with tab_ts:
        all_c = list(df.columns)
        num_c = list(df.select_dtypes(include=[np.number]).columns)
        if num_c:
            dt_col = st.selectbox("Date Column", options=all_c)
            tgt_ts = st.selectbox("Target Column", options=num_c)
            if st.button("Generate Forecast"):
                fc = run_time_series_forecast(df, date_col=dt_col, target_col=tgt_ts, horizon=5)
                st.success(f"Projected {fc.horizon} steps. MAE: {fc.test_mae}")


# ---------------- SECTION 10: AI ANALYST ---------------- #
def _render_section_ai(workspace: WorkspaceRegistry) -> None:
    st.header("10. AI Analyst — Multi-File Intelligence")
    st.caption("Ask natural-language questions across datasets or about specific tables. Fully local & deterministic.")

    datasets = workspace.list_datasets()
    if not datasets:
        st.info("No datasets loaded in the workspace.")
        return

    user_query = st.text_input("Ask a question about your datasets:", placeholder="e.g. Which department has the highest average salary?")
    if st.button("💬 Ask Workspace Analyst", type="primary") and user_query.strip():
        resp = ask_workspace_analyst(workspace, user_query)
        st.markdown(f"### 💡 Answer (`{resp.intent}`)")
        st.write(resp.answer)

        if resp.evidence:
            with st.expander("📊 Supporting Evidence", expanded=True):
                for e in resp.evidence:
                    st.markdown(f"- {e}")
        if resp.supporting_data is not None:
            st.dataframe(resp.supporting_data, use_container_width=True)
        if resp.suggested_questions:
            st.caption("**Suggested Follow-ups:** " + " • ".join(resp.suggested_questions))


# ---------------- SECTION 11: REPORTS & EXPORTS ---------------- #
def _render_section_reports(workspace: WorkspaceRegistry) -> None:
    st.header("11. Reports & Exports")
    st.caption("Export working datasets or generate consolidated workspace reports.")

    datasets = workspace.list_datasets()
    if not datasets:
        st.info("No datasets available.")
        return

    rep_type = st.radio("Report Scope", options=["Consolidated Workspace Report", "Individual Dataset Report"], horizontal=True)

    if rep_type == "Consolidated Workspace Report":
        rels = detect_relationships(datasets)
        qa = audit_workspace_quality(datasets, rels)
        html_ws = generate_workspace_report(datasets, rels, qa)
        st.download_button(
            label="⬇️ Download Consolidated Workspace Report (.html)",
            data=html_ws.encode("utf-8"),
            file_name="datapilot_workspace_report.html",
            mime="text/html",
        )
    else:
        active = workspace.get_active()
        if active:
            st.subheader(f"Export `{active.name}`")
            c1, c2 = st.columns(2)
            c1.download_button("Download CSV", export_dataset_csv(active.working_df), f"{active.name}.csv", "text/csv")
            c2.download_button("Download Excel", export_dataset_excel(active.working_df), f"{active.name}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

            html_ds = generate_html_report(
                active.working_df,
                source_name=active.name,
                validation_report=active.validation_report,
                eda_profile=active.eda_profile,
                lineage=active.lineage,
            )
            st.download_button("Download Dataset HTML Report", html_ds.encode("utf-8"), f"{active.name}_report.html", "text/html")


def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    workspace = _init_workspace_state()
    selected_nav = _render_sidebar(workspace)

    active_entry = workspace.get_active()

    if selected_nav.startswith("1."):
        _render_section_overview(workspace)
    elif selected_nav.startswith("2."):
        _render_section_datasets(workspace)
    elif selected_nav.startswith("3."):
        _render_section_integration(workspace)
    elif selected_nav.startswith("4."):
        _render_section_quality(workspace)
    elif selected_nav.startswith("5."):
        if active_entry:
            _render_section_eda(active_entry)
        else:
            st.info("Load a dataset first.")
    elif selected_nav.startswith("6."):
        if active_entry:
            _render_section_cleaning(active_entry)
        else:
            st.info("Load a dataset first.")
    elif selected_nav.startswith("7."):
        if active_entry:
            _render_section_visualizations(active_entry)
        else:
            st.info("Load a dataset first.")
    elif selected_nav.startswith("8."):
        if active_entry:
            _render_section_stats(active_entry)
        else:
            st.info("Load a dataset first.")
    elif selected_nav.startswith("9."):
        if active_entry:
            _render_section_ml(active_entry)
        else:
            st.info("Load a dataset first.")
    elif selected_nav.startswith("10."):
        _render_section_ai(workspace)
    elif selected_nav.startswith("11."):
        _render_section_reports(workspace)


if __name__ == "__main__":
    main()

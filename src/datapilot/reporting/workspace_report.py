"""Consolidated workspace reporting across multiple datasets and integration history."""

from __future__ import annotations

from typing import Sequence

from datapilot.workspace.quality import WorkspaceQualityReport
from datapilot.workspace.registry import DatasetEntry
from datapilot.workspace.relationships import SuggestedRelationship


def generate_workspace_report(
    datasets: Sequence[DatasetEntry],
    relationships: Sequence[SuggestedRelationship] | None = None,
    quality_report: WorkspaceQualityReport | None = None,
) -> str:
    """Generate self-contained styled HTML report summarizing the entire workspace."""
    total_datasets = len(datasets)
    total_rows = sum(ds.row_count for ds in datasets)
    total_cols = sum(ds.column_count for ds in datasets)
    total_mem = sum(ds.memory_kb for ds in datasets)

    ds_rows_html = "".join(
        [
            f"<tr><td><strong>{ds.name}</strong></td><td>{ds.format_type.upper()}</td>"
            f"<td>{ds.sheet_or_table or '-'}</td><td>{ds.row_count:,}</td><td>{ds.column_count:,}</td>"
            f"<td>{ds.memory_kb:.1f} KB</td><td>{' &rarr; '.join(ds.lineage)}</td></tr>"
            for ds in datasets
        ]
    )

    rel_rows_html = (
        "".join(
            [
                f"<tr><td>{r.left_dataset_name}.{r.left_column}</td>"
                f"<td>{r.right_dataset_name}.{r.right_column}</td>"
                f"<td>{int(r.confidence * 100)}%</td><td>{r.reason}</td></tr>"
                for r in relationships
            ]
        )
        if relationships
        else "<tr><td colspan='4'>No cross-dataset relationships detected.</td></tr>"
    )

    quality_html = ""
    if quality_report and quality_report.issues:
        quality_html = "".join(
            [
                f"<li><span class='badge badge-{'warning' if i.severity == 'HIGH' else 'info'}'>{i.severity}</span> "
                f"<strong>{i.category}</strong>: {i.description}</li>"
                for i in quality_report.issues
            ]
        )
    else:
        quality_html = "<li>✅ No referential integrity conflicts or duplicate key issues detected.</li>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>DataPilot Workspace Consolidated Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; line-height: 1.6; color: #2d3748; background-color: #f7fafc; margin: 0; padding: 24px; }}
        .container {{ max-width: 1050px; margin: 0 auto; background: #ffffff; padding: 36px; border-radius: 8px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }}
        h1 {{ color: #1a365d; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; margin-top: 0; }}
        h2 {{ color: #2b6cb0; margin-top: 28px; border-bottom: 1px solid #edf2f7; padding-bottom: 8px; }}
        .metric-card {{ display: inline-block; background: #ebf8ff; border: 1px solid #bee3f8; border-radius: 6px; padding: 12px 20px; margin: 8px 12px 8px 0; }}
        .metric-label {{ font-size: 12px; color: #4a5568; text-transform: uppercase; font-weight: bold; }}
        .metric-value {{ font-size: 22px; color: #2b6cb0; font-weight: bold; }}
        table {{ width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 14px; }}
        th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
        th {{ background-color: #f7fafc; color: #4a5568; font-weight: 600; }}
        .badge {{ display: inline-block; padding: 3px 8px; border-radius: 12px; font-size: 11px; font-weight: bold; }}
        .badge-warning {{ background: #feebc8; color: #744210; }}
        .badge-info {{ background: #e2e8f0; color: #4a5568; }}
        .footer {{ margin-top: 40px; font-size: 12px; color: #a0aec0; text-align: center; border-top: 1px solid #e2e8f0; padding-top: 16px; }}
    </style>
</head>
<body>
<div class="container">
    <h1>🌐 DataPilot Multi-Dataset Workspace Report</h1>
    <p>Consolidated workspace health, dataset registry, relationship mappings, and referential integrity audit.</p>

    <div>
        <div class="metric-card"><div class="metric-label">Registered Datasets</div><div class="metric-value">{total_datasets}</div></div>
        <div class="metric-card"><div class="metric-label">Total Workspace Rows</div><div class="metric-value">{total_rows:,}</div></div>
        <div class="metric-card"><div class="metric-label">Total Columns</div><div class="metric-value">{total_cols:,}</div></div>
        <div class="metric-card"><div class="metric-label">Memory Utilization</div><div class="metric-value">{total_mem:.1f} KB</div></div>
    </div>

    <h2>1. Workspace Dataset Registry</h2>
    <table>
        <thead>
            <tr><th>Dataset</th><th>Format</th><th>Sheet/Table</th><th>Rows</th><th>Columns</th><th>Memory</th><th>Lineage</th></tr>
        </thead>
        <tbody>{ds_rows_html}</tbody>
    </table>

    <h2>2. Inferred Relationships & Entity Links</h2>
    <table>
        <thead><tr><th>Source Column</th><th>Target Column</th><th>Confidence</th><th>Rationale</th></tr></thead>
        <tbody>{rel_rows_html}</tbody>
    </table>

    <h2>3. Cross-Dataset Quality & Referential Integrity</h2>
    <ul>{quality_html}</ul>

    <div class="footer">
        <p>DataPilot AI Analyst Agent &bull; Multi-File Intelligence Workspace &bull; Local deterministic audit</p>
    </div>
</div>
</body>
</html>
"""
    return html

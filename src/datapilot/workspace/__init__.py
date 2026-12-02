"""DataPilot multi-dataset workspace management, relationships, and integration."""

from datapilot.workspace.integration import (
    AppendPreviewResult,
    IntegrationError,
    JoinPreviewResult,
    execute_append,
    execute_join,
    preview_append,
    preview_join,
)
from datapilot.workspace.quality import (
    IntegrityIssue,
    WorkspaceQualityReport,
    audit_workspace_quality,
)
from datapilot.workspace.registry import DatasetEntry, WorkspaceRegistry, sanitize_dataset_id
from datapilot.workspace.relationships import SuggestedRelationship, detect_relationships

__all__ = [
    "AppendPreviewResult",
    "DatasetEntry",
    "IntegrationError",
    "IntegrityIssue",
    "JoinPreviewResult",
    "SuggestedRelationship",
    "WorkspaceQualityReport",
    "WorkspaceRegistry",
    "audit_workspace_quality",
    "detect_relationships",
    "execute_append",
    "execute_join",
    "preview_append",
    "preview_join",
    "sanitize_dataset_id",
]

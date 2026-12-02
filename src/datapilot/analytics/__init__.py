"""Statistical analysis and anomaly detection package for DataPilot."""

from datapilot.analytics.anomaly import (
    AnomalyResult,
    detect_iqr_outliers,
    detect_zscore_outliers,
)
from datapilot.analytics.stats import (
    CorrelationResult,
    StatisticalTestResult,
    compute_correlation_matrix,
    run_two_sample_ttest,
    run_welch_anova,
)

__all__ = [
    "AnomalyResult",
    "CorrelationResult",
    "StatisticalTestResult",
    "compute_correlation_matrix",
    "detect_iqr_outliers",
    "detect_zscore_outliers",
    "run_two_sample_ttest",
    "run_welch_anova",
]

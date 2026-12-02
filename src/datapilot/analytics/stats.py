"""Statistical analysis routines: correlation matrix and hypothesis tests."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


class StatsError(Exception):
    """Raised when statistical computation fails validation."""


@dataclass(frozen=True)
class CorrelationResult:
    """Correlation matrix and pairs ranking."""

    matrix: pd.DataFrame
    strong_correlations: list[dict[str, object]] = field(default_factory=list)


@dataclass(frozen=True)
class StatisticalTestResult:
    """Hypothesis testing metrics, assumptions, and limitations."""

    test_name: str
    statistic: float | None
    p_value: float | None
    is_significant: bool
    summary: str
    assumptions: list[str]
    limitations: list[str]


def compute_correlation_matrix(
    df: pd.DataFrame, method: str = "pearson", threshold: float = 0.5
) -> CorrelationResult:
    """Compute pairwise correlation matrix on numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        raise StatsError("At least 2 numeric columns are required to compute correlations.")

    corr_mat = num_df.corr(method=method).round(4)

    strong_pairs: list[dict[str, object]] = []
    cols = list(corr_mat.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            val = corr_mat.loc[c1, c2]
            if pd.notna(val) and abs(val) >= threshold:
                strong_pairs.append(
                    {
                        "col1": c1,
                        "col2": c2,
                        "correlation": round(float(val), 4),
                        "direction": "Positive" if val > 0 else "Negative",
                    }
                )

    strong_pairs.sort(key=lambda x: abs(float(x["correlation"])), reverse=True)
    return CorrelationResult(matrix=corr_mat, strong_correlations=strong_pairs)


def run_two_sample_ttest(
    df: pd.DataFrame, numeric_col: str, group_col: str, alpha: float = 0.05
) -> StatisticalTestResult:
    """Two-sample Welch's t-test comparing numeric means across 2 categorical groups."""
    if numeric_col not in df.columns or group_col not in df.columns:
        raise StatsError(f"Columns '{numeric_col}' and '{group_col}' must be present in dataset.")

    clean_df = df[[numeric_col, group_col]].dropna()
    groups = clean_df[group_col].unique()

    if len(groups) != 2:
        raise StatsError(
            f"Group column '{group_col}' must contain exactly 2 unique categories, got {len(groups)}."
        )

    g1_data = clean_df[clean_df[group_col] == groups[0]][numeric_col]
    g2_data = clean_df[clean_df[group_col] == groups[1]][numeric_col]

    if len(g1_data) < 3 or len(g2_data) < 3:
        raise StatsError("Each group must contain at least 3 valid observations.")

    # Welch's t-test (does not assume equal variance)
    res = stats.ttest_ind(g1_data, g2_data, equal_var=False)
    p_val = float(res.pvalue) if pd.notna(res.pvalue) else None
    stat = float(res.statistic) if pd.notna(res.statistic) else None
    sig = p_val is not None and p_val < alpha

    return StatisticalTestResult(
        test_name=f"Welch's Two-Sample t-test ({numeric_col} by {group_col})",
        statistic=round(stat, 4) if stat is not None else None,
        p_value=round(p_val, 6) if p_val is not None else None,
        is_significant=sig,
        summary=(
            f"Statistically significant difference (p < {alpha})"
            if sig
            else f"No statistically significant difference (p >= {alpha})"
        ),
        assumptions=[
            "Data in both groups is approximately normally distributed (robust for larger N).",
            "Observations are independent between and within groups.",
            "Welch's formulation does not assume equal population variances.",
        ],
        limitations=[
            "Statistical significance does not prove causal relationship.",
            "Sensitive to extreme outliers in small sample sizes.",
        ],
    )


def run_welch_anova(
    df: pd.DataFrame, numeric_col: str, group_col: str, alpha: float = 0.05
) -> StatisticalTestResult:
    """One-way ANOVA across 2 or more groups."""
    clean_df = df[[numeric_col, group_col]].dropna()
    groups = [group[numeric_col].values for _, group in clean_df.groupby(group_col)]

    if len(groups) < 2:
        raise StatsError("ANOVA requires at least 2 distinct groups.")
    if any(len(g) < 2 for g in groups):
        raise StatsError("All groups must contain at least 2 observations.")

    res = stats.f_oneway(*groups)
    p_val = float(res.pvalue) if pd.notna(res.pvalue) else None
    stat = float(res.statistic) if pd.notna(res.statistic) else None
    sig = p_val is not None and p_val < alpha

    return StatisticalTestResult(
        test_name=f"One-Way ANOVA ({numeric_col} across {group_col})",
        statistic=round(stat, 4) if stat is not None else None,
        p_value=round(p_val, 6) if p_val is not None else None,
        is_significant=sig,
        summary=(
            f"Statistically significant variance between group means (p < {alpha})"
            if sig
            else f"No significant variance between group means (p >= {alpha})"
        ),
        assumptions=[
            "Residuals are approximately normally distributed.",
            "Homogeneity of variance across groups.",
            "Mutually independent sampling.",
        ],
        limitations=[
            "Indicates that at least one group differs, but does not identify which pair.",
            "Can be inflated by heavy outliers.",
        ],
    )

"""Reusable chart preparation, recommendations, and rendering engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ChartType = Literal["bar", "line", "pie", "histogram", "scatter", "box"]


class ChartError(Exception):
    """Raised when chart inputs or rendering fails validation."""


@dataclass(frozen=True)
class ChartRecommendation:
    """Automatic chart recommendation based on column schema and cardinality."""

    chart_type: ChartType
    title: str
    x_col: str | None
    y_col: str | None
    rationale: str


@dataclass(frozen=True)
class ChartConfig:
    """Configuration options for rendering a chart."""

    chart_type: ChartType
    title: str
    x_col: str | None = None
    y_col: str | None = None
    color_col: str | None = None
    max_categories: int = 15
    bins: int = 20


def recommend_charts(df: pd.DataFrame) -> list[ChartRecommendation]:
    """Recommend best-practice charts based on numerical and categorical columns."""
    if df.empty or len(df.columns) == 0:
        return []

    recs: list[ChartRecommendation] = []
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    cat_cols = list(df.select_dtypes(exclude=[np.number]).columns)

    # 1. Distribution recommendations (Histograms & Box plots)
    for col in num_cols[:2]:
        recs.append(
            ChartRecommendation(
                chart_type="histogram",
                title=f"Distribution of {col}",
                x_col=str(col),
                y_col=None,
                rationale="Shows the frequency distribution and spread of numerical data.",
            )
        )
        recs.append(
            ChartRecommendation(
                chart_type="box",
                title=f"Box Plot of {col}",
                x_col=str(col),
                y_col=None,
                rationale="Highlights median, quartiles, and potential outliers.",
            )
        )

    # 2. Categorical breakdowns (Bar & Pie)
    for col in cat_cols:
        uniq = df[col].nunique(dropna=True)
        if 2 <= uniq <= 10:
            recs.append(
                ChartRecommendation(
                    chart_type="bar",
                    title=f"Frequency Breakdown of {col}",
                    x_col=str(col),
                    y_col=None,
                    rationale=f"Compares counts across {uniq} distinct categories.",
                )
            )
            recs.append(
                ChartRecommendation(
                    chart_type="pie",
                    title=f"Proportions of {col}",
                    x_col=str(col),
                    y_col=None,
                    rationale="Shows relative proportions and composition shares.",
                )
            )
            break

    # 3. Correlation / Relationships (Scatter & Line)
    if len(num_cols) >= 2:
        recs.append(
            ChartRecommendation(
                chart_type="scatter",
                title=f"{num_cols[0]} vs. {num_cols[1]}",
                x_col=str(num_cols[0]),
                y_col=str(num_cols[1]),
                rationale="Visualizes relationship, correlation, and potential clusters.",
            )
        )

    if num_cols:
        x_target = cat_cols[0] if cat_cols else num_cols[0]
        y_target = num_cols[0] if cat_cols else (num_cols[1] if len(num_cols) > 1 else num_cols[0])
        recs.append(
            ChartRecommendation(
                chart_type="line",
                title=f"Trend of {y_target}",
                x_col=str(x_target),
                y_col=str(y_target),
                rationale="Tracks directional trends and fluctuations across records.",
            )
        )

    return recs[:6]


def prepare_chart_data(df: pd.DataFrame, config: ChartConfig) -> pd.DataFrame:
    """Validate column types and return a clean, isolated DataFrame for plotting."""
    if df.empty:
        raise ChartError("Dataset is empty. Cannot generate chart.")

    needed_cols = [c for c in (config.x_col, config.y_col, config.color_col) if c is not None]
    for c in needed_cols:
        if c not in df.columns:
            raise ChartError(f"Selected column '{c}' is not present in dataset.")

    chart_df = df[needed_cols].copy(deep=True)

    # Type validations per chart
    if config.chart_type in ("histogram", "box"):
        target_num = config.x_col or config.y_col
        if not target_num:
            raise ChartError(f"{config.chart_type.capitalize()} requires a numerical column.")
        if not pd.api.types.is_numeric_dtype(chart_df[target_num]):
            raise ChartError(
                f"Column '{target_num}' must be numeric for a {config.chart_type} chart."
            )
        chart_df = chart_df.dropna(subset=[target_num])

    elif config.chart_type == "scatter":
        if not config.x_col or not config.y_col:
            raise ChartError("Scatter plot requires both X and Y columns.")
        if not pd.api.types.is_numeric_dtype(chart_df[config.x_col]):
            raise ChartError(f"X-axis column '{config.x_col}' must be numeric.")
        if not pd.api.types.is_numeric_dtype(chart_df[config.y_col]):
            raise ChartError(f"Y-axis column '{config.y_col}' must be numeric.")
        chart_df = chart_df.dropna(subset=[config.x_col, config.y_col])

    elif config.chart_type in ("bar", "pie"):
        col = config.x_col or config.y_col
        if not col:
            raise ChartError(f"{config.chart_type.capitalize()} chart requires a categorical column.")
        chart_df = chart_df.dropna(subset=[col])
        if chart_df[col].nunique() > config.max_categories:
            top_cats = chart_df[col].value_counts().nlargest(config.max_categories).index
            chart_df[col] = chart_df[col].apply(lambda x: x if x in top_cats else "Other")

    elif config.chart_type == "line":
        if not config.y_col:
            raise ChartError("Line chart requires a numeric Y-axis column.")
        if not pd.api.types.is_numeric_dtype(chart_df[config.y_col]):
            raise ChartError(f"Y-axis column '{config.y_col}' must be numeric.")
        subset_drop = [config.y_col]
        if config.x_col:
            subset_drop.append(config.x_col)
        chart_df = chart_df.dropna(subset=subset_drop)

    if chart_df.empty:
        raise ChartError("No non-null data points available to render this chart.")

    return chart_df


def render_matplotlib_figure(chart_df: pd.DataFrame, config: ChartConfig) -> plt.Figure:
    """Render a styled Matplotlib figure without altering any global state."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(7, 4.2))

    c_type = config.chart_type

    if c_type == "bar":
        col = config.x_col or config.y_col
        y_val_col = config.y_col if config.x_col and config.y_col and config.x_col != config.y_col else None

        if y_val_col and pd.api.types.is_numeric_dtype(chart_df[y_val_col]):
            agg = chart_df.groupby(col, as_index=False)[y_val_col].mean().sort_values(by=y_val_col, ascending=False)
            sns.barplot(data=agg, x=col, y=y_val_col, hue=col, legend=False, ax=ax, palette="Blues_r")
            ax.set_ylabel(f"Mean {y_val_col}")
        else:
            order = chart_df[col].value_counts().index
            sns.countplot(data=chart_df, x=col, order=order, hue=col, legend=False, ax=ax, palette="crest")
            ax.set_ylabel("Count")

        ax.set_xlabel(str(col))
        ax.tick_params(axis="x", rotation=35)

    elif c_type == "line":
        if config.x_col:
            sns.lineplot(data=chart_df, x=config.x_col, y=config.y_col, ax=ax, marker="o", color="#2b5c8f")
            ax.set_xlabel(str(config.x_col))
            ax.tick_params(axis="x", rotation=35)
        else:
            ax.plot(chart_df[config.y_col].values, marker="o", color="#2b5c8f")
            ax.set_xlabel("Index")
        ax.set_ylabel(str(config.y_col))

    elif c_type == "pie":
        col = config.x_col or config.y_col
        counts = chart_df[col].value_counts()
        ax.pie(
            counts.values,
            labels=[str(lbl) for lbl in counts.index],
            autopct="%1.1f%%",
            startangle=140,
            colors=sns.color_palette("pastel", len(counts)),
        )
        ax.axis("equal")

    elif c_type == "histogram":
        col = config.x_col or config.y_col
        sns.histplot(chart_df[col], bins=config.bins, kde=True, ax=ax, color="#3470a3")
        ax.set_xlabel(str(col))
        ax.set_ylabel("Frequency")

    elif c_type == "scatter":
        hue_val = config.color_col if config.color_col and config.color_col in chart_df.columns else None
        sns.scatterplot(
            data=chart_df,
            x=config.x_col,
            y=config.y_col,
            hue=hue_val,
            ax=ax,
            palette="viridis" if hue_val else None,
            alpha=0.8,
            s=45,
        )
        ax.set_xlabel(str(config.x_col))
        ax.set_ylabel(str(config.y_col))

    elif c_type == "box":
        col = config.x_col or config.y_col
        sns.boxplot(y=chart_df[col], ax=ax, color="#81a4cd", width=0.35)
        ax.set_ylabel(str(col))

    ax.set_title(config.title, fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig

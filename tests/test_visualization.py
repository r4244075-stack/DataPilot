"""Focused tests for Phase 3: Interactive Dashboards and Visualizations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from datapilot.visualization.charts import (
    ChartConfig,
    ChartError,
    prepare_chart_data,
    recommend_charts,
    render_matplotlib_figure,
)


@pytest.fixture
def viz_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "category": ["A", "B", "A", "C", "B", "A", None],
            "price": [10.5, 20.0, 15.2, 30.0, 22.1, 14.8, None],
            "quantity": [1, 2, 5, 2, 3, 1, 4],
            "date": pd.date_range("2026-01-01", periods=7, freq="D"),
        }
    )


def test_recommend_charts(viz_df: pd.DataFrame) -> None:
    recs = recommend_charts(viz_df)
    assert len(recs) > 0
    chart_types = {r.chart_type for r in recs}
    assert "histogram" in chart_types
    assert "box" in chart_types
    assert "bar" in chart_types

    # Empty df returns empty recommendations
    assert recommend_charts(pd.DataFrame()) == []


def test_prepare_chart_data_bar_and_pie(viz_df: pd.DataFrame) -> None:
    # Bar chart preparation
    cfg_bar = ChartConfig(chart_type="bar", title="Category Counts", x_col="category")
    df_bar = prepare_chart_data(viz_df, cfg_bar)
    assert len(df_bar) == 6  # 1 null dropped
    assert "category" in df_bar.columns

    # Pie chart preparation
    cfg_pie = ChartConfig(chart_type="pie", title="Category Share", x_col="category")
    df_pie = prepare_chart_data(viz_df, cfg_pie)
    assert len(df_pie) == 6


def test_prepare_chart_data_histogram_and_box(viz_df: pd.DataFrame) -> None:
    cfg_hist = ChartConfig(chart_type="histogram", title="Price Dist", x_col="price")
    df_hist = prepare_chart_data(viz_df, cfg_hist)
    assert len(df_hist) == 6  # 1 null dropped

    # Fails when given non-numeric
    cfg_invalid = ChartConfig(chart_type="histogram", title="Invalid", x_col="category")
    with pytest.raises(ChartError, match="must be numeric"):
        prepare_chart_data(viz_df, cfg_invalid)


def test_prepare_chart_data_scatter_and_line(viz_df: pd.DataFrame) -> None:
    cfg_scatter = ChartConfig(
        chart_type="scatter", title="Price vs Quantity", x_col="quantity", y_col="price"
    )
    df_scatter = prepare_chart_data(viz_df, cfg_scatter)
    assert len(df_scatter) == 6

    # Fails when Y column missing
    cfg_no_y = ChartConfig(chart_type="scatter", title="Missing Y", x_col="quantity")
    with pytest.raises(ChartError, match="requires both X and Y"):
        prepare_chart_data(viz_df, cfg_no_y)


def test_render_matplotlib_figures(viz_df: pd.DataFrame) -> None:
    for c_type in ["bar", "line", "pie", "histogram", "scatter", "box"]:
        x_col = "category" if c_type in ("bar", "pie") else "price"
        y_col = "quantity" if c_type in ("scatter", "line") else None
        if c_type == "scatter":
            x_col = "price"

        cfg = ChartConfig(chart_type=c_type, title=f"Test {c_type}", x_col=x_col, y_col=y_col)
        df_ready = prepare_chart_data(viz_df, cfg)
        fig = render_matplotlib_figure(df_ready, cfg)
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_preserves_source_dataframe(viz_df: pd.DataFrame) -> None:
    copy_df = viz_df.copy(deep=True)
    cfg = ChartConfig(chart_type="histogram", title="Price Dist", x_col="price")
    _ = prepare_chart_data(viz_df, cfg)
    pd.testing.assert_frame_equal(viz_df, copy_df)

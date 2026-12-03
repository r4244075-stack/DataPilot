# DataPilot AI Analyst Agent

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://datapilot-bnqe2cfxv5gmmutcljmsrb.streamlit.app/)

**Live Web App:** [https://datapilot-bnqe2cfxv5gmmutcljmsrb.streamlit.app/](https://datapilot-bnqe2cfxv5gmmutcljmsrb.streamlit.app/)

A modular Python-based AI Data Analyst & Multi-File Data Intelligence Workspace built with Streamlit.

---

## Capabilities & Architecture

DataPilot provides an end-to-end, reproducible data intelligence suite without modifying original data:

1. **Data Ingestion & Schema Validation**:
   - Supported formats: **CSV** (with multi-encoding fallback), **Excel** (`.xlsx`, `.xlsm` with sheet selection), **JSON** (records, lines, nested objects), **Parquet**, and **SQLite** (`.db`, `.sqlite`, `.sqlite3` with table selection).
   - Ingestion safeguards: Deep-copied preservation of pristine uploaded datasets, missingness profiles, and structural warnings.
2. **Exploratory Data Analysis (EDA)**:
   - Numerical summary metrics (count, mean, standard deviation, quartiles, median, min/max, skewness).
   - Categorical cardinality and top value frequency breakdowns.
   - Missing-value and duplicate-row auditing with automated data quality insights.
3. **Interactive Data Cleaning**:
   - Reversible transformations on a separate working DataFrame: missing value imputation (drop rows/columns, mean, median, mode, custom value), deduplication, column renaming, and safe data type casting (`int`, `float`, `str`, `bool`, `datetime`).
   - Mandatory before/after impact previews and one-click reset to original data.
4. **Interactive Dashboards & Visualizations**:
   - Automated chart recommendations based on column types and distributions.
   - Six core chart types: **Bar**, **Line**, **Pie**, **Histogram**, **Scatter**, and **Box Plot** powered by Matplotlib and Seaborn.
   - Interactive cross-filtering pane across categorical columns.
5. **Statistical Analysis & Anomaly Detection**:
   - Pearson and Spearman correlation matrices with heatmap rendering and significant-pair rankings.
   - Hypothesis testing: Welch's Two-Sample t-test and One-Way ANOVA with explicit assumptions and limitations.
   - Multi-column outlier detection via **IQR** and **Z-Score** with tunable thresholds, metric summaries, and read-only outlier record preview.
6. **Predictive Analytics & Forecasting**:
   - Supervised Regression: Linear Regression & Random Forest Regressor with MAE, RMSE, $R^2$, and actual-vs-predicted diagnostic plots.
   - Supervised Classification: Logistic Regression & Random Forest Classifier with Accuracy, Precision, Recall, Macro F1, and confusion matrix heatmap.
   - Time-Series Forecasting: Chronological train/test split (leakage-free) using Exponential Smoothing with empirical 95% confidence intervals and multi-step projection.
7. **AI Analyst — Ask Your Data**:
   - Deterministic, zero-API-key natural-language interface answering dataset questions based strictly on computed statistics, missingness, correlations, anomalies, and column distributions.
   - Calculation evidence logs and recommended follow-up questions.
8. **Reports & Exports**:
   - One-click export of the cleaned working dataset to CSV or Excel (`.xlsx`).
   - Standalone, styled HTML analysis report generator with user-selectable sections.

---

## Setup & Running Locally

### 1. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Install Package & Dependencies
```powershell
pip install -e .
pip install pytest
```

### 3. Run the Automated Test Suite
```powershell
pytest -v
```

### 4. Launch the Streamlit Application
```powershell
streamlit run src/datapilot/app.py
```

---

## Configuration & Environment Variables

Copy `.env.example` to `.env` if custom runtime configurations or optional API keys are needed:
```
DATAPILOT_ENV=development
DATAPILOT_LOG_LEVEL=INFO
# GEMINI_API_KEY=your_optional_key_here
```
*Note: DataPilot works completely out-of-the-box in local deterministic mode without any API keys or internet access.*

---

## Project Structure

```
datapilot/
├── .github/workflows/ci.yml       # GitHub Actions CI workflow
├── .streamlit/config.toml         # Professional Streamlit theme & server configuration
├── .env.example                   # Environment configuration template
├── .gitignore                     # Git exclusion rules
├── pyproject.toml                 # Package definition & build configuration
├── requirements.txt               # Pinned core dependencies
├── README.md                      # Comprehensive documentation
├── src/
│   └── datapilot/                 # Modular Python package
│       ├── __init__.py
│       ├── app.py                 # Streamlit application entrypoint
│       ├── config.py              # Directory paths & app constants
│       ├── ingestion/             # Ingestion & validation engine
│       ├── eda/                   # Exploratory data analysis profiler
│       ├── cleaning/              # Reversible data cleaning transformers
│       ├── visualization/         # Chart recommenders & rendering
│       ├── analytics/             # Correlation, hypothesis tests & outliers
│       ├── ml/                    # Regression, classification & forecasting
│       ├── ai/                    # Natural language Ask Your Data analyst
│       ├── reporting/             # HTML reports & CSV/Excel exporters
│       └── workspace/             # Multi-file registry, relationships, joins & audit
└── tests/                         # Comprehensive unit & integration test suite
    ├── test_smoke.py
    ├── test_ingestion.py
    ├── test_cleaning_eda.py
    ├── test_visualization.py
    ├── test_analytics.py
    ├── test_ml.py
    ├── test_reports_ai.py
    ├── test_workspace_multifile.py
    └── test_e2e_qa.py
```

---

## Multi-File Data Intelligence Workspace (Phases 10–12)

DataPilot supports a full multi-dataset workflow:

1. **Multi-File Ingestion & Registry**:
   - Upload multiple heterogeneous files (CSV, Excel sheets, JSON/JSONL, Parquet, SQLite tables) into a single session.
   - Manage each dataset independently with active dataset switching, lineage tracking, and safe removal without modifying original files.
2. **Automatic Relationship Detection**:
   - Heuristic primary/foreign key discovery using normalized column names and value set overlap ratios.
   - Confidence scoring (High/Medium/Low) with null and duplicate ratio diagnostics.
3. **Dataset Integration Studio**:
   - SQL-grade joins: **Inner**, **Left**, **Right**, and **Full Outer** with Cartesian explosion simulation and collision safeguards.
   - Multi-table **Union / Append** with column alignment and schema reconciliation.
   - Integrated datasets are automatically registered into the workspace as first-class working tables.
4. **Cross-Dataset Quality & Referential Integrity**:
   - Audits orphan foreign keys, duplicate primary candidates, and schema/type mismatches across tables.
5. **Multi-Dataset AI Analyst & Consolidated Reports**:
   - Natural-language queries answering cross-table questions (e.g. comparing metrics across tables or joining tables implicitly).
   - Standalone consolidated HTML workspace reports detailing all loaded datasets, discovered relationships, quality flags, and integration history.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

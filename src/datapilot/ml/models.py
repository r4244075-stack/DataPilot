"""Supervised machine learning routines: regression and classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class MLError(Exception):
    """Raised when ML validation or model training fails."""


@dataclass(frozen=True)
class RegressionResult:
    """Evaluation metrics and test predictions for regression."""

    model_name: str
    target_column: str
    feature_columns: list[str]
    train_size: int
    test_size: int
    mae: float
    rmse: float
    r2: float
    actual_vs_predicted: pd.DataFrame
    methodology: str


@dataclass(frozen=True)
class ClassificationResult:
    """Evaluation metrics, confusion matrix, and labels for classification."""

    model_name: str
    target_column: str
    feature_columns: list[str]
    classes: list[str]
    train_size: int
    test_size: int
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    confusion_matrix: list[list[int]]
    methodology: str


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a scikit-learn preprocessor pipeline to prevent data leakage."""
    num_cols = list(X.select_dtypes(include=[np.number]).columns)
    cat_cols = list(X.select_dtypes(exclude=[np.number]).columns)

    transformers = []
    if num_cols:
        num_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipeline, num_cols))

    if cat_cols:
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipeline, cat_cols))

    return ColumnTransformer(transformers=transformers)


def train_regressor(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str] | None = None,
    algorithm: Literal["linear", "random_forest"] = "linear",
    test_size: float = 0.2,
    random_state: int = 42,
) -> RegressionResult:
    """Train a supervised regression model with strict leakage prevention."""
    if df.empty:
        raise MLError("Dataset is empty.")
    if target_col not in df.columns:
        raise MLError(f"Target column '{target_col}' not found in dataset.")

    # Drop target nulls
    clean_df = df.dropna(subset=[target_col]).copy(deep=True)
    if len(clean_df) < 10:
        raise MLError("At least 10 valid observations are required to train a regression model.")

    if not pd.api.types.is_numeric_dtype(clean_df[target_col]):
        raise MLError(f"Regression target '{target_col}' must be numeric.")

    if feature_cols is None:
        feature_cols = [c for c in clean_df.columns if c != target_col]
    else:
        for f in feature_cols:
            if f not in clean_df.columns:
                raise MLError(f"Feature '{f}' not found in dataset.")
        feature_cols = [f for f in feature_cols if f != target_col]

    if not feature_cols:
        raise MLError("At least one feature column is required.")

    X = clean_df[feature_cols]
    y = clean_df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = _build_preprocessor(X_train)

    if algorithm == "linear":
        model = LinearRegression()
        model_name = "Linear Regression"
    elif algorithm == "random_forest":
        model = RandomForestRegressor(n_estimators=100, random_state=random_state)
        model_name = "Random Forest Regressor"
    else:
        raise MLError(f"Unsupported regression algorithm '{algorithm}'.")

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", model)])

    # Fit exclusively on training data
    pipeline.fit(X_train, y_train)

    # Evaluate exclusively on holdout test set
    y_pred = pipeline.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    avp = pd.DataFrame(
        {"Actual": np.round(y_test, 4), "Predicted": np.round(y_pred, 4)}
    ).reset_index(drop=True)

    methodology = (
        f"Train/Test Split ({int((1 - test_size) * 100)}% train / {int(test_size * 100)}% test). "
        "Median imputation and standard scaling fit strictly on training set to prevent leakage. "
        "Metrics reflect out-of-sample generalization, not guaranteed future performance."
    )

    return RegressionResult(
        model_name=model_name,
        target_column=target_col,
        feature_columns=feature_cols,
        train_size=len(X_train),
        test_size=len(X_test),
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        r2=round(r2, 4),
        actual_vs_predicted=avp,
        methodology=methodology,
    )


def train_classifier(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str] | None = None,
    algorithm: Literal["logistic", "random_forest"] = "logistic",
    test_size: float = 0.2,
    random_state: int = 42,
) -> ClassificationResult:
    """Train a supervised classification model with strict leakage prevention."""
    if df.empty:
        raise MLError("Dataset is empty.")
    if target_col not in df.columns:
        raise MLError(f"Target column '{target_col}' not found.")

    clean_df = df.dropna(subset=[target_col]).copy(deep=True)
    if len(clean_df) < 10:
        raise MLError("At least 10 valid observations are required to train a classification model.")

    classes = [str(c) for c in np.unique(clean_df[target_col])]
    if len(classes) < 2:
        raise MLError(f"Classification target '{target_col}' must have at least 2 distinct classes.")

    if feature_cols is None:
        feature_cols = [c for c in clean_df.columns if c != target_col]
    else:
        for f in feature_cols:
            if f not in clean_df.columns:
                raise MLError(f"Feature '{f}' not found in dataset.")
        feature_cols = [f for f in feature_cols if f != target_col]

    if not feature_cols:
        raise MLError("At least one feature column is required.")

    X = clean_df[feature_cols]

    # Convert target to a standard Python object array to ensure seamless scikit-learn / pyarrow compatibility
    y = np.array([str(val) for val in clean_df[target_col]], dtype=object)

    # Check stratification feasibility
    min_class_count = min(clean_df[target_col].value_counts())
    stratify = y if min_class_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    preprocessor = _build_preprocessor(X_train)

    if algorithm == "logistic":
        model = LogisticRegression(max_iter=500, random_state=random_state)
        model_name = "Logistic Regression"
    elif algorithm == "random_forest":
        model = RandomForestClassifier(n_estimators=100, random_state=random_state)
        model_name = "Random Forest Classifier"
    else:
        raise MLError(f"Unsupported classification algorithm '{algorithm}'.")

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    methodology = (
        f"Train/Test Split ({int((1 - test_size) * 100)}% train / {int(test_size * 100)}% test). "
        "Preprocessing and one-hot encoders fitted strictly on training data. "
        "Test metrics represent unobserved evaluation data."
    )

    return ClassificationResult(
        model_name=model_name,
        target_column=target_col,
        feature_columns=feature_cols,
        classes=classes,
        train_size=len(X_train),
        test_size=len(X_test),
        accuracy=round(acc, 4),
        precision_macro=round(prec, 4),
        recall_macro=round(rec, 4),
        f1_macro=round(f1, 4),
        confusion_matrix=cm,
        methodology=methodology,
    )

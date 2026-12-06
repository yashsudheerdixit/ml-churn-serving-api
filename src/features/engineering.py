"""Shared sklearn feature engineering and ColumnTransformer preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ENGINEERED_FEATURES = [
    "tickets_per_month",
    "charge_per_login",
    "engagement_score",
]


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-specific behavioral ratios without leaking target or split statistics."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> DomainFeatureEngineer:
        _ = X, y
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
        charges = pd.to_numeric(df["monthly_charges"], errors="coerce")
        tickets = pd.to_numeric(df["support_tickets_30d"], errors="coerce")
        logins = pd.to_numeric(df["login_days_30d"], errors="coerce")
        trend = pd.to_numeric(df["usage_trend_ratio"], errors="coerce")

        df["tickets_per_month"] = tickets / np.maximum(tenure, 1.0)
        df["charge_per_login"] = charges / (np.maximum(logins, 0.0) + 1.0)
        df["engagement_score"] = logins * trend
        return df


def build_preprocessor() -> Pipeline:
    """Build deterministic preprocessing pipeline shared across training and serving."""
    all_numeric = NUMERIC_FEATURES + ENGINEERED_FEATURES

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, all_numeric),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("domain", DomainFeatureEngineer()),
            ("columns", col_transformer),
        ]
    )

"""Tests for synthetic data determinism, zero-leakage preprocessing, and champion quality gate."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, RAW_DATA_DIR, RAW_FEATURE_COLUMNS
from src.data.generate_data import generate_churn_frame
from src.features.engineering import DomainFeatureEngineer


def test_data_generation_is_deterministic_and_balanced() -> None:
    df1 = generate_churn_frame(n_rows=500, seed=42, drifted=False)
    df2 = generate_churn_frame(n_rows=500, seed=42, drifted=False)
    pd.testing.assert_frame_equal(df1, df2)

    churn_rate = float(df1["churn"].mean())
    assert 0.12 <= churn_rate <= 0.30


def test_domain_feature_engineer_preserves_nans_without_leakage() -> None:
    df = pd.DataFrame(
        [
            {
                "tenure_months": np.nan,
                "monthly_charges": 100.0,
                "support_tickets_30d": 3.0,
                "login_days_30d": 4.0,
                "usage_trend_ratio": 0.8,
                "contract_type": "month-to-month",
                "payment_method": "credit_card",
                "plan_tier": "growth",
            },
            {
                "tenure_months": 10.0,
                "monthly_charges": 50.0,
                "support_tickets_30d": 2.0,
                "login_days_30d": 9.0,
                "usage_trend_ratio": 1.1,
                "contract_type": "one-year",
                "payment_method": "invoice",
                "plan_tier": "starter",
            },
        ]
    )
    eng = DomainFeatureEngineer()
    out = eng.fit_transform(df)
    # Row 0 has NaN tenure_months -> tickets_per_month must remain NaN for fold-safe imputer
    assert pd.isna(out.loc[0, "tickets_per_month"])
    assert out.loc[1, "tickets_per_month"] == 0.2
    assert out.loc[1, "charge_per_login"] == 5.0
    assert np.isclose(out.loc[1, "engagement_score"], 9.9)


def test_champion_artifact_reproducible_and_passes_roc_auc_gate(tmp_path: Path) -> None:
    model_path = ARTIFACTS_DIR / "champion_model.joblib"
    meta_path = ARTIFACTS_DIR / "model_metadata.json"
    holdout_path = RAW_DATA_DIR / "holdout_test.csv"

    assert model_path.exists()
    assert meta_path.exists()
    assert holdout_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["champion_metrics"]["roc_auc"] >= 0.80

    pipeline = joblib.load(model_path)
    holdout = pd.read_csv(holdout_path).head(25)
    probs_first = pipeline.predict_proba(holdout[RAW_FEATURE_COLUMNS])[:, 1]

    # Round-trip re-serialization produces identical probabilities
    reloaded = joblib.load(joblib.dump(pipeline, tmp_path / "copy.joblib")[0])
    probs_second = reloaded.predict_proba(holdout[RAW_FEATURE_COLUMNS])[:, 1]
    np.testing.assert_allclose(probs_first, probs_second, atol=1e-7)

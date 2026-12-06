"""Tests for PSI math and automated normal vs. drifted batch detection."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, RAW_DATA_DIR
from src.monitoring.drift_monitor import compute_psi, evaluate_batch_drift


def test_psi_is_near_zero_for_identical_distributions_and_high_on_shift() -> None:
    expected = np.full(10, 0.10)
    same_counts = np.full(10, 100)
    shifted_counts = np.array([5, 5, 10, 10, 20, 50, 100, 200, 300, 300])

    assert compute_psi(expected, same_counts) < 0.01
    assert compute_psi(expected, shifted_counts) > 0.25


def test_drift_monitor_normal_is_healthy_and_drifted_is_critical() -> None:
    metadata = json.loads((ARTIFACTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(ARTIFACTS_DIR / "champion_model.joblib")
    ref_sample = pd.read_csv(ARTIFACTS_DIR / "reference_sample.csv")

    normal_df = pd.read_csv(RAW_DATA_DIR / "production_batch_normal.csv")
    drifted_df = pd.read_csv(RAW_DATA_DIR / "production_batch_drifted.csv")

    normal_rep = evaluate_batch_drift(
        "production_batch_normal", normal_df, metadata, pipeline, ref_sample
    )
    drifted_rep = evaluate_batch_drift(
        "production_batch_drifted", drifted_df, metadata, pipeline, ref_sample
    )

    assert normal_rep["overall_status"] == "HEALTHY"
    assert normal_rep["prediction_drift"]["psi"] < 0.10

    assert drifted_rep["overall_status"] == "CRITICAL_DRIFT"
    assert drifted_rep["status_counts"]["CRITICAL"] >= 3
    assert drifted_rep["prediction_drift"]["psi"] > 0.25
    assert drifted_rep["numeric_features"]["support_tickets_30d"]["psi"] > 0.25
    assert drifted_rep["numeric_features"]["monthly_charges"]["cur_missing_rate"] >= 0.08

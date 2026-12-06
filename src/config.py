"""Centralized paths and runtime configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DATA_DIR = PROJECT_ROOT / "docs" / "data"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets_30d",
    "login_days_30d",
    "usage_trend_ratio",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "payment_method",
    "plan_tier",
]

RAW_FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "churn"


def get_mlflow_tracking_uri() -> str:
    default_uri = (PROJECT_ROOT / "mlruns").resolve().as_uri()
    return os.getenv("MLFLOW_TRACKING_URI", default_uri)


def get_model_artifact_path() -> Path:
    raw = Path(os.getenv("MODEL_ARTIFACT_PATH", "artifacts/champion_model.joblib"))
    return raw if raw.is_absolute() else PROJECT_ROOT / raw


def get_model_metadata_path() -> Path:
    raw = Path(os.getenv("MODEL_METADATA_PATH", "artifacts/model_metadata.json"))
    return raw if raw.is_absolute() else PROJECT_ROOT / raw


def get_inference_log_path() -> Path:
    raw = Path(os.getenv("INFERENCE_LOG_PATH", "artifacts/inference_log.jsonl"))
    return raw if raw.is_absolute() else PROJECT_ROOT / raw

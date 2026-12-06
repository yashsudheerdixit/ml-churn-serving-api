"""Pydantic v2 strict validation schemas for FastAPI churn inference."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenure_months: float | None = Field(default=None, ge=0.0, le=120.0)
    monthly_charges: float | None = Field(default=None, ge=0.0, le=1000.0)
    support_tickets_30d: float | None = Field(default=None, ge=0.0, le=100.0)
    login_days_30d: float | None = Field(default=None, ge=0.0, le=31.0)
    usage_trend_ratio: float | None = Field(default=None, ge=0.0, le=10.0)
    contract_type: Literal["month-to-month", "one-year", "two-year"] | None = None
    payment_method: Literal[
        "credit_card", "bank_transfer", "electronic_check", "invoice"
    ] | None = None
    plan_tier: Literal["starter", "growth", "enterprise"] | None = None


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class RiskFactor(BaseModel):
    feature: str
    value: Any
    contribution: float = 0.0
    reason: str


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    top_risk_factors: list[RiskFactor]
    latency_ms: float


class BatchSummary(BaseModel):
    total_records: int
    predicted_churn_count: int
    predicted_churn_rate: float
    mean_probability: float
    risk_tier_counts: dict[str, int]
    latency_ms: float


class BatchPredictResponse(BaseModel):
    summary: BatchSummary
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_version: str
    optimal_threshold: float


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    mlflow_run_id: str
    trained_at: str
    optimal_threshold: float
    champion_metrics: dict[str, Any]
    top_feature_importances: list[dict[str, Any]]

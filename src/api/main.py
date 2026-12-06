"""FastAPI production inference service with JSON logging, validation, and telemetry."""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from src import __version__
from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    BatchSummary,
    CustomerFeatures,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    RiskFactor,
)
from src.config import (
    PROJECT_ROOT,
    RAW_FEATURE_COLUMNS,
    get_inference_log_path,
    get_model_artifact_path,
    get_model_metadata_path,
)


class _JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)  # type: ignore[arg-type]
        return json.dumps(payload)


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger("churn_api")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonLogFormatter())
        logger.addHandler(handler)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    return logger


logger = _configure_logger()


class ModelRegistryState:
    """Holds serialized champion pipeline, metadata, and inference JSONL sink."""

    def __init__(self) -> None:
        self.pipeline: Any = None
        self.metadata: dict[str, Any] = {}
        self.model_path: Path = get_model_artifact_path()
        self.metadata_path: Path = get_model_metadata_path()
        self.log_path: Path = get_inference_log_path()

    def load(self) -> None:
        self.model_path = get_model_artifact_path()
        self.metadata_path = get_model_metadata_path()
        self.log_path = get_inference_log_path()

        if not self.model_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Model artifacts missing ({self.model_path}, {self.metadata_path}). "
                "Run `python -m src.training.train` first."
            )
        self.pipeline = joblib.load(self.model_path)
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def ensure_loaded(self) -> None:
        if self.pipeline is None or not self.metadata:
            self.load()

    def append_inference_logs(
        self,
        records: list[dict[str, Any]],
        probs: list[float],
        preds: list[int],
    ) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC).isoformat()
        with self.log_path.open("a", encoding="utf-8") as fh:
            for rec, prob, pred in zip(records, probs, preds, strict=False):
                entry = {
                    "timestamp": now,
                    "model_version": self.metadata.get("model_version", "unknown"),
                    "features": rec,
                    "predicted_prob": round(float(prob), 6),
                    "predicted_label": int(pred),
                }
                fh.write(json.dumps(entry) + "\n")


_state = ModelRegistryState()


def get_state() -> ModelRegistryState:
    _state.ensure_loaded()
    return _state


def _assign_risk_tier(prob: float, threshold: float) -> str:
    if prob >= max(0.65, threshold + 0.15):
        return "HIGH"
    if prob >= max(0.32, threshold - 0.10):
        return "MEDIUM"
    return "LOW"


def _compute_risk_factors(record: dict[str, Any], metadata: dict[str, Any]) -> list[RiskFactor]:
    """Identify customer-specific behavioral signals aligned with model risk drivers."""
    ref_num = metadata.get("reference_stats", {}).get("numeric", {})
    factors: list[tuple[float, RiskFactor]] = []

    tickets = record.get("support_tickets_30d")
    if tickets is not None:
        ref_mean = float(ref_num.get("support_tickets_30d", {}).get("mean", 1.25))
        if tickets >= 3:
            factors.append(
                (
                    float(tickets),
                    RiskFactor(
                        feature="support_tickets_30d",
                        value=tickets,
                        reason=f"Elevated 30d support tickets ({tickets} vs baseline mean {ref_mean:.2f})",
                    ),
                )
            )

    if record.get("contract_type") == "month-to-month":
        factors.append(
            (
                2.5,
                RiskFactor(
                    feature="contract_type",
                    value="month-to-month",
                    reason="Month-to-month contract carries higher voluntary churn propensity",
                ),
            )
        )

    trend = record.get("usage_trend_ratio")
    if trend is not None and trend < 0.85:
        factors.append(
            (
                (1.0 - float(trend)) * 4.0,
                RiskFactor(
                    feature="usage_trend_ratio",
                    value=trend,
                    reason=f"Declining product usage trend ({trend:.2f} < 0.85 baseline)",
                ),
            )
        )

    tenure = record.get("tenure_months")
    if tenure is not None and tenure <= 6:
        factors.append(
            (
                2.2,
                RiskFactor(
                    feature="tenure_months",
                    value=tenure,
                    reason=f"Early-lifecycle account ({tenure:.0f} months tenure)",
                ),
            )
        )

    logins = record.get("login_days_30d")
    if logins is not None and logins <= 7:
        factors.append(
            (
                2.0,
                RiskFactor(
                    feature="login_days_30d",
                    value=logins,
                    reason=f"Low monthly engagement ({logins:.0f} active login days in 30d)",
                ),
            )
        )

    charges = record.get("monthly_charges")
    if charges is not None:
        ref_charges = float(ref_num.get("monthly_charges", {}).get("mean", 80.0))
        if charges > ref_charges * 1.25:
            factors.append(
                (
                    1.6,
                    RiskFactor(
                        feature="monthly_charges",
                        value=charges,
                        reason=f"Above-average monthly spend (${charges:.2f} vs ${ref_charges:.2f} mean)",
                    ),
                )
            )

    if record.get("payment_method") == "electronic_check":
        factors.append(
            (
                1.3,
                RiskFactor(
                    feature="payment_method",
                    value="electronic_check",
                    reason="Electronic check payment method correlates with higher involuntary/voluntary churn",
                ),
            )
        )

    factors.sort(key=lambda pair: -pair[0])
    top = [rf for _, rf in factors[:3]]
    if not top:
        top = [
            RiskFactor(
                feature="overall_profile",
                value="stable",
                reason="No elevated churn risk indicators triggered",
            )
        ]
    return top


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        _state.load()
        logger.info(
            "Model loaded successfully",
            extra={
                "extra_fields": {
                    "model_name": _state.metadata.get("model_name"),
                    "model_version": _state.metadata.get("model_version"),
                }
            },
        )
    except FileNotFoundError as exc:
        logger.warning(str(exc))
    yield


app = FastAPI(
    title="ml-churn-serving-api",
    description="Production churn prediction API backed by MLflow-promoted scikit-learn/XGBoost pipeline.",
    version=__version__,
    lifespan=lifespan,
)


@app.middleware("http")
async def add_timing_and_logging(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    logger.info(
        "HTTP request handled",
        extra={
            "extra_fields": {
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": elapsed_ms,
            }
        },
    )
    return response


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    try:
        state = get_state()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return HealthResponse(
        status="ok",
        model_loaded=state.pipeline is not None,
        model_name=state.metadata["model_name"],
        model_version=state.metadata["model_version"],
        optimal_threshold=float(state.metadata["optimal_threshold"]),
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    try:
        state = get_state()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ModelInfoResponse(
        model_name=state.metadata["model_name"],
        model_version=state.metadata["model_version"],
        mlflow_run_id=state.metadata["mlflow_run_id"],
        trained_at=state.metadata["trained_at"],
        optimal_threshold=float(state.metadata["optimal_threshold"]),
        champion_metrics=state.metadata["champion_metrics"],
        top_feature_importances=state.metadata["top_feature_importances"],
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_single(payload: CustomerFeatures) -> PredictionResponse:
    t0 = time.perf_counter()
    state = get_state()

    record = payload.model_dump()
    df = pd.DataFrame([record])[RAW_FEATURE_COLUMNS]
    prob = float(state.pipeline.predict_proba(df)[0, 1])
    threshold = float(state.metadata["optimal_threshold"])
    pred = int(prob >= threshold)
    tier = _assign_risk_tier(prob, threshold)
    factors = _compute_risk_factors(record, state.metadata)
    state.append_inference_logs([record], [prob], [pred])

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return PredictionResponse(
        churn_probability=round(prob, 4),
        churn_prediction=pred,
        risk_tier=tier,  # type: ignore[arg-type]
        top_risk_factors=factors,
        latency_ms=latency_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    t0 = time.perf_counter()
    state = get_state()

    records = [item.model_dump() for item in payload.records]
    df = pd.DataFrame(records)[RAW_FEATURE_COLUMNS]
    probs = state.pipeline.predict_proba(df)[:, 1].astype(float).tolist()
    threshold = float(state.metadata["optimal_threshold"])

    predictions: list[PredictionResponse] = []
    preds: list[int] = []
    tier_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    per_item_latency = round(((time.perf_counter() - t0) * 1000.0) / max(len(records), 1), 3)

    for record, prob in zip(records, probs, strict=False):
        pred = int(prob >= threshold)
        tier = _assign_risk_tier(prob, threshold)
        tier_counts[tier] += 1
        preds.append(pred)
        predictions.append(
            PredictionResponse(
                churn_probability=round(prob, 4),
                churn_prediction=pred,
                risk_tier=tier,  # type: ignore[arg-type]
                top_risk_factors=_compute_risk_factors(record, state.metadata),
                latency_ms=per_item_latency,
            )
        )

    state.append_inference_logs(records, probs, preds)
    total_latency = round((time.perf_counter() - t0) * 1000.0, 3)
    churn_count = sum(preds)

    return BatchPredictResponse(
        summary=BatchSummary(
            total_records=len(records),
            predicted_churn_count=churn_count,
            predicted_churn_rate=round(churn_count / len(records), 4),
            mean_probability=round(sum(probs) / len(probs), 4),
            risk_tier_counts=tier_counts,
            latency_ms=total_latency,
        ),
        predictions=predictions,
    )


_docs_dir = PROJECT_ROOT / "docs"
if _docs_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(_docs_dir), html=True), name="ui")

    @app.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/ui/")

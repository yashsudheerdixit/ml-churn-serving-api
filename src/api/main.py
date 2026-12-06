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
import numpy as np
import pandas as pd
import xgboost as xgb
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
    if prob >= max(0.55, threshold + 0.15):
        return "HIGH"
    if prob >= max(0.22, threshold - 0.10):
        return "MEDIUM"
    return "LOW"


def _transformed_feature_names(pre: Any) -> list[str]:
    col_transformer = pre.named_steps["columns"]
    names: list[str] = []
    for name, trans, cols in col_transformer.transformers_:
        if name == "num":
            names.extend(list(cols))
        elif name == "cat":
            encoder = trans.named_steps["encoder"]
            names.extend(encoder.get_feature_names_out(cols).tolist())
    return names


def _parent_feature_name(encoded_name: str) -> str:
    for prefix in ("contract_type_", "payment_method_", "plan_tier_"):
        if encoded_name.startswith(prefix):
            return prefix[:-1]
    return encoded_name


def _compute_batch_attributions(
    df: pd.DataFrame,
    pipeline: Any,
) -> list[dict[str, float]]:
    """Compute per-customer model attributions (native XGBoost TreeSHAP / linear contribs)."""
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    X_trans = pre.transform(df)
    feat_names = _transformed_feature_names(pre)

    estimators = (
        [cal.estimator for cal in clf.calibrated_classifiers_]
        if hasattr(clf, "calibrated_classifiers_")
        else [clf]
    )

    contrib_sum = np.zeros((len(df), len(feat_names)), dtype=float)
    for est in estimators:
        if hasattr(est, "get_booster"):
            dmat = xgb.DMatrix(X_trans)
            shap_matrix = est.get_booster().predict(dmat, pred_contribs=True)
            contrib_sum += shap_matrix[:, :-1]
        elif hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=float).ravel()
            contrib_sum += X_trans * coef
        elif hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_, dtype=float)
            contrib_sum += np.abs(X_trans) * imp

    contrib_avg = contrib_sum / max(len(estimators), 1)
    results: list[dict[str, float]] = []
    for row_idx in range(len(df)):
        grouped: dict[str, float] = {}
        for col_idx, name in enumerate(feat_names):
            parent = _parent_feature_name(name)
            grouped[parent] = grouped.get(parent, 0.0) + float(contrib_avg[row_idx, col_idx])
        results.append(grouped)
    return results


def _format_factor_reason(feature: str, value: Any, contrib: float) -> str:
    direction = "increases" if contrib >= 0 else "reduces"
    return f"{feature}={value} ({direction} churn log-odds by {contrib:+.3f} TreeSHAP)"


def _compute_risk_factors(
    record: dict[str, Any],
    attributions: dict[str, float],
) -> list[RiskFactor]:
    """Rank top per-customer model attributions (TreeSHAP / linear contributions)."""
    enriched: dict[str, Any] = dict(record)
    tenure = record.get("tenure_months")
    charges = record.get("monthly_charges")
    tickets = record.get("support_tickets_30d")
    logins = record.get("login_days_30d")
    trend = record.get("usage_trend_ratio")
    if tickets is not None and tenure is not None:
        enriched["tickets_per_month"] = round(float(tickets) / max(float(tenure), 1.0), 3)
    if charges is not None and logins is not None:
        enriched["charge_per_login"] = round(float(charges) / (max(float(logins), 0.0) + 1.0), 2)
    if logins is not None and trend is not None:
        enriched["engagement_score"] = round(float(logins) * float(trend), 2)

    positive = sorted(
        [(feat, val) for feat, val in attributions.items() if val > 0],
        key=lambda item: -item[1],
    )
    chosen = positive[:3] if positive else sorted(
        attributions.items(), key=lambda item: -abs(item[1])
    )[:3]

    return [
        RiskFactor(
            feature=feat,
            value=enriched.get(feat),
            contribution=round(val, 4),
            reason=_format_factor_reason(feat, enriched.get(feat), val),
        )
        for feat, val in chosen
    ]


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
    attributions = _compute_batch_attributions(df, state.pipeline)[0]
    factors = _compute_risk_factors(record, attributions)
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
    batch_attribs = _compute_batch_attributions(df, state.pipeline)
    threshold = float(state.metadata["optimal_threshold"])

    predictions: list[PredictionResponse] = []
    preds: list[int] = []
    tier_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    per_item_latency = round(((time.perf_counter() - t0) * 1000.0) / max(len(records), 1), 3)

    for record, prob, attribs in zip(records, probs, batch_attribs, strict=False):
        pred = int(prob >= threshold)
        tier = _assign_risk_tier(prob, threshold)
        tier_counts[tier] += 1
        preds.append(pred)
        predictions.append(
            PredictionResponse(
                churn_probability=round(prob, 4),
                churn_prediction=pred,
                risk_tier=tier,  # type: ignore[arg-type]
                top_risk_factors=_compute_risk_factors(record, attribs),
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

"""FastAPI endpoint and strict Pydantic v2 validation tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app


def test_health_and_model_info_endpoints() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["model_loaded"] is True
        assert "X-Process-Time-Ms" in health.headers

        info = client.get("/model-info")
        assert info.status_code == 200
        i_data = info.json()
        assert i_data["champion_metrics"]["roc_auc"] >= 0.80
        assert len(i_data["top_feature_importances"]) > 0


def test_predict_single_and_batch_and_logging(tmp_path: Path, monkeypatch) -> None:
    log_file = tmp_path / "inference_log.jsonl"
    monkeypatch.setenv("INFERENCE_LOG_PATH", str(log_file))

    high_risk_customer = {
        "tenure_months": 2,
        "monthly_charges": 135.0,
        "support_tickets_30d": 6,
        "login_days_30d": 2,
        "usage_trend_ratio": 0.45,
        "contract_type": "month-to-month",
        "payment_method": "electronic_check",
        "plan_tier": "growth",
    }
    low_risk_customer = {
        "tenure_months": 48,
        "monthly_charges": 65.0,
        "support_tickets_30d": 0,
        "login_days_30d": 24,
        "usage_trend_ratio": 1.15,
        "contract_type": "two-year",
        "payment_method": "credit_card",
        "plan_tier": "enterprise",
    }

    with TestClient(app) as client:
        resp_high = client.post("/predict", json=high_risk_customer)
        assert resp_high.status_code == 200
        d_high = resp_high.json()
        assert 0.0 <= d_high["churn_probability"] <= 1.0
        assert d_high["risk_tier"] in ("MEDIUM", "HIGH")
        assert d_high["churn_prediction"] == 1
        assert len(d_high["top_risk_factors"]) >= 1

        batch_resp = client.post(
            "/predict/batch",
            json={"records": [high_risk_customer, low_risk_customer]},
        )
        assert batch_resp.status_code == 200
        b_data = batch_resp.json()
        assert b_data["summary"]["total_records"] == 2
        assert len(b_data["predictions"]) == 2
        assert b_data["predictions"][0]["churn_probability"] > b_data["predictions"][1]["churn_probability"]

    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3


def test_invalid_payload_returns_422() -> None:
    with TestClient(app) as client:
        # Out-of-range tenure and invalid contract_type
        bad_payload = {
            "tenure_months": -5,
            "monthly_charges": 90.0,
            "contract_type": "weekly-invalid",
        }
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422

        # Unknown extra field rejected by extra="forbid"
        extra_payload = {"tenure_months": 12, "unexpected_field": 123}
        resp_extra = client.post("/predict", json=extra_payload)
        assert resp_extra.status_code == 422

# ChurnGuard ML (`ml-churn-serving-api`)

[![CI](https://github.com/yashsudheerdixit/ml-churn-serving-api/actions/workflows/ci.yml/badge.svg)](https://github.com/yashsudheerdixit/ml-churn-serving-api/actions/workflows/ci.yml)
[![Live Dashboard](https://img.shields.io/badge/Live_Demo-GitHub_Pages-2dd4bf?style=flat)](https://yashsudheerdixit.github.io/ml-churn-serving-api/)

**Live Interactive Simulator & Drift Dashboard:** https://yashsudheerdixit.github.io/ml-churn-serving-api/

Production-grade **Machine Learning Engineering** repository implementing deterministic synthetic tabular dataset generation, leakage-free scikit-learn feature engineering, multi-model **MLflow** experiment tracking & registry promotion, **FastAPI + Docker** real-time/batch inference with strict Pydantic v2 validation, **automated statistical drift monitoring**, and an **interactive web UI** (`/ui` locally, GitHub Pages live).

---

## MLOps Lifecycle Architecture

```mermaid
flowchart LR
    A["Synthetic Data Generator<br/>train (10k) / holdout (2.5k)<br/>normal (1k) / drifted (1k)"] --> B["Shared Sklearn Pipeline<br/>DomainFeatureEngineer + ColumnTransformer"]
    B --> C["5-Fold Stratified CV<br/>LogReg vs RandomForest vs XGBoost"]
    C --> D["Threshold Tuning (F1)<br/>& MLflow Tracking/Registry"]
    D --> E["Champion Artifacts<br/>champion_model.joblib + model_metadata.json"]
    E --> F["FastAPI Service + Docker<br/>/health, /model-info, /predict, /predict/batch"]
    F --> G["Inference Log<br/>artifacts/inference_log.jsonl"]
    E --> H["Statistical Drift Monitor<br/>PSI, 2-Sample KS, Chi2/TVD, Missingness"]
    A --> H
    H --> I["Reports & Dashboard<br/>drift_report.json, drift_incident_report.md, docs/"]
```

---

## Model Comparison Leaderboard (Holdout Set: 2,500 Customers)

Trained via `python -m src.training.train` using 5-fold stratified CV + `CalibratedClassifierCV` (sigmoid calibration) + out-of-fold F1 threshold tuning on `train.csv` (`10,000` rows, `19.8%` churn). The champion is selected strictly on **cross-validation metrics** (zero holdout selection leakage) and evaluated once on `holdout_test.csv` (`2,500` rows, `20.5%` churn):

| Model | Optimal Threshold | Holdout ROC-AUC | Holdout PR-AUC | F1 | Brier Score | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **xgboost** | 0.20 | **0.8321** | **0.6098** | **0.5536** | **0.1181** | Promoted Champion (`v1.3`) |
| **random_forest** | 0.24 | 0.8267 | 0.6031 | 0.5506 | 0.1189 | Challenger |
| **logistic_regression** | 0.28 | 0.8149 | 0.5763 | 0.5309 | 0.1231 | Baseline |

---

## Automated Drift Monitoring Preview

Output from `python -m src.monitoring.drift_monitor` comparing incoming production batches against training reference statistics (`artifacts/model_metadata.json` & `artifacts/reference_sample.csv`):

| Batch | Rows | Overall Status | Prediction PSI | Cur Mean Churn Prob | Critical Checks | Warning Checks |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `production_batch_normal` | 1,000 | **HEALTHY** | 0.0102 | 0.1931 | 0 | 0 |
| `production_batch_drifted` | 1,000 | **CRITICAL_DRIFT** | 3.1238 | 0.6789 | 9 | 0 |

Key triggers observed on `production_batch_drifted`:
- `monthly_charges`: PSI `3.3397`, mean shifted `$78.87 -> $130.77`, missing rate `0.032 -> 0.117` (`CRITICAL`)
- `support_tickets_30d`: PSI `2.4641`, mean shifted `1.26 -> 4.15`, missing rate `0.028 -> 0.127` (`CRITICAL`)
- `contract_type`: TVD `0.2528` (`chi2 = 225.94`, `p < 0.001`), missing rate `0.030 -> 0.118` (`CRITICAL`)

Note on production portability & explanations:
- `/predict` computes native **XGBoost TreeSHAP** (`pred_contribs=True`) per-customer feature attributions in `< 1ms` rather than hardcoded rules.
- Sample CSVs and `champion_model.joblib` are tracked in Git so Docker builds run immediately without external storage; in production, artifacts and datasets move to S3/DVC/MLflow Artifact Store.

Full incident report: [`reports/drift_incident_report.md`](reports/drift_incident_report.md)

---

## Project Structure

```text
ml-churn-serving-api/
├── artifacts/                    # Champion joblib pipeline, model_metadata.json, reference_sample.csv
├── data/raw/                     # Generated train, holdout_test, normal, and drifted CSVs
├── docs/                         # Static GitHub Pages MLOps & drift observability dashboard
├── reports/                      # drift_report.json & drift_incident_report.md
├── src/
│   ├── data/generate_data.py     # Deterministic synthetic churn generator with drift simulation
│   ├── features/engineering.py   # DomainFeatureEngineer + ColumnTransformer preprocessing
│   ├── training/train.py         # 3-model CV trainer, MLflow tracking & champion promotion
│   ├── api/                      # FastAPI service (/health, /model-info, /predict, /predict/batch)
│   └── monitoring/drift_monitor.py # PSI, 2-sample KS, Chi-Square/TVD & missing-rate detector
├── tests/                        # Pytest suite (leakage/serialization, API, drift assertions)
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## Quickstart

### 1. Install, Generate Data, Train & Monitor

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
python -m src.data.generate_data
python -m src.training.train
python -m src.monitoring.drift_monitor
```

### 2. Serve the FastAPI Inference API (Local or Docker)

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
# or via Docker Compose:
docker compose up --build
```

Sample `curl` requests:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 3,
    "monthly_charges": 135.0,
    "support_tickets_30d": 5,
    "login_days_30d": 3,
    "usage_trend_ratio": 0.48,
    "contract_type": "month-to-month",
    "payment_method": "electronic_check",
    "plan_tier": "growth"
  }'

curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"records": [{"tenure_months": 48, "monthly_charges": 65.0, "support_tickets_30d": 0, "login_days_30d": 24, "usage_trend_ratio": 1.15, "contract_type": "two-year", "payment_method": "credit_card", "plan_tier": "enterprise"}]}'
```

### 3. Lint, Test & View Dashboard

```bash
ruff check src tests
pytest tests/ -v
python -m http.server 8080 -d docs
```

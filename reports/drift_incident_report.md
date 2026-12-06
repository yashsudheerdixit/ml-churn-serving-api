# ML Churn Model — Automated Data & Prediction Drift Report

- **Generated (UTC):** `2026-12-06T23:01:04.646660+00:00`
- **Model:** `xgboost` (`v1.2`)

## 1. Batch Health Summary

| Batch | Rows | Overall Status | Prediction PSI | Cur Mean Churn Prob | Critical Checks | Warning Checks |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `production_batch_normal` | 1000 | **HEALTHY** | 0.0070 | 0.3695 | 0 | 0 |
| `production_batch_drifted` | 1000 | **CRITICAL_DRIFT** | 2.6750 | 0.8198 | 9 | 0 |

## 2. Feature Diagnostics — `production_batch_normal` (`HEALTHY`)

### Numeric Features (PSI & 2-Sample KS)

| Feature | Status | PSI | KS Stat | KS p-value | Cur Mean | Ref Mean | Missing Rate (Cur / Ref) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tenure_months` | PASS | 0.0145 | 0.0216 | 0.8954 | 23.35 | 23.09 | 0.040 / 0.030 |
| `monthly_charges` | PASS | 0.0070 | 0.0388 | 0.2399 | 77.80 | 78.87 | 0.027 / 0.032 |
| `support_tickets_30d` | PASS | 0.0044 | 0.0305 | 0.5278 | 1.30 | 1.26 | 0.035 / 0.028 |
| `login_days_30d` | PASS | 0.0184 | 0.0220 | 0.8834 | 15.89 | 15.91 | 0.033 / 0.030 |
| `usage_trend_ratio` | PASS | 0.0023 | 0.0319 | 0.4684 | 1.02 | 1.02 | 0.032 / 0.030 |

### Categorical Features (Total Variation Distance & Chi-Square)

| Feature | Status | TVD | Chi2 Stat | Chi2 p-value | Missing Rate (Cur / Ref) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `contract_type` | PASS | 0.0198 | 2.20 | 0.3321 | 0.025 / 0.030 |
| `payment_method` | PASS | 0.0217 | 3.03 | 0.3873 | 0.043 / 0.026 |
| `plan_tier` | PASS | 0.0231 | 3.34 | 0.1878 | 0.033 / 0.029 |

## 2. Feature Diagnostics — `production_batch_drifted` (`CRITICAL_DRIFT`)

### Numeric Features (PSI & 2-Sample KS)

| Feature | Status | PSI | KS Stat | KS p-value | Cur Mean | Ref Mean | Missing Rate (Cur / Ref) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tenure_months` | CRITICAL | 0.9192 | 0.3976 | 0 | 11.36 | 23.09 | 0.116 / 0.030 |
| `monthly_charges` | CRITICAL | 3.3397 | 0.4428 | 0 | 130.77 | 78.87 | 0.117 / 0.032 |
| `support_tickets_30d` | CRITICAL | 2.4641 | 0.6630 | 0 | 4.15 | 1.26 | 0.127 / 0.028 |
| `login_days_30d` | CRITICAL | 0.9800 | 0.3983 | 0 | 9.70 | 15.91 | 0.103 / 0.030 |
| `usage_trend_ratio` | CRITICAL | 0.9979 | 0.3822 | 0 | 0.75 | 1.02 | 0.104 / 0.030 |

### Categorical Features (Total Variation Distance & Chi-Square)

| Feature | Status | TVD | Chi2 Stat | Chi2 p-value | Missing Rate (Cur / Ref) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `contract_type` | CRITICAL | 0.2528 | 225.94 | 0 | 0.118 / 0.030 |
| `payment_method` | CRITICAL | 0.1812 | 147.49 | 0 | 0.131 / 0.026 |
| `plan_tier` | CRITICAL | 0.1569 | 123.96 | 0 | 0.119 / 0.029 |

## 3. Operational Recommendations

- **Action Required (`CRITICAL_DRIFT` detected):**
  1. Audit upstream billing/CRM ETL pipelines for null-rate spikes (`missing_rate >= 0.10`).
  2. Trigger automated model retraining workflow on a recent labeled window covering the shifted `month-to-month` and high-charge cohort.
  3. Temporarily monitor business precision/recall on shadow predictions before promoting the retrained candidate.

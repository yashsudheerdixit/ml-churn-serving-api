"""Automated statistical data and prediction drift monitor (PSI, KS, Chi-Square, TVD, missingness)."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chisquare, ks_2samp

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    DOCS_DATA_DIR,
    NUMERIC_FEATURES,
    RAW_DATA_DIR,
    RAW_FEATURE_COLUMNS,
    REPORTS_DIR,
)

PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
KS_ALPHA = 0.01
MISSING_WARNING_DELTA = 0.03
MISSING_CRITICAL_DELTA = 0.06
TVD_WARNING_THRESHOLD = 0.08
TVD_CRITICAL_THRESHOLD = 0.18


def compute_psi(
    expected_probs: np.ndarray,
    actual_counts: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index between expected reference probabilities and actual bin counts."""
    exp_p = np.asarray(expected_probs, dtype=float)
    exp_p = np.clip(exp_p, eps, None)
    exp_p = exp_p / exp_p.sum()

    act_c = np.asarray(actual_counts, dtype=float)
    act_p = (act_c + eps) / (act_c.sum() + eps * len(act_c))

    psi_val = float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))
    return round(max(0.0, psi_val), 4)


def _restore_bin_edges(json_edges: list[float | None]) -> np.ndarray:
    edges = [
        -np.inf if (idx == 0 and val is None) else (np.inf if val is None else float(val))
        for idx, val in enumerate(json_edges)
    ]
    return np.asarray(edges, dtype=float)


def _psi_status(psi: float) -> str:
    if psi > PSI_CRITICAL_THRESHOLD:
        return "CRITICAL"
    if psi >= PSI_WARNING_THRESHOLD:
        return "WARNING"
    return "PASS"


def _missing_status(delta: float, cur_rate: float) -> str:
    if delta >= MISSING_CRITICAL_DELTA or cur_rate >= 0.10:
        return "CRITICAL"
    if delta >= MISSING_WARNING_DELTA:
        return "WARNING"
    return "PASS"


def evaluate_batch_drift(
    batch_name: str,
    batch_df: pd.DataFrame,
    metadata: dict[str, Any],
    pipeline: Any,
    reference_sample_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run PSI, 2-sample KS, Chi-Square/TVD, and missingness checks on a production batch."""
    ref_stats = metadata["reference_stats"]
    cur_features = batch_df[RAW_FEATURE_COLUMNS].copy()
    cur_probs = pipeline.predict_proba(cur_features)[:, 1]

    numeric_report: dict[str, Any] = {}
    categorical_report: dict[str, Any] = {}
    status_counts = {"PASS": 0, "WARNING": 0, "CRITICAL": 0}

    for col in NUMERIC_FEATURES:
        col_ref = ref_stats["numeric"][col]
        series = pd.to_numeric(cur_features[col], errors="coerce")
        cur_missing = float(series.isna().mean())
        ref_missing = float(col_ref["missing_rate"])
        missing_delta = round(cur_missing - ref_missing, 4)

        valid = series.dropna().to_numpy(dtype=float)
        edges = _restore_bin_edges(col_ref["bin_edges"])
        counts, _ = np.histogram(valid, bins=edges)
        psi = compute_psi(np.asarray(col_ref["bin_probs"]), counts)

        ks_stat = 0.0
        ks_pvalue = 1.0
        if reference_sample_df is not None and col in reference_sample_df.columns and len(valid) > 0:
            ref_valid = pd.to_numeric(reference_sample_df[col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(ref_valid) > 0:
                ks_res = ks_2samp(ref_valid, valid)
                ks_stat = round(float(ks_res.statistic), 4)
                ks_pvalue = round(float(ks_res.pvalue), 6)

        psi_st = _psi_status(psi)
        miss_st = _missing_status(missing_delta, cur_missing)
        ks_st = "WARNING" if ks_pvalue < KS_ALPHA and psi >= 0.05 else "PASS"

        # Aggregate feature status conservatively
        if "CRITICAL" in (psi_st, miss_st):
            feat_status = "CRITICAL"
        elif "WARNING" in (psi_st, miss_st, ks_st):
            feat_status = "WARNING"
        else:
            feat_status = "PASS"

        status_counts[feat_status] += 1
        numeric_report[col] = {
            "status": feat_status,
            "psi": psi,
            "psi_status": psi_st,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_pvalue,
            "cur_mean": round(float(valid.mean()), 4) if len(valid) else 0.0,
            "ref_mean": col_ref["mean"],
            "cur_missing_rate": round(cur_missing, 4),
            "ref_missing_rate": ref_missing,
            "missing_delta": missing_delta,
            "missing_status": miss_st,
        }

    for col in CATEGORICAL_FEATURES:
        col_ref = ref_stats["categorical"][col]
        ref_probs_map: dict[str, float] = col_ref["category_probs"]
        series = cur_features[col].astype("object")
        cur_missing = float(series.isna().mean())
        ref_missing = float(col_ref["missing_rate"])
        missing_delta = round(cur_missing - ref_missing, 4)

        non_null = series.dropna().astype(str)
        cur_counts_map = non_null.value_counts().to_dict()
        total_non_null = max(len(non_null), 1)
        all_cats = sorted(set(ref_probs_map.keys()) | set(cur_counts_map.keys()))

        ref_vec = np.asarray([ref_probs_map.get(c, 1e-6) for c in all_cats], dtype=float)
        ref_vec = ref_vec / ref_vec.sum()
        cur_counts_vec = np.asarray([cur_counts_map.get(c, 0) for c in all_cats], dtype=float)
        cur_probs_vec = cur_counts_vec / total_non_null

        tvd = round(float(0.5 * np.sum(np.abs(cur_probs_vec - ref_vec))), 4)
        exp_counts_vec = np.maximum(ref_vec * total_non_null, 1e-6)
        # Scale expected sum to match observed sum exactly for scipy chisquare tolerance
        exp_counts_vec = exp_counts_vec * (cur_counts_vec.sum() / max(exp_counts_vec.sum(), 1e-6))
        chi2_res = chisquare(f_obs=cur_counts_vec, f_exp=exp_counts_vec)
        chi2_stat = round(float(chi2_res.statistic), 4)
        chi2_pvalue = round(float(chi2_res.pvalue), 6)

        miss_st = _missing_status(missing_delta, cur_missing)
        if tvd > TVD_CRITICAL_THRESHOLD and chi2_pvalue < 0.001:
            cat_shift_st = "CRITICAL"
        elif tvd >= TVD_WARNING_THRESHOLD and chi2_pvalue < 0.01:
            cat_shift_st = "WARNING"
        else:
            cat_shift_st = "PASS"

        feat_status = (
            "CRITICAL"
            if "CRITICAL" in (cat_shift_st, miss_st)
            else ("WARNING" if "WARNING" in (cat_shift_st, miss_st) else "PASS")
        )
        status_counts[feat_status] += 1

        categorical_report[col] = {
            "status": feat_status,
            "tvd": tvd,
            "chi2_statistic": chi2_stat,
            "chi2_pvalue": chi2_pvalue,
            "cur_category_probs": {c: round(float(p), 4) for c, p in zip(all_cats, cur_probs_vec, strict=False)},
            "ref_category_probs": {c: round(float(p), 4) for c, p in zip(all_cats, ref_vec, strict=False)},
            "cur_missing_rate": round(cur_missing, 4),
            "ref_missing_rate": ref_missing,
            "missing_delta": missing_delta,
            "missing_status": miss_st,
        }

    # Prediction probability drift
    pred_ref = ref_stats["prediction_probability"]
    pred_edges = np.asarray(pred_ref["bin_edges"], dtype=float)
    pred_counts, _ = np.histogram(np.clip(cur_probs, 0.0, 1.0), bins=pred_edges)
    pred_psi = compute_psi(np.asarray(pred_ref["bin_probs"]), pred_counts)
    pred_psi_st = _psi_status(pred_psi)

    pred_ks_stat = 0.0
    pred_ks_pvalue = 1.0
    if reference_sample_df is not None and "predicted_prob" in reference_sample_df.columns:
        ref_probs_arr = reference_sample_df["predicted_prob"].to_numpy(dtype=float)
        ks_pred = ks_2samp(ref_probs_arr, cur_probs)
        pred_ks_stat = round(float(ks_pred.statistic), 4)
        pred_ks_pvalue = round(float(ks_pred.pvalue), 6)

    status_counts[pred_psi_st] += 1

    if status_counts["CRITICAL"] > 0:
        overall_status = "CRITICAL_DRIFT"
    elif status_counts["WARNING"] > 0:
        overall_status = "WARNING"
    else:
        overall_status = "HEALTHY"

    return {
        "batch_name": batch_name,
        "n_rows": int(len(batch_df)),
        "overall_status": overall_status,
        "status_counts": status_counts,
        "prediction_drift": {
            "status": pred_psi_st,
            "psi": pred_psi,
            "ks_statistic": pred_ks_stat,
            "ks_pvalue": pred_ks_pvalue,
            "cur_mean_prob": round(float(cur_probs.mean()), 4),
            "ref_mean_prob": pred_ref["mean"],
            "cur_predicted_churn_rate": round(
                float((cur_probs >= float(metadata["optimal_threshold"])).mean()), 4
            ),
        },
        "numeric_features": numeric_report,
        "categorical_features": categorical_report,
    }


def render_incident_markdown(report: dict[str, Any]) -> str:
    """Render human-readable drift incident report Markdown."""
    lines = [
        "# ML Churn Model — Automated Data & Prediction Drift Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at']}`",
        f"- **Model:** `{report['model_name']}` (`{report['model_version']}`)",
        "",
        "## 1. Batch Health Summary",
        "",
        "| Batch | Rows | Overall Status | Prediction PSI | Cur Mean Churn Prob | Critical Checks | Warning Checks |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: |",
    ]

    for b in report["batches"]:
        pd_info = b["prediction_drift"]
        sc = b["status_counts"]
        lines.append(
            f"| `{b['batch_name']}` | {b['n_rows']} | **{b['overall_status']}** | "
            f"{pd_info['psi']:.4f} | {pd_info['cur_mean_prob']:.4f} | {sc['CRITICAL']} | {sc['WARNING']} |"
        )

    for b in report["batches"]:
        lines.extend(
            [
                "",
                f"## 2. Feature Diagnostics — `{b['batch_name']}` (`{b['overall_status']}`)",
                "",
                "### Numeric Features (PSI & 2-Sample KS)",
                "",
                "| Feature | Status | PSI | KS Stat | KS p-value | Cur Mean | Ref Mean | Missing Rate (Cur / Ref) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for feat, vals in b["numeric_features"].items():
            lines.append(
                f"| `{feat}` | {vals['status']} | {vals['psi']:.4f} | {vals['ks_statistic']:.4f} | "
                f"{vals['ks_pvalue']:.4g} | {vals['cur_mean']:.2f} | {vals['ref_mean']:.2f} | "
                f"{vals['cur_missing_rate']:.3f} / {vals['ref_missing_rate']:.3f} |"
            )

        lines.extend(
            [
                "",
                "### Categorical Features (Total Variation Distance & Chi-Square)",
                "",
                "| Feature | Status | TVD | Chi2 Stat | Chi2 p-value | Missing Rate (Cur / Ref) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for feat, vals in b["categorical_features"].items():
            lines.append(
                f"| `{feat}` | {vals['status']} | {vals['tvd']:.4f} | {vals['chi2_statistic']:.2f} | "
                f"{vals['chi2_pvalue']:.4g} | {vals['cur_missing_rate']:.3f} / {vals['ref_missing_rate']:.3f} |"
            )

    drifted = [b for b in report["batches"] if b["overall_status"] == "CRITICAL_DRIFT"]
    lines.extend(["", "## 3. Operational Recommendations", ""])
    if drifted:
        lines.extend(
            [
                "- **Action Required (`CRITICAL_DRIFT` detected):**",
                "  1. Audit upstream billing/CRM ETL pipelines for null-rate spikes (`missing_rate >= 0.10`).",
                "  2. Trigger automated model retraining workflow on a recent labeled window covering the shifted `month-to-month` and high-charge cohort.",
                "  3. Temporarily monitor business precision/recall on shadow predictions before promoting the retrained candidate.",
            ]
        )
    else:
        lines.append("- All monitored batches are within healthy PSI/KS/missingness tolerances; continue scheduled monitoring.")
    lines.append("")
    return "\n".join(lines)


def build_dashboard_metrics(
    metadata: dict[str, Any],
    drift_report: dict[str, Any],
) -> dict[str, Any]:
    """Export combined ML training + drift comparison JSON for the static docs/ dashboard."""
    return {
        "project_title": "ChurnGuard ML",
        "repo_name": "ml-churn-serving-api",
        "generated_at": drift_report["generated_at"],
        "champion": {
            "model_name": metadata["model_name"],
            "model_version": metadata["model_version"],
            "optimal_threshold": metadata["optimal_threshold"],
            "train_rows": metadata["train_rows"],
            "holdout_rows": metadata["holdout_rows"],
            "metrics": metadata["champion_metrics"],
            "top_feature_importances": metadata["top_feature_importances"],
        },
        "leaderboard": [
            {
                "model_name": row["model_name"],
                "optimal_threshold": row["optimal_threshold"],
                "cv_metrics": row["cv_metrics"],
                "holdout_metrics": row["holdout_metrics"],
                "roc_curve": row["roc_curve"],
                "pr_curve": row["pr_curve"],
            }
            for row in metadata["leaderboard"]
        ],
        "drift_batches": drift_report["batches"],
    }


def run_monitoring(
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
    docs_data_dir: Path | None = None,
) -> dict[str, Any]:
    """Run drift monitor over normal and drifted production batches and write reports."""
    raw_dir = data_dir or RAW_DATA_DIR
    art_dir = artifacts_dir or ARTIFACTS_DIR
    rep_dir = reports_dir or REPORTS_DIR
    doc_dir = docs_data_dir or DOCS_DATA_DIR

    metadata = json.loads((art_dir / "model_metadata.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(art_dir / "champion_model.joblib")
    ref_sample_path = art_dir / "reference_sample.csv"
    ref_sample = pd.read_csv(ref_sample_path) if ref_sample_path.exists() else None

    batches_to_check = [
        ("production_batch_normal", raw_dir / "production_batch_normal.csv"),
        ("production_batch_drifted", raw_dir / "production_batch_drifted.csv"),
    ]

    batch_reports: list[dict[str, Any]] = []
    for batch_name, csv_path in batches_to_check:
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            batch_reports.append(
                evaluate_batch_drift(
                    batch_name=batch_name,
                    batch_df=df,
                    metadata=metadata,
                    pipeline=pipeline,
                    reference_sample_df=ref_sample,
                )
            )

    full_report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
        "batches": batch_reports,
    }

    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "drift_report.json").write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )
    (rep_dir / "drift_incident_report.md").write_text(
        render_incident_markdown(full_report), encoding="utf-8"
    )

    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / "ml_metrics.json").write_text(
        json.dumps(build_dashboard_metrics(metadata, full_report), indent=2),
        encoding="utf-8",
    )
    return full_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run automated data & prediction drift monitor.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_monitoring(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
    )
    for b in report["batches"]:
        print(
            f"[drift] {b['batch_name']:26s} | status={b['overall_status']:14s} | "
            f"pred_PSI={b['prediction_drift']['psi']:.4f} | "
            f"crit={b['status_counts']['CRITICAL']} warn={b['status_counts']['WARNING']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

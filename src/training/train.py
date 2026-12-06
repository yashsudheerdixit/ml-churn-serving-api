"""Multi-model training pipeline with MLflow tracking, threshold tuning, and champion promotion."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_DATA_DIR,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    get_mlflow_tracking_uri,
    get_model_artifact_path,
    get_model_metadata_path,
)
from src.features.engineering import ENGINEERED_FEATURES, build_preprocessor


def _tune_threshold_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tune classification threshold on out-of-fold probabilities to maximize F1."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.80, 61):
        preds = (y_prob >= thresh).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 3)


def _compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    preds = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _sample_curve_points(x_arr: np.ndarray, y_arr: np.ndarray, n_points: int = 25) -> list[dict[str, float]]:
    if len(x_arr) == 0:
        return []
    indices = np.unique(np.linspace(0, len(x_arr) - 1, min(n_points, len(x_arr)), dtype=int))
    return [{"x": round(float(x_arr[i]), 4), "y": round(float(y_arr[i]), 4)} for i in indices]


def _estimator_importance_vector(estimator: Any, n_features: int) -> np.ndarray:
    if hasattr(estimator, "calibrated_classifiers_"):
        vecs = [
            _estimator_importance_vector(cal.estimator, n_features)
            for cal in estimator.calibrated_classifiers_
        ]
        return np.mean(vecs, axis=0)
    if hasattr(estimator, "feature_importances_"):
        return np.asarray(estimator.feature_importances_, dtype=float)
    if hasattr(estimator, "coef_"):
        return np.abs(np.asarray(estimator.coef_, dtype=float).ravel())
    return np.zeros(n_features, dtype=float)


def _extract_feature_importances(pipeline: Pipeline, top_n: int = 12) -> list[dict[str, Any]]:
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    col_transformer = pre.named_steps["columns"]

    feature_names: list[str] = []
    for name, trans, cols in col_transformer.transformers_:
        if name == "num":
            feature_names.extend(list(cols))
        elif name == "cat":
            encoder = trans.named_steps["encoder"]
            feature_names.extend(encoder.get_feature_names_out(cols).tolist())

    raw_imp = _estimator_importance_vector(clf, len(feature_names))
    total = float(raw_imp.sum()) or 1.0
    norm_imp = raw_imp / total
    pairs = sorted(
        zip(feature_names, norm_imp, strict=False),
        key=lambda item: -item[1],
    )[:top_n]
    return [{"feature": name, "importance": round(float(val), 4)} for name, val in pairs]


def _build_reference_stats(
    X_train: pd.DataFrame,
    train_probs: np.ndarray,
) -> dict[str, Any]:
    """Compute reference bin edges, distributions, and missingness rates for drift monitoring."""
    numeric_stats: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(X_train[col], errors="coerce")
        valid = series.dropna().to_numpy(dtype=float)
        # Use quantile bin edges (deciles) for stable PSI binning
        quantiles = np.linspace(0.0, 1.0, 11)
        raw_edges = np.quantile(valid, quantiles)
        # Ensure strictly increasing edges
        edges = np.unique(raw_edges)
        if len(edges) < 3:
            edges = np.linspace(float(valid.min()), float(valid.max()) + 1e-6, 6)
        edges[0] = -np.inf
        edges[-1] = np.inf
        counts, _ = np.histogram(valid, bins=edges)
        probs = (counts + 1e-6) / (counts.sum() + 1e-6 * len(counts))

        # Store finite JSON-safe edges (-inf/+inf represented via strings or sentinel floats)
        json_edges = [
            None if np.isneginf(e) or np.isposinf(e) else round(float(e), 4)
            for e in edges
        ]
        numeric_stats[col] = {
            "mean": round(float(valid.mean()), 4),
            "std": round(float(valid.std()), 4),
            "median": round(float(np.median(valid)), 4),
            "missing_rate": round(float(series.isna().mean()), 4),
            "bin_edges": json_edges,
            "bin_probs": [round(float(p), 6) for p in probs],
        }

    categorical_stats: dict[str, Any] = {}
    for col in CATEGORICAL_FEATURES:
        series = X_train[col].astype("object")
        missing_rate = float(series.isna().mean())
        counts = series.dropna().value_counts(normalize=True)
        categorical_stats[col] = {
            "missing_rate": round(missing_rate, 4),
            "category_probs": {str(k): round(float(v), 6) for k, v in counts.items()},
        }

    prob_edges = np.linspace(0.0, 1.0, 11)
    prob_counts, _ = np.histogram(np.clip(train_probs, 0.0, 1.0), bins=prob_edges)
    prob_dist = (prob_counts + 1e-6) / (prob_counts.sum() + 1e-6 * len(prob_counts))

    return {
        "n_rows": int(len(X_train)),
        "numeric": numeric_stats,
        "categorical": categorical_stats,
        "prediction_probability": {
            "mean": round(float(train_probs.mean()), 4),
            "std": round(float(train_probs.std()), 4),
            "bin_edges": [round(float(e), 4) for e in prob_edges],
            "bin_probs": [round(float(p), 6) for p in prob_dist],
        },
    }


def train_and_promote(
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Train 3 models with CV, log to MLflow, promote champion, and export metadata."""
    raw_dir = data_dir or RAW_DATA_DIR
    out_dir = artifacts_dir or ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(raw_dir / "train.csv")
    test_df = pd.read_csv(raw_dir / "holdout_test.csv")

    X_train = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    X_test = test_df[RAW_FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)

    candidates: list[tuple[str, Any, dict[str, Any]]] = [
        (
            "logistic_regression",
            CalibratedClassifierCV(
                estimator=LogisticRegression(
                    max_iter=1000,
                    C=0.5,
                    random_state=42,
                ),
                method="sigmoid",
                cv=3,
            ),
            {"model_family": "LogisticRegression", "C": 0.5, "calibration": "sigmoid_cv3"},
        ),
        (
            "random_forest",
            CalibratedClassifierCV(
                estimator=RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1,
                ),
                method="sigmoid",
                cv=3,
            ),
            {
                "model_family": "RandomForestClassifier",
                "n_estimators": 200,
                "max_depth": 10,
                "min_samples_leaf": 5,
                "calibration": "sigmoid_cv3",
            },
        ),
        (
            "xgboost",
            CalibratedClassifierCV(
                estimator=XGBClassifier(
                    n_estimators=220,
                    max_depth=4,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=4,
                ),
                method="sigmoid",
                cv=3,
            ),
            {
                "model_family": "XGBClassifier",
                "n_estimators": 220,
                "max_depth": 4,
                "learning_rate": 0.06,
                "calibration": "sigmoid_cv3",
            },
        ),
    ]

    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    experiment_name = "churn-prediction-benchmark"
    mlflow.set_experiment(experiment_name)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    leaderboard: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    oof_probs_by_model: dict[str, np.ndarray] = {}
    holdout_probs_by_model: dict[str, np.ndarray] = {}

    for model_name, estimator, params in candidates:
        pipe = Pipeline(
            steps=[
                ("pre", build_preprocessor()),
                ("clf", estimator),
            ]
        )

        with mlflow.start_run(run_name=model_name) as run:
            oof_probs = cross_val_predict(
                pipe,
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
            )[:, 1]
            opt_threshold = _tune_threshold_f1(y_train, oof_probs)
            cv_metrics = _compute_metrics(y_train, oof_probs, threshold=opt_threshold)

            pipe.fit(X_train, y_train)
            test_probs = pipe.predict_proba(X_test)[:, 1]
            test_metrics = _compute_metrics(y_test, test_probs, threshold=opt_threshold)

            mlflow.log_params(params)
            mlflow.log_param("optimal_threshold", opt_threshold)
            mlflow.log_metrics(
                {
                    "cv_roc_auc": cv_metrics["roc_auc"],
                    "cv_pr_auc": cv_metrics["pr_auc"],
                    "cv_f1": cv_metrics["f1"],
                    "holdout_roc_auc": test_metrics["roc_auc"],
                    "holdout_pr_auc": test_metrics["pr_auc"],
                    "holdout_f1": test_metrics["f1"],
                    "holdout_precision": test_metrics["precision"],
                    "holdout_recall": test_metrics["recall"],
                    "holdout_brier_score": test_metrics["brier_score"],
                }
            )
            mlflow.sklearn.log_model(
                pipe,
                artifact_path="model",
                input_example=X_train.head(3),
                pip_requirements=["scikit-learn", "xgboost", "pandas", "numpy", "joblib"],
            )

            fpr, tpr, _ = roc_curve(y_test, test_probs)
            prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_probs)

            fitted_pipelines[model_name] = pipe
            oof_probs_by_model[model_name] = oof_probs
            holdout_probs_by_model[model_name] = test_probs

            leaderboard.append(
                {
                    "model_name": model_name,
                    "mlflow_run_id": run.info.run_id,
                    "optimal_threshold": opt_threshold,
                    "cv_metrics": {k: v for k, v in cv_metrics.items() if k != "confusion_matrix"},
                    "holdout_metrics": test_metrics,
                    "roc_curve": _sample_curve_points(fpr, tpr),
                    "pr_curve": _sample_curve_points(rec_curve, prec_curve),
                    "top_feature_importances": _extract_feature_importances(pipe, top_n=12),
                }
            )

    # Select champion strictly via cross-validation metrics (zero holdout selection leakage)
    leaderboard.sort(
        key=lambda r: (r["cv_metrics"]["pr_auc"], r["cv_metrics"]["roc_auc"]),
        reverse=True,
    )
    champion = leaderboard[0]
    champ_name = champion["model_name"]
    champ_pipe = fitted_pipelines[champ_name]

    # Tag and register champion model in local MLflow Model Registry
    client = MlflowClient()
    client.set_tag(champion["mlflow_run_id"], "champion", "true")
    model_version = "1"
    try:
        reg = mlflow.register_model(
            model_uri=f"runs:/{champion['mlflow_run_id']}/model",
            name="churn-champion-classifier",
        )
        model_version = str(reg.version)
    except Exception:
        model_version = "1"

    model_path = get_model_artifact_path() if artifacts_dir is None else (out_dir / "champion_model.joblib")
    metadata_path = get_model_metadata_path() if artifacts_dir is None else (out_dir / "model_metadata.json")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champ_pipe, model_path)

    # Save deterministic reference sample + reference statistics for drift monitoring
    ref_sample = X_train.sample(n=min(2500, len(X_train)), random_state=42).copy()
    ref_sample["predicted_prob"] = np.round(
        champ_pipe.predict_proba(ref_sample[RAW_FEATURE_COLUMNS])[:, 1], 6
    )
    ref_sample.to_csv(out_dir / "reference_sample.csv", index=False)

    reference_stats = _build_reference_stats(
        X_train=X_train,
        train_probs=oof_probs_by_model[champ_name],
    )

    valid_categories = {
        col: sorted(X_train[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    metadata = {
        "model_name": champ_name,
        "model_version": f"v1.{model_version}",
        "mlflow_experiment": experiment_name,
        "mlflow_run_id": champion["mlflow_run_id"],
        "trained_at": datetime.now(UTC).isoformat(),
        "train_rows": int(len(X_train)),
        "holdout_rows": int(len(X_test)),
        "optimal_threshold": champion["optimal_threshold"],
        "champion_metrics": champion["holdout_metrics"],
        "top_feature_importances": champion["top_feature_importances"],
        "feature_schema": {
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "engineered_features": ENGINEERED_FEATURES,
            "valid_categories": valid_categories,
        },
        "leaderboard": leaderboard,
        "reference_stats": reference_stats,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train churn models, track in MLflow, and promote champion.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    meta = train_and_promote(data_dir=args.data_dir, artifacts_dir=args.artifacts_dir)
    print(
        f"Promoted champion: {meta['model_name']} ({meta['model_version']}) | "
        f"threshold={meta['optimal_threshold']}"
    )
    for row in meta["leaderboard"]:
        m = row["holdout_metrics"]
        print(
            f"  - {row['model_name']:20s} | ROC-AUC={m['roc_auc']:.4f} | "
            f"PR-AUC={m['pr_auc']:.4f} | F1={m['f1']:.4f} | Brier={m['brier_score']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

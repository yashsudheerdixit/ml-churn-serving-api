"""Deterministic synthetic telecom/SaaS churn dataset generator with drift simulation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_DATA_DIR, TARGET_COLUMN

CONTRACT_TYPES = ["month-to-month", "one-year", "two-year"]
PAYMENT_METHODS = ["credit_card", "bank_transfer", "electronic_check", "invoice"]
PLAN_TIERS = ["starter", "growth", "enterprise"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def generate_churn_frame(
    n_rows: int,
    seed: int,
    drifted: bool = False,
) -> pd.DataFrame:
    """Generate a synthetic customer churn dataset with non-linear signal and missingness."""
    rng = np.random.default_rng(seed)

    if not drifted:
        contract_probs = [0.52, 0.27, 0.21]
        payment_probs = [0.34, 0.24, 0.28, 0.14]
        plan_probs = [0.46, 0.37, 0.17]
        tenure_months = np.clip(rng.gamma(shape=2.1, scale=11.0, size=n_rows).round(), 1, 72)
        ticket_lam = 1.25
        charge_shift = 0.0
        login_mean = 16.0
        trend_mean = 1.02
        null_rate = 0.03
    else:
        # Deliberate covariate shift: more month-to-month, higher charges, ticket spike, lower engagement
        contract_probs = [0.76, 0.16, 0.08]
        payment_probs = [0.22, 0.18, 0.46, 0.14]
        plan_probs = [0.30, 0.42, 0.28]
        tenure_months = np.clip(rng.gamma(shape=1.4, scale=8.5, size=n_rows).round(), 1, 72)
        ticket_lam = 4.1
        charge_shift = 34.0
        login_mean = 9.5
        trend_mean = 0.74
        null_rate = 0.12

    contract_type = rng.choice(CONTRACT_TYPES, size=n_rows, p=contract_probs)
    payment_method = rng.choice(PAYMENT_METHODS, size=n_rows, p=payment_probs)
    plan_tier = rng.choice(PLAN_TIERS, size=n_rows, p=plan_probs)

    tier_base_charge = np.select(
        [plan_tier == "starter", plan_tier == "growth", plan_tier == "enterprise"],
        [39.0, 89.0, 165.0],
    )
    monthly_charges = np.clip(
        tier_base_charge + charge_shift + rng.normal(0.0, 14.0, size=n_rows),
        19.0,
        280.0,
    ).round(2)

    support_tickets_30d = np.clip(rng.poisson(lam=ticket_lam, size=n_rows), 0, 15).astype(int)
    login_days_30d = np.clip(rng.normal(loc=login_mean, scale=6.2, size=n_rows).round(), 0, 30).astype(int)
    usage_trend_ratio = np.clip(rng.normal(loc=trend_mean, scale=0.26, size=n_rows), 0.15, 2.40).round(3)

    # Non-linear churn log-odds calibrated to ~19-21% baseline churn rate
    charge_per_login = monthly_charges / (login_days_30d + 1.0)
    tickets_per_month = support_tickets_30d / np.maximum(tenure_months, 1.0)

    is_mtm = (contract_type == "month-to-month").astype(float)
    is_two_yr = (contract_type == "two-year").astype(float)
    is_echeck = (payment_method == "electronic_check").astype(float)
    is_enterprise = (plan_tier == "enterprise").astype(float)

    high_ticket_mtm = is_mtm * (support_tickets_30d >= 3).astype(float)
    low_engagement_drop = ((login_days_30d <= 6) & (usage_trend_ratio < 0.82)).astype(float)
    new_high_charge = ((tenure_months <= 6) & (monthly_charges > 95.0)).astype(float)
    loyal_enterprise = ((tenure_months >= 24) & (is_two_yr > 0.5)).astype(float)

    logit = (
        -2.20
        + 1.15 * is_mtm
        - 1.35 * is_two_yr
        + 0.45 * is_echeck
        - 0.35 * is_enterprise
        + 0.48 * np.maximum(0.0, support_tickets_30d - 1.5)
        + 1.45 * high_ticket_mtm
        + 1.65 * low_engagement_drop
        + 1.25 * new_high_charge
        - 1.10 * loyal_enterprise
        + 1.75 * np.maximum(0.0, 0.85 - usage_trend_ratio)
        + 0.045 * np.minimum(charge_per_login, 35.0)
        + 1.25 * np.minimum(tickets_per_month, 2.0)
        - 0.042 * tenure_months
        + 0.65 * (tenure_months <= 4).astype(float)
        + rng.normal(0.0, 0.25, size=n_rows)
    )
    churn_prob = _sigmoid(logit)
    churn = (rng.random(n_rows) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "tenure_months": tenure_months.astype(float),
            "monthly_charges": monthly_charges.astype(float),
            "support_tickets_30d": support_tickets_30d.astype(float),
            "login_days_30d": login_days_30d.astype(float),
            "usage_trend_ratio": usage_trend_ratio.astype(float),
            "contract_type": pd.Series(contract_type, dtype="object"),
            "payment_method": pd.Series(payment_method, dtype="object"),
            "plan_tier": pd.Series(plan_tier, dtype="object"),
            TARGET_COLUMN: churn,
        }
    )

    # Inject controlled missingness across feature columns (~3% normal, ~12% drifted)
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        mask = rng.random(n_rows) < null_rate
        df.loc[mask, col] = np.nan

    return df


def generate_all_datasets(output_dir: Path | None = None) -> dict[str, Path]:
    """Generate and persist train, holdout_test, normal batch, and drifted batch CSVs."""
    target_dir = output_dir or RAW_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("train.csv", 10_000, 42, False),
        ("holdout_test.csv", 2_500, 101, False),
        ("production_batch_normal.csv", 1_000, 202, False),
        ("production_batch_drifted.csv", 1_000, 303, True),
    ]
    paths: dict[str, Path] = {}
    for filename, n_rows, seed, drifted in specs:
        df = generate_churn_frame(n_rows=n_rows, seed=seed, drifted=drifted)
        out_path = target_dir / filename
        df.to_csv(out_path, index=False)
        paths[filename] = out_path
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic SaaS/telecom churn datasets.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    paths = generate_all_datasets(args.output_dir)
    for name, path in paths.items():
        df = pd.read_csv(path)
        churn_rate = df[TARGET_COLUMN].mean()
        null_pct = df.drop(columns=[TARGET_COLUMN]).isna().mean().mean() * 100
        print(
            f"[data] {name:28s} | rows={len(df):5d} | churn={churn_rate:.3f} | avg_null={null_pct:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

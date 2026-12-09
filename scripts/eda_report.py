#!/usr/bin/env python
"""
Phase 2 - Exploratory Data Analysis (EDA) report generator.

Reads the clean processed data (data/processed/train.csv) and produces a
Markdown EDA report in reports/eda/EDA_REPORT.md plus supporting statistics.

No models are trained. No feature selection. No synthetic data.

Usage:
    cd D:\credit-risk-agentic-banking
    python scripts\eda_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EDA_DIR = PROJECT_ROOT / "reports" / "eda"
TRAIN_CLEAN = PROCESSED_DIR / "train.csv"
FEATURE_LISTS = PROCESSED_DIR / "feature_lists.json"
TARGET_COL = "default payment next month"
ID_COL = "ID"

PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

NUMERIC_EDA = [
    "LIMIT_BAL", "AGE",
    *BILL_COLS, *PAY_AMT_COLS,
    "total_bill_amount", "total_payment_amount",
    "avg_credit_utilisation", "avg_payment_to_bill_ratio",
    "avg_repayment_delay", "max_repayment_delay",
    "n_delayed_months", "n_paid_duly_months", "n_revolving_months",
    "n_negative_bill_months", "total_negative_bill_amount",
] + [f"bill_change_{i-1}_to_{i}" for i in range(2, 7)]

CATEGORICAL_EDA = ["SEX", "EDUCATION", "MARRIAGE", *PAY_STATUS_COLS] + \
    [f"negative_bill_{i}" for i in range(1, 7)]

MONTH_LABELS = {
    "PAY_0": "Sep 2005", "PAY_2": "Aug 2005", "PAY_3": "Jul 2005",
    "PAY_4": "Jun 2005", "PAY_5": "May 2005", "PAY_6": "Apr 2005",
}


def iqr_outliers(series: pd.Series) -> dict[str, Any]:
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    below = int((series < lo).sum())
    above = int((series > hi).sum())
    return {"q1": round(float(q1), 2), "q3": round(float(q3), 2),
            "iqr": round(float(iqr), 2), "lower_fence": round(float(lo), 2),
            "upper_fence": round(float(hi), 2),
            "outliers_below": below, "outliers_above": above,
            "outlier_total": below + above}


def fmt_pct(x: float) -> str:
    return f"{x:.2f}%"


def main() -> int:
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TRAIN_CLEAN)
    print(f"[EDA] Loaded train: {df.shape[0]:,} rows x {df.shape[1]} columns")

    lines: list[str] = []
    lines.append("# Exploratory Data Analysis Report — Phase 2")
    lines.append("")
    lines.append(f"Source: `data/processed/train.csv` (70% stratified grouped partition)")
    lines.append(f"Rows: {len(df):,} | Features (excl. ID, target, group_hash): {df.shape[1] - 3}")
    lines.append("")
    lines.append("## 1. Target Distribution")
    lines.append("")
    vc = df[TARGET_COL].value_counts().sort_index()
    n_default = int(vc.get(1, 0))
    n_non_default = int(vc.get(0, 0))
    total = len(df)
    lines.append(f"- Non-default (0): {n_non_default:,} ({fmt_pct(100 * n_non_default / total)})")
    lines.append(f"- Default (1): {n_default:,} ({fmt_pct(100 * n_default / total)})")
    lines.append(f"- Imbalance ratio (non-default : default): {n_non_default / n_default:.2f} : 1")
    lines.append("")

    # ------------------------------------------------------------------ #
    # 2. Numerical feature distributions
    # ------------------------------------------------------------------ #
    lines.append("## 2. Numerical Feature Distributions")
    lines.append("")
    lines.append("| Feature | Min | Q1 | Median | Q3 | Max | Mean | Std | Missing | Outliers (IQR) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    num_stats: dict[str, dict] = {}
    for c in NUMERIC_EDA:
        if c not in df.columns:
            continue
        s = df[c]
        stats = {
            "min": float(s.min()), "q1": float(s.quantile(0.25)),
            "median": float(s.median()), "q3": float(s.quantile(0.75)),
            "max": float(s.max()), "mean": float(s.mean()), "std": float(s.std()),
            "missing": int(s.isna().sum()),
        }
        o = iqr_outliers(s)
        stats.update(o)
        num_stats[c] = stats
        lines.append(
            f"| {c} | {stats['min']:.2f} | {stats['q1']:.2f} | {stats['median']:.2f} | "
            f"{stats['q3']:.2f} | {stats['max']:.2f} | {stats['mean']:.2f} | "
            f"{stats['std']:.2f} | {stats['missing']} | "
            f"{o['outlier_total']} (below={o['outliers_below']}, above={o['outliers_above']}) |"
        )
    lines.append("")

    # ------------------------------------------------------------------ #
    # 3. Categorical feature distributions
    # ------------------------------------------------------------------ #
    lines.append("## 3. Categorical Feature Distributions")
    lines.append("")
    for c in CATEGORICAL_EDA:
        if c not in df.columns:
            continue
        vc = df[c].value_counts(dropna=False).sort_index()
        lines.append(f"### {c}")
        lines.append("")
        lines.append("| Value | Count | Share | Default rate |")
        lines.append("| --- | --- | --- | --- |")
        for val, count in vc.items():
            sub = df[df[c] == val]
            dr = 100 * sub[TARGET_COL].mean()
            lines.append(f"| {val} | {count:,} | {fmt_pct(100 * count / total)} | {fmt_pct(dr)} |")
        lines.append("")

    # ------------------------------------------------------------------ #
    # 4. Default rate by repayment status
    # ------------------------------------------------------------------ #
    lines.append("## 4. Default Rate by Repayment Status")
    lines.append("")
    lines.append("| Month | PAY value | Customers | Default rate |")
    lines.append("| --- | --- | --- | --- |")
    for col in PAY_STATUS_COLS:
        vc = df[col].value_counts().sort_index()
        for val, count in vc.items():
            dr = 100 * df[df[col] == val][TARGET_COL].mean()
            lines.append(f"| {MONTH_LABELS[col]} | {val} | {count:,} | {fmt_pct(dr)} |")
        lines.append("")

    # ------------------------------------------------------------------ #
    # 5. Default rate by credit limit
    # ------------------------------------------------------------------ #
    lines.append("## 5. Default Rate by Credit Limit (LIMIT_BAL)")
    lines.append("")
    limit_bins = [0, 50000, 100000, 150000, 200000, 250000, 300000, 400000, 500000, float("inf")]
    limit_labels = ["0–50k", "50k–100k", "100k–150k", "150k–200k", "200k–250k",
                    "250k–300k", "300k–400k", "400k–500k", "500k+"]
    df_lim = df.copy()
    df_lim["limit_bin"] = pd.cut(df_lim["LIMIT_BAL"], bins=limit_bins, labels=limit_labels)
    lines.append("| Limit band (NT$) | Customers | Default rate |")
    lines.append("| --- | --- | --- |")
    for label in limit_labels:
        sub = df_lim[df_lim["limit_bin"] == label]
        if len(sub) == 0:
            continue
        dr = 100 * sub[TARGET_COL].mean()
        lines.append(f"| {label} | {len(sub):,} | {fmt_pct(dr)} |")
    lines.append("")

    # ------------------------------------------------------------------ #
    # 6. Default rate by age groups
    # ------------------------------------------------------------------ #
    lines.append("## 6. Default Rate by Age Groups")
    lines.append("")
    age_bins = [18, 25, 30, 35, 40, 45, 50, 60, 70, 80]
    age_labels = ["18–24", "25–29", "30–34", "35–39", "40–44", "45–49",
                  "50–59", "60–69", "70–79"]
    df_age = df.copy()
    df_age["age_bin"] = pd.cut(df_age["AGE"], bins=age_bins, labels=age_labels)
    lines.append("| Age group | Customers | Default rate |")
    lines.append("| --- | --- | --- |")
    for label in age_labels:
        sub = df_age[df_age["age_bin"] == label]
        if len(sub) == 0:
            continue
        dr = 100 * sub[TARGET_COL].mean()
        lines.append(f"| {label} | {len(sub):,} | {fmt_pct(dr)} |")
    lines.append("")

    # ------------------------------------------------------------------ #
    # 7. Bill and payment behaviour
    # ------------------------------------------------------------------ #
    lines.append("## 7. Bill and Payment Behaviour")
    lines.append("")
    lines.append("| Metric | September | August | July | June | May | April |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    # Mean bill per month
    bill_means = [df[c].mean() for c in BILL_COLS]
    lines.append("| Mean bill amount | " + " | ".join(f"{m:,.0f}" for m in bill_means) + " |")
    # Mean payment per month
    pay_means = [df[c].mean() for c in PAY_AMT_COLS]
    lines.append("| Mean payment amount | " + " | ".join(f"{m:,.0f}" for m in pay_means) + " |")
    # Zero bills per month
    zero_bills = [int((df[c] == 0).sum()) for c in BILL_COLS]
    lines.append("| Zero-bill months (count) | " + " | ".join(f"{z:,}" for z in zero_bills) + " |")
    # Zero payments per month
    zero_pays = [int((df[c] == 0).sum()) for c in PAY_AMT_COLS]
    lines.append("| Zero-payment months (count) | " + " | ".join(f"{z:,}" for z in zero_pays) + " |")
    # Negative bills per month
    neg_bills = [int((df[c] < 0).sum()) for c in BILL_COLS]
    lines.append("| Negative-bill months (count) | " + " | ".join(f"{n:,}" for n in neg_bills) + " |")
    lines.append("")

    # ------------------------------------------------------------------ #
    # 8. Correlations with target
    # ------------------------------------------------------------------ #
    lines.append("## 8. Correlations with Target")
    lines.append("")
    corr_df = df[NUMERIC_EDA + [TARGET_COL]].copy()
    corr_matrix = corr_df.corr()[TARGET_COL].drop(TARGET_COL).sort_values(ascending=False)
    lines.append("| Feature | Correlation with default | |r| |")
    lines.append("| --- | --- | --- |")
    for c, val in corr_matrix.items():
        lines.append(f"| {c} | {val:.4f} | {abs(val):.4f} |")
    lines.append("")

    # ------------------------------------------------------------------ #
    # 9. Negative bill values
    # ------------------------------------------------------------------ #
    lines.append("## 9. Negative Bill Values (Credit Balances / Overpayments)")
    lines.append("")
    neg_cols = [f"negative_bill_{i}" for i in range(1, 7)]
    total_neg_months = int(df[neg_cols].sum().sum())
    rows_with_neg = int((df[neg_cols].sum(axis=1) > 0).sum())
    lines.append(f"- Total negative bill instances (across all 6 months): {total_neg_months:,}")
    lines.append(f"- Rows with at least one negative bill: {rows_with_neg:,} ({fmt_pct(100 * rows_with_neg / total)})")
    lines.append(f"- Average credit utilisation (mean BILL/LIMIT_BAL): {df['avg_credit_utilisation'].mean():.4f}")
    dr_neg = 100 * df[df["n_negative_bill_months"] > 0][TARGET_COL].mean()
    dr_non_neg = 100 * df[df["n_negative_bill_months"] == 0][TARGET_COL].mean()
    lines.append(f"- Default rate, rows with >=1 negative bill: {fmt_pct(dr_neg)}")
    lines.append(f"- Default rate, rows with no negative bills: {fmt_pct(dr_non_neg)}")
    lines.append("")

    # ------------------------------------------------------------------ #
    # 10. Demographic group performance
    # ------------------------------------------------------------------ #
    lines.append("## 10. Demographic Group Performance Patterns")
    lines.append("")
    for col, label in [("SEX", "Sex (1=male, 2=female)"),
                       ("EDUCATION", "Education (1=grad, 2=univ, 3=high, 4=other, 0/5/6=undocumented)"),
                       ("MARRIAGE", "Marriage (1=married, 2=single, 3=other, 0=undocumented)")]:
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| Group | Customers | Default rate |")
        lines.append("| --- | --- | --- |")
        vc = df[col].value_counts().sort_index()
        for val, count in vc.items():
            dr = 100 * df[df[col] == val][TARGET_COL].mean()
            lines.append(f"| {val} | {count:,} | {fmt_pct(dr)} |")
        lines.append("")

    # ------------------------------------------------------------------ #
    # 11. Outliers summary
    # ------------------------------------------------------------------ #
    lines.append("## 11. Outlier Summary (IQR fence)")
    lines.append("")
    lines.append("| Feature | Outliers below | Outliers above | Total |")
    lines.append("| --- | --- | --- | --- |")
    for c, st in num_stats.items():
        lines.append(f"| {c} | {st['outliers_below']} | {st['outliers_above']} | {st['outlier_total']} |")
    lines.append("")
    lines.append("Note: Right-skewed monetary distributions naturally produce many upper-fence "
                 "outliers. These are genuine high-value customers, not data errors. "
                 "No clipping or deletion is applied.")
    lines.append("")

    # ------------------------------------------------------------------ #
    # Save statistics as JSON too
    # ------------------------------------------------------------------ #
    stats_payload = {
        "n_rows": total,
        "target": {"non_default": n_non_default, "default": n_default,
                   "default_pct": round(100 * n_default / total, 4),
                   "imbalance_ratio": round(n_non_default / n_default, 4)},
        "numerical_stats": num_stats,
        "negative_bill_instances": total_neg_months,
        "rows_with_negative_bill": rows_with_neg,
    }
    (EDA_DIR / "eda_statistics.json").write_text(json.dumps(stats_payload, indent=2))

    report_path = EDA_DIR / "EDA_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[EDA] Report saved: {report_path}")
    print(f"[EDA] Statistics saved: {EDA_DIR / 'eda_statistics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Phase 7.2-7.3 - UCI credit-card segment profiling and validation score analysis."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
PHASE7 = ROOT / "phase7"
TRAIN_PATH = DATA / "train.csv"
VAL_PATH = DATA / "validation.csv"
FEATURES_PATH = DATA / "feature_lists.json"
MODEL_PATH = ROOT / "models" / "phase4" / "hist_gb_unweighted.joblib"
SCORE_PATH = ROOT / "reports" / "phase6_shap_sample_metadata.csv"
CHECKS_7_1_PATH = PHASE7 / "phase7_1_checks.json"
TRAIN_ASSIGN_PATH = PHASE7 / "train_segment_assignments.csv"
VAL_ASSIGN_PATH = PHASE7 / "validation_segment_assignments.csv"

TARGET = "default payment next month"
SCORE_TARGET = "TARGET"
ID = "ID"
THRESHOLD = 0.29
EXPECTED_TRAIN = 20_989
EXPECTED_VAL = 4_500
SCORE_MD5 = "3191387b50a6a7bc29b4254a3f03a44d"
SEGMENTS = [
    ("S1", "Severe delinquency"),
    ("S2", "Moderate delinquency"),
    ("S3", "High utilisation, weak payment (no negative-bill months)"),
    ("S4", "Lower credit-limit segment"),
    ("S5", "Low utilisation"),
    ("S6", "Other behavioural profiles"),
]
SEGMENT_NAME = dict(SEGMENTS)
SEGMENT_IDS = [s[0] for s in SEGMENTS]
PROFILE_FEATURES = [
    "LIMIT_BAL",
    "avg_credit_utilisation",
    "max_repayment_delay",
    "avg_repayment_delay",
    "n_delayed_months",
    "n_revolving_months",
    "avg_payment_to_bill_ratio",
    "n_negative_bill_months",
    "total_bill_amount",
    "total_payment_amount",
    "BILL_AMT1",
    "PAY_AMT1",
]
PROFILE_LABELS = {
    "LIMIT_BAL": "Credit limit",
    "avg_credit_utilisation": "Average utilisation",
    "max_repayment_delay": "Maximum repayment delay",
    "avg_repayment_delay": "Average repayment delay",
    "n_delayed_months": "Delayed months",
    "n_revolving_months": "Revolving months",
    "avg_payment_to_bill_ratio": "Average payment-to-bill ratio",
    "n_negative_bill_months": "Negative-bill months",
    "total_bill_amount": "Total bill amount",
    "total_payment_amount": "Total payment amount",
    "BILL_AMT1": "Latest bill amount",
    "PAY_AMT1": "Latest payment amount",
}

N_PROFILE_TRAIN = PHASE7 / "phase7_2_numeric_profiles_train.csv"
N_PROFILE_VAL = PHASE7 / "phase7_2_numeric_profiles_validation.csv"
SEG_PROFILE = PHASE7 / "phase7_2_segment_profile_summary.csv"
PAY0_DIST = PHASE7 / "phase7_2_pay0_distribution.csv"
P72_FIG_OVERVIEW = PHASE7 / "phase7_2_segment_overview.png"
P72_FIG_PAY0 = PHASE7 / "phase7_2_pay0_heatmap.png"
P72_DOC = PHASE7 / "PHASE_7_2_PORTFOLIO_PROFILING.md"
P72_LOG = PHASE7 / "phase7_2_run.log"

SCORE_SUMMARY = PHASE7 / "phase7_3_score_summary.json"
SCORE_SEGMENT = PHASE7 / "phase7_3_segment_score_analysis.csv"
SCORE_DECILES = PHASE7 / "phase7_3_score_deciles.csv"
SCORE_FIXED = PHASE7 / "phase7_3_score_fixed_bands.csv"
SCORE_CROSSTAB = PHASE7 / "phase7_3_segment_flag_crosstab.csv"
P73_FIG_BOX = PHASE7 / "phase7_3_score_distribution_by_segment.png"
P73_FIG_BANDS = PHASE7 / "phase7_3_score_band_default_rate.png"
P73_FIG_FLAGS = PHASE7 / "phase7_3_segment_flag_default_rates.png"
P73_DOC = PHASE7 / "PHASE_7_3_MODEL_SCORE_ANALYSIS.md"
P73_LOG = PHASE7 / "phase7_3_run.log"

OUTPUTS = [
    N_PROFILE_TRAIN, N_PROFILE_VAL, SEG_PROFILE, PAY0_DIST,
    P72_FIG_OVERVIEW, P72_FIG_PAY0, P72_DOC, P72_LOG,
    SCORE_SUMMARY, SCORE_SEGMENT, SCORE_DECILES, SCORE_FIXED, SCORE_CROSSTAB,
    P73_FIG_BOX, P73_FIG_BANDS, P73_FIG_FLAGS, P73_DOC, P73_LOG,
]


class RunLog:
    def __init__(self, path: Path):
        self.path = path
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, message: str = "") -> None:
        text = str(message)
        print(text)
        self.fh.write(text + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_hash(path: Path) -> dict:
    return {
        "path": str(path.relative_to(ROOT)),
        "md5": md5(path),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def write_csv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path: Path, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def md_table(df: pd.DataFrame, columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for i in range(len(df)):
        vals = []
        for c in columns:
            v = df[c].iloc[i]
            if isinstance(v, (float, np.floating)):
                if pd.isna(v):
                    vals.append("")
                elif float(v).is_integer():
                    vals.append(str(int(v)))
                else:
                    vals.append(f"{v:.4f}")
            elif isinstance(v, (int, np.integer)):
                vals.append(str(int(v)))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_inputs(log: RunLog):
    checks = json.loads(CHECKS_7_1_PATH.read_text(encoding="utf-8"))
    if checks.get("status") != "PASS":
        raise SystemExit("Phase 7.1 checks are not PASS")
    expected = {
        "train": checks["hashes_before"]["train"]["sha256"],
        "validation": checks["hashes_before"]["validation"]["sha256"],
        "features": checks["hashes_before"]["features"]["sha256"],
        "model": checks["hashes_before"]["model"]["sha256"],
    }
    actual = {
        "train": sha256(TRAIN_PATH),
        "validation": sha256(VAL_PATH),
        "features": sha256(FEATURES_PATH),
        "model": sha256(MODEL_PATH),
    }
    for key in expected:
        if actual[key] != expected[key]:
            raise SystemExit(f"Hash mismatch for {key}")
    if sha256(TRAIN_ASSIGN_PATH) != checks["assignments"]["train"]["sha256"]:
        raise SystemExit("Train assignment hash mismatch")
    if sha256(VAL_ASSIGN_PATH) != checks["assignments"]["validation"]["sha256"]:
        raise SystemExit("Validation assignment hash mismatch")
    log("Phase 7.1 checks PASS; train/validation/feature/model/assignment hashes match.")
    return checks


def load_and_align(log: RunLog):
    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)
    assign_train = pd.read_csv(TRAIN_ASSIGN_PATH)
    assign_val = pd.read_csv(VAL_ASSIGN_PATH)
    for name, df, n in [("train", train, EXPECTED_TRAIN), ("validation", val, EXPECTED_VAL)]:
        if len(df) != n:
            raise SystemExit(f"{name} row count mismatch")
        if df[ID].duplicated().any():
            raise SystemExit(f"{name} duplicate IDs")
    for name, df in [("train", assign_train), ("validation", assign_val)]:
        if list(df.columns) != [ID, "segment_id", "segment_name"]:
            raise SystemExit(f"{name} assignment columns mismatch")
        if df[ID].duplicated().any():
            raise SystemExit(f"{name} assignment duplicate IDs")
        if set(df["segment_id"]) - set(SEGMENT_IDS):
            raise SystemExit(f"{name} unknown segment IDs")
    train_b = assign_train.merge(train, on=ID, how="left", validate="one_to_one")
    val_b = assign_val.merge(val, on=ID, how="left", validate="one_to_one")
    if train_b[TARGET].isna().any() or val_b[TARGET].isna().any():
        raise SystemExit("Target missing after alignment")
    if len(train_b) != EXPECTED_TRAIN or len(val_b) != EXPECTED_VAL:
        raise SystemExit("Alignment row count mismatch")
    log("Assignments align 1:1 to train/validation; targets present.")
    return train_b, val_b


def numeric_profiles(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    rows = []
    for sid, name in SEGMENTS:
        sub = df[df["segment_id"] == sid]
        for feature in PROFILE_FEATURES:
            s = pd.to_numeric(sub[feature], errors="coerce")
            valid = s.dropna()
            rows.append({
                "partition": partition,
                "segment_id": sid,
                "segment_name": name,
                "feature": feature,
                "feature_label": PROFILE_LABELS[feature],
                "n": int(valid.size),
                "mean": round(float(valid.mean()), 6) if valid.size else np.nan,
                "std": round(float(valid.std(ddof=1)), 6) if valid.size > 1 else np.nan,
                "min": round(float(valid.min()), 6) if valid.size else np.nan,
                "p25": round(float(valid.quantile(0.25)), 6) if valid.size else np.nan,
                "median": round(float(valid.median()), 6) if valid.size else np.nan,
                "p75": round(float(valid.quantile(0.75)), 6) if valid.size else np.nan,
                "p90": round(float(valid.quantile(0.90)), 6) if valid.size else np.nan,
                "max": round(float(valid.max()), 6) if valid.size else np.nan,
            })
    return pd.DataFrame(rows)


def segment_profiles(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    rows = []
    total = len(df)
    for sid, name in SEGMENTS:
        sub = df[df["segment_id"] == sid]
        n = len(sub)
        y = sub[TARGET].astype(int)
        rows.append({
            "partition": partition,
            "segment_id": sid,
            "segment_name": name,
            "n": n,
            "share_pct": round(100.0 * safe_div(n, total), 4),
            "default_count": int(y.sum()),
            "default_rate_pct": round(100.0 * y.mean(), 4) if n else np.nan,
            "limit_median": round(float(sub["LIMIT_BAL"].median()), 2) if n else np.nan,
            "utilisation_median": round(float(sub["avg_credit_utilisation"].median()), 6) if n else np.nan,
            "utilisation_p90": round(float(sub["avg_credit_utilisation"].quantile(0.90)), 6) if n else np.nan,
            "max_delay_median": round(float(sub["max_repayment_delay"].median()), 4) if n else np.nan,
            "avg_delay_mean": round(float(sub["avg_repayment_delay"].mean()), 4) if n else np.nan,
            "payment_ratio_median": round(float(sub["avg_payment_to_bill_ratio"].median()), 6) if n else np.nan,
            "negative_bill_pct": round(100.0 * (sub["n_negative_bill_months"] > 0).mean(), 4) if n else np.nan,
            "total_bill_median": round(float(sub["total_bill_amount"].median()), 2) if n else np.nan,
            "total_payment_median": round(float(sub["total_payment_amount"].median()), 2) if n else np.nan,
        })
    return pd.DataFrame(rows)


def pay0_distribution(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    values = sorted(int(v) for v in df["PAY_0"].dropna().unique())
    rows = []
    for sid, name in SEGMENTS:
        sub = df[df["segment_id"] == sid]
        n = len(sub)
        counts = sub["PAY_0"].value_counts()
        for value in values:
            count = int(counts.get(value, 0))
            rows.append({
                "partition": partition,
                "segment_id": sid,
                "segment_name": name,
                "PAY_0": value,
                "n": count,
                "pct_of_segment": round(100.0 * safe_div(count, n), 4),
            })
    return pd.DataFrame(rows)


def plot_segment_overview(train_summary: pd.DataFrame, val_summary: pd.DataFrame, path: Path) -> None:
    tr = train_summary.set_index("segment_id").reindex(SEGMENT_IDS)
    va = val_summary.set_index("segment_id").reindex(SEGMENT_IDS)
    x = np.arange(len(SEGMENT_IDS))
    width = 0.38
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    ax = axes[0, 0]
    ax.bar(x - width / 2, tr["share_pct"], width, label="Train", color="#263859")
    ax.bar(x + width / 2, va["share_pct"], width, label="Validation", color="#e07a5f")
    ax.set_title("Segment share by partition")
    ax.set_ylabel("Share (%)")
    ax.set_xticks(x, SEGMENT_IDS)
    ax.legend(frameon=False)
    for i, (a, b) in enumerate(zip(tr["share_pct"], va["share_pct"])):
        ax.text(i - width / 2, a + 0.5, f"{a:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + width / 2, b + 0.5, f"{b:.1f}", ha="center", va="bottom", fontsize=7)

    ax = axes[0, 1]
    ax.bar(x - width / 2, tr["default_rate_pct"], width, label="Train", color="#263859")
    ax.bar(x + width / 2, va["default_rate_pct"], width, label="Validation", color="#e07a5f")
    ax.set_title("Observed default rate by segment")
    ax.set_ylabel("Default rate (%)")
    ax.set_xticks(x, SEGMENT_IDS)
    ax.legend(frameon=False)
    for i, (a, b) in enumerate(zip(tr["default_rate_pct"], va["default_rate_pct"])):
        ax.text(i - width / 2, a + 0.7, f"{a:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + width / 2, b + 0.7, f"{b:.1f}", ha="center", va="bottom", fontsize=7)

    ax = axes[1, 0]
    ax.bar(x - width / 2, tr["limit_median"], width, label="Train", color="#263859")
    ax.bar(x + width / 2, va["limit_median"], width, label="Validation", color="#e07a5f")
    ax.set_title("Median credit limit by segment")
    ax.set_ylabel("NT$ (median)")
    ax.set_xticks(x, SEGMENT_IDS)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.legend(frameon=False)

    ax = axes[1, 1]
    ax.bar(x - width / 2, tr["utilisation_median"], width, label="Train", color="#263859")
    ax.bar(x + width / 2, va["utilisation_median"], width, label="Validation", color="#e07a5f")
    ax.set_title("Median average utilisation by segment")
    ax.set_ylabel("Average utilisation")
    ax.set_xticks(x, SEGMENT_IDS)
    ax.legend(frameon=False)

    fig.suptitle("Phase 7.2 — UCI credit-card segment profiles (train vs validation)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pay0_heatmap(pay0_df: pd.DataFrame, path: Path) -> None:
    cats = sorted(pay0_df["PAY_0"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    vmax = 0.0
    pivots = {}
    for partition in ["train", "validation"]:
        p = pay0_df[pay0_df["partition"] == partition].pivot(
            index="segment_id", columns="PAY_0", values="pct_of_segment"
        ).reindex(index=SEGMENT_IDS, columns=cats).fillna(0.0)
        pivots[partition] = p
        vmax = max(vmax, float(p.to_numpy().max()))
    for ax, partition in zip(axes, ["train", "validation"]):
        p = pivots[partition]
        im = ax.imshow(p.to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax)
        ax.set_xticks(np.arange(len(cats)), [str(c) for c in cats])
        ax.set_yticks(np.arange(len(SEGMENT_IDS)), SEGMENT_IDS)
        ax.set_title(f"{partition.capitalize()} — PAY_0 distribution (% of segment)")
        ax.set_xlabel("PAY_0 status code")
        for i in range(len(SEGMENT_IDS)):
            for j in range(len(cats)):
                val = p.iloc[i, j]
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7,
                        color="black" if val < 45 else "white")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Percent of segment")
    fig.suptitle("Phase 7.2 — Latest repayment-status distribution by segment", fontsize=13)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_phase72_doc(seg_df: pd.DataFrame, train_numeric: pd.DataFrame) -> str:
    display = seg_df.copy()
    summary_cols = [
        "partition", "segment_id", "segment_name", "n", "share_pct", "default_count",
        "default_rate_pct", "limit_median", "utilisation_median", "max_delay_median",
        "payment_ratio_median", "negative_bill_pct",
    ]
    med = train_numeric[train_numeric["feature"].isin([
        "LIMIT_BAL", "avg_credit_utilisation", "max_repayment_delay",
        "avg_payment_to_bill_ratio", "n_negative_bill_months",
    ])].copy()
    med = med[["segment_id", "feature_label", "median"]]
    med_table = med.pivot(index="segment_id", columns="feature_label", values="median")
    med_table = med_table.reindex(SEGMENT_IDS).reset_index()
    med_table.columns.name = None
    return f"""# Phase 7.2 — UCI Credit-Card Proxy Portfolio Profiling

**Status:** COMPLETE — descriptive, read-only on Phase 1–6 artefacts.
**Data:** UCI Taiwan credit-card snapshot (2005, NT$). Not a bank operations portfolio; no synthetic data.
**Test partition:** not accessed. **Frozen model:** not loaded.

## 1. Purpose and boundaries

Phase 7.2 profiles the six rule-based segments defined and frozen in Phase 7.1. It uses the train and validation partitions only for descriptive statistics. It does not change segment rules, thresholds, model parameters, or preprocessing. Default rates are observed outcomes after assignment; they are not model performance, probability of default, or causal effects.

## 2. Segment profile summary

{md_table(display, summary_cols)}

- `LIMIT_BAL` and bill/payment amounts are credit-card proxies, not exposure-at-default, outstanding principal, loss-given-default, or expected loss.
- `avg_payment_to_bill_ratio` can be negative when a bill amount is negative; medians are used for robustness.
- No protected demographic attribute is used in the rules; profile tables focus on financial and behavioural fields.

## 3. Median profile by segment (train)

{md_table(med_table, list(med_table.columns))}

## 4. Latest repayment-status distribution

See `phase7_2_pay0_distribution.csv` and `phase7_2_pay0_heatmap.png`. These tables describe the observed `PAY_0` mix by segment; they do not create new risk grades.

## 5. Figures

- `phase7_2_segment_overview.png` — segment shares, observed default rates, median credit limit, and median utilisation.
- `phase7_2_pay0_heatmap.png` — `PAY_0` distribution within each segment.

## 6. Limitations

- Single cross-sectional snapshot; no time series, vintage, roll-rate, or account/transaction/product data.
- `ID` is a row identifier; `group_hash` is a feature-profile fingerprint, not a customer key.
- Duplicate feature profiles are retained; no deduplication is performed.
- Segment labels are analysis descriptors, not authoritative bank risk grades.
- Validation results are descriptive and were not used to redesign the rules.
"""


def score_inputs(log: RunLog, val_base: pd.DataFrame):
    scores = pd.read_csv(SCORE_PATH)
    if md5(SCORE_PATH) != SCORE_MD5:
        raise SystemExit("Phase 6 score metadata MD5 mismatch")
    required = [ID, "group_hash", SCORE_TARGET, "predicted_probability", "raw_margin", "base_value"]
    if list(scores.columns) != required:
        raise SystemExit(f"Unexpected score columns: {list(scores.columns)}")
    if len(scores) != EXPECTED_VAL or not scores[ID].is_unique:
        raise SystemExit("Score metadata row/ID integrity failure")
    if scores["predicted_probability"].isna().any():
        raise SystemExit("Missing predicted probabilities")
    if not scores["predicted_probability"].between(0, 1).all():
        raise SystemExit("Predicted probability outside [0,1]")
    check = scores.merge(
        val_base[[ID, TARGET, "group_hash"]], on=ID, how="inner",
        suffixes=("_score", ""), validate="one_to_one",
    )
    if len(check) != EXPECTED_VAL:
        raise SystemExit("Score/validation ID alignment failure")
    if not (check[SCORE_TARGET] == check[TARGET]).all():
        raise SystemExit("Score/validation target mismatch")
    if not (check["group_hash_score"] == check["group_hash"]).all():
        raise SystemExit("Score/validation group_hash mismatch")
    scored = val_base.merge(
        scores[[ID, "predicted_probability", "raw_margin", "base_value"]],
        on=ID, how="inner", validate="one_to_one",
    )
    if len(scored) != EXPECTED_VAL:
        raise SystemExit("Validation score merge failure")
    log("Phase 6 score metadata verified: 4,500 rows; ID/target/group_hash align 1:1 with validation.")
    return scores, scored


def segment_score_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = len(df)
    y = df[TARGET].astype(int)
    flag = df["flag_029"].astype(int)
    prob = df["predicted_probability"]
    for sid, name in SEGMENTS:
        sub = df[df["segment_id"] == sid]
        n = len(sub)
        sy = sub[TARGET].astype(int)
        sf = sub["flag_029"].astype(int)
        sp = sub["predicted_probability"]
        default_n = int(sy.sum())
        flag_n = int(sf.sum())
        rows.append({
            "segment_id": sid,
            "segment_name": name,
            "n": n,
            "share_pct": round(100.0 * safe_div(n, total), 4),
            "mean_prob": round(float(sp.mean()), 6) if n else np.nan,
            "median_prob": round(float(sp.median()), 6) if n else np.nan,
            "p10_prob": round(float(sp.quantile(0.10)), 6) if n else np.nan,
            "p90_prob": round(float(sp.quantile(0.90)), 6) if n else np.nan,
            "max_prob": round(float(sp.max()), 6) if n else np.nan,
            "flag_n": flag_n,
            "flag_rate_pct": round(100.0 * safe_div(flag_n, n), 4),
            "default_n": default_n,
            "default_rate_pct": round(100.0 * safe_div(default_n, n), 4),
            "mean_prob_default": round(float(sp[sy == 1].mean()), 6) if (sy == 1).any() else np.nan,
            "mean_prob_nondefault": round(float(sp[sy == 0].mean()), 6) if (sy == 0).any() else np.nan,
            "flag_precision_pct": round(100.0 * safe_div(int((sf & sy).sum()), flag_n), 4),
            "flag_recall_pct": round(100.0 * safe_div(int((sf & sy).sum()), default_n), 4),
            "brier": round(float(np.mean((sp.to_numpy() - sy.to_numpy()) ** 2)), 6) if n else np.nan,
        })
    return pd.DataFrame(rows)


def decile_table(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["score_decile"] = pd.qcut(
        work["predicted_probability"].rank(method="first"), 10, labels=False
    ) + 1
    rows = []
    for decile, sub in work.groupby("score_decile", sort=True):
        y = sub[TARGET].astype(int)
        f = sub["flag_029"].astype(int)
        p = sub["predicted_probability"]
        rows.append({
            "decile": int(decile),
            "n": len(sub),
            "min_prob": round(float(p.min()), 6),
            "max_prob": round(float(p.max()), 6),
            "mean_prob": round(float(p.mean()), 6),
            "default_count": int(y.sum()),
            "default_rate_pct": round(100.0 * y.mean(), 4),
            "flag_count": int(f.sum()),
            "flag_rate_pct": round(100.0 * f.mean(), 4),
        })
    return pd.DataFrame(rows)


def fixed_band_table(df: pd.DataFrame) -> pd.DataFrame:
    labels = [f"{i / 10:.1f}-<{(i + 1) / 10:.1f}" for i in range(9)] + ["0.9-1.0"]
    bins = np.arange(0.0, 1.01, 0.1)
    work = df.copy()
    work["fixed_band"] = pd.cut(
        work["predicted_probability"], bins=bins, labels=labels,
        right=False, include_lowest=True,
    )
    rows = []
    for band in labels:
        sub = work[work["fixed_band"] == band]
        y = sub[TARGET].astype(int)
        f = sub["flag_029"].astype(int)
        p = sub["predicted_probability"]
        rows.append({
            "score_band": band,
            "n": len(sub),
            "share_pct": round(100.0 * safe_div(len(sub), len(work)), 4),
            "mean_prob": round(float(p.mean()), 6) if len(sub) else np.nan,
            "default_count": int(y.sum()),
            "default_rate_pct": round(100.0 * y.mean(), 4) if len(sub) else np.nan,
            "flag_count": int(f.sum()),
            "flag_rate_pct": round(100.0 * f.mean(), 4) if len(sub) else np.nan,
        })
    return pd.DataFrame(rows)


def crosstab_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, name in SEGMENTS:
        sub = df[df["segment_id"] == sid]
        n = len(sub)
        for flag in [0, 1]:
            cell = sub[sub["flag_029"] == flag]
            y = cell[TARGET].astype(int)
            rows.append({
                "segment_id": sid,
                "segment_name": name,
                "flagged_at_0_29": flag,
                "n": len(cell),
                "pct_of_segment": round(100.0 * safe_div(len(cell), n), 4),
                "default_count": int(y.sum()),
                "default_rate_pct": round(100.0 * y.mean(), 4) if len(cell) else np.nan,
            })
    return pd.DataFrame(rows)


def overall_score_metrics(df: pd.DataFrame) -> dict:
    y = df[TARGET].astype(int)
    p = df["predicted_probability"]
    f = df["flag_029"].astype(int)
    flagged = f == 1
    unflagged = f == 0
    return {
        "n": int(len(df)),
        "positive_n": int(y.sum()),
        "negative_n": int((1 - y).sum()),
        "prevalence_pct": round(100.0 * y.mean(), 4),
        "prob_min": round(float(p.min()), 6),
        "prob_mean": round(float(p.mean()), 6),
        "prob_median": round(float(p.median()), 6),
        "prob_max": round(float(p.max()), 6),
        "brier": round(float(np.mean((p.to_numpy() - y.to_numpy()) ** 2)), 6),
        "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 6),
        "flagged_n": int(flagged.sum()),
        "flagged_pct": round(100.0 * flagged.mean(), 4),
        "flagged_default_n": int(y[flagged].sum()),
        "flagged_default_rate_pct": round(100.0 * y[flagged].mean(), 4) if flagged.any() else np.nan,
        "unflagged_default_n": int(y[unflagged].sum()),
        "unflagged_default_rate_pct": round(100.0 * y[unflagged].mean(), 4) if unflagged.any() else np.nan,
        "default_capture_pct": round(100.0 * safe_div(int((flagged & (y == 1)).sum()), int(y.sum())), 4),
    }


def plot_score_box(df: pd.DataFrame, path: Path) -> None:
    data = [df.loc[df["segment_id"] == sid, "predicted_probability"].to_numpy() for sid in SEGMENT_IDS]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.boxplot(data, showfliers=True,
               flierprops={"marker": ".", "markersize": 2, "alpha": 0.35})
    ax.set_xticks(np.arange(1, len(SEGMENT_IDS) + 1), SEGMENT_IDS)
    ax.axhline(THRESHOLD, color="#b23a48", linestyle="--", linewidth=1.4,
               label=f"Frozen review threshold = {THRESHOLD:.2f}")
    ax.set_ylabel("Predicted probability (validation)")
    ax.set_xlabel("Segment")
    ax.set_ylim(0, 0.9)
    ax.set_title("Phase 7.3 — Validation model-score distribution by segment")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_score_bands(df: pd.DataFrame, path: Path) -> None:
    labels = [f"{i / 10:.1f}-<{(i + 1) / 10:.1f}" for i in range(9)] + ["0.9-1.0"]
    bins = np.arange(0.0, 1.01, 0.1)
    work = df.copy()
    work["fixed_band"] = pd.cut(
        work["predicted_probability"], bins=bins, labels=labels,
        right=False, include_lowest=True,
    )
    g = work.groupby("fixed_band", observed=False).agg(
        n=(TARGET, "size"), default_rate=(TARGET, "mean")
    ).reindex(labels)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(np.arange(len(labels)), 100.0 * g["default_rate"].fillna(0), color="#3d5a80")
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel("Observed default rate (%)")
    ax.set_xlabel("Descriptive score band")
    ax.set_title("Phase 7.3 — Validation default rate by descriptive score band")
    for bar, n in zip(bars, g["n"].fillna(0)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0,
                f"n={int(n)}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_segment_flags(seg: pd.DataFrame, path: Path) -> None:
    x = np.arange(len(SEGMENT_IDS))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width / 2, seg["flag_rate_pct"], width, label="Flagged at 0.29", color="#e07a5f")
    ax.bar(x + width / 2, seg["default_rate_pct"], width, label="Observed default rate", color="#263859")
    ax.set_xticks(x, SEGMENT_IDS)
    ax.set_ylabel("Percent of segment (%)")
    ax.set_title("Phase 7.3 — Segment flag rate and observed default rate (validation)")
    ax.legend(frameon=False)
    for i, (a, b) in enumerate(zip(seg["flag_rate_pct"], seg["default_rate_pct"])):
        ax.text(i - width / 2, a + 0.8, f"{a:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + width / 2, b + 0.8, f"{b:.1f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_phase73_doc(overall: dict, seg: pd.DataFrame, dec: pd.DataFrame, bands: pd.DataFrame) -> str:
    overall_df = pd.DataFrame([{"metric": k, "value": v} for k, v in overall.items()])
    seg_cols = [
        "segment_id", "n", "share_pct", "mean_prob", "median_prob", "flag_n", "flag_rate_pct",
        "default_n", "default_rate_pct", "flag_precision_pct", "flag_recall_pct", "brier",
    ]
    return f"""# Phase 7.3 — Validation Model-Score Analysis by Segment

**Status:** COMPLETE — descriptive analysis of existing validation scores.
**Score source:** `reports/phase6_shap_sample_metadata.csv` (Phase 6 validation probabilities).
**Model:** frozen `hist_gb_unweighted`; not loaded, retrained, tuned, or recalibrated.
**Test partition:** not accessed.

## 1. Scope and threshold

This descriptive proxy analysis uses the Phase 6 metadata, which provides predicted probabilities for the 4,500 validation rows. The scores are joined to the frozen Phase 7.1 validation segment assignments by `ID`; target and `group_hash` agreement are checked. The frozen Phase 5 review threshold `0.29` is shown only as a descriptive review flag. It is not tuned here and is not an approve/reject decision rule.

No formal existing risk bands were found in project documentation. The decile and fixed-band tables are **descriptive analysis bands**, not regulatory risk grades.

## 2. Overall validation score summary

{md_table(overall_df, ["metric", "value"])}

## 3. Segment score summary

{md_table(seg, seg_cols)}

## 4. Equal-frequency score deciles

{md_table(dec, list(dec.columns))}

## 5. Fixed descriptive score bands

{md_table(bands, list(bands.columns))}

## 6. Interpretation limits

- Validation scores were produced by a model whose threshold was selected on the same validation sample; score-band default rates are mildly optimistic and descriptive only.
- No training-partition scores are available.
- No test scores or test labels were read.
- Default rates are observed outcomes, not causal effects or probability-of-default calibration guarantees.
- Segment labels are analysis descriptors, not authoritative bank risk grades.
"""


def main() -> int:
    PHASE7.mkdir(parents=True, exist_ok=True)
    log = RunLog(P72_LOG)
    log("=" * 78)
    log("PHASE 7.2-7.3 - PROFILING AND VALIDATION SCORE ANALYSIS")
    log("=" * 78)
    log(f"started_utc: {datetime.now(timezone.utc).isoformat()}")
    log("test_partition_accessed: false")
    log("frozen_model_loaded: false")

    load_inputs(log)
    train_b, val_b = load_and_align(log)

    train_numeric = numeric_profiles(train_b, "train")
    val_numeric = numeric_profiles(val_b, "validation")
    seg_profile = pd.concat(
        [segment_profiles(train_b, "train"), segment_profiles(val_b, "validation")],
        ignore_index=True,
    )
    pay0 = pd.concat(
        [pay0_distribution(train_b, "train"), pay0_distribution(val_b, "validation")],
        ignore_index=True,
    )
    write_csv(N_PROFILE_TRAIN, train_numeric)
    write_csv(N_PROFILE_VAL, val_numeric)
    write_csv(SEG_PROFILE, seg_profile)
    write_csv(PAY0_DIST, pay0)
    plot_segment_overview(
        seg_profile[seg_profile["partition"] == "train"],
        seg_profile[seg_profile["partition"] == "validation"],
        P72_FIG_OVERVIEW,
    )
    plot_pay0_heatmap(pay0, P72_FIG_PAY0)
    write_text(P72_DOC, build_phase72_doc(seg_profile, train_numeric))
    log("Phase 7.2 outputs written.")
    log.close()

    log = RunLog(P73_LOG)
    log("=" * 78)
    log("PHASE 7.3 - EXISTING VALIDATION SCORE ANALYSIS")
    log("=" * 78)
    log(f"started_utc: {datetime.now(timezone.utc).isoformat()}")
    log("test_partition_accessed: false")
    log("frozen_model_loaded: false")

    scores, val_scored = score_inputs(log, val_b)
    val_scored["flag_029"] = (val_scored["predicted_probability"] >= THRESHOLD).astype(int)
    overall = overall_score_metrics(val_scored)
    seg = segment_score_table(val_scored)
    dec = decile_table(val_scored)
    bands = fixed_band_table(val_scored)
    cross = crosstab_table(val_scored)
    write_csv(SCORE_SEGMENT, seg)
    write_csv(SCORE_DECILES, dec)
    write_csv(SCORE_FIXED, bands)
    write_csv(SCORE_CROSSTAB, cross)
    plot_score_box(val_scored, P73_FIG_BOX)
    plot_score_bands(val_scored, P73_FIG_BANDS)
    plot_segment_flags(seg, P73_FIG_FLAGS)
    summary = {
        "phase": "7.3",
        "status": "PASS",
        "score_artifact": file_hash(SCORE_PATH),
        "score_artifact_rows": int(len(scores)),
        "score_artifact_id_unique": bool(scores[ID].is_unique),
        "alignment": {
            "rows": int(len(val_scored)),
            "id_one_to_one": True,
            "target_match": True,
            "group_hash_match": True,
        },
        "threshold": {
            "value": THRESHOLD,
            "provenance": "Phase 5 validation-selected frozen review threshold",
            "role": "descriptive review flag only; not tuned or used for decisions",
        },
        "existing_formal_risk_bands": {
            "defined": False,
            "note": "No formal risk bands documented; deciles and fixed bands are descriptive analysis bands.",
        },
        "overall": overall,
        "segment_count": int(len(seg)),
        "test_partition_accessed": False,
        "phase5_2_test_artifacts_accessed": False,
        "frozen_model_loaded": False,
        "no_training_scores_available": True,
        "outputs": [str(p.relative_to(ROOT)) for p in [
            SCORE_SEGMENT, SCORE_DECILES, SCORE_FIXED, SCORE_CROSSTAB,
            P73_FIG_BOX, P73_FIG_BANDS, P73_FIG_FLAGS, P73_DOC,
        ]],
    }
    write_json(SCORE_SUMMARY, summary)
    write_text(P73_DOC, build_phase73_doc(overall, seg, dec, bands))
    log(json.dumps(overall, indent=2))
    log("Phase 7.3 outputs written.")
    log("DONE")
    log.close()

    print("PHASE 7.2-7.3 COMPLETE")
    print(f"train_profiles={N_PROFILE_TRAIN}")
    print(f"validation_profiles={N_PROFILE_VAL}")
    print(f"score_summary={SCORE_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

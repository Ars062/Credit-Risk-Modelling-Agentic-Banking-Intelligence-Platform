#!/usr/bin/env python
"""
Phase 2 - Data Preparation and Evaluation-Preparation pipeline.

Pipeline (run once, reproducible):
    1. Load the raw extracted dataset from data/raw/.
    2. Verify the source ZIP and extracted file hashes (integrity gate).
    3. Create an exact feature-profile hash (excludes ID and target) used as a
       grouping identifier for later train/validation/test splitting. This hash
       is NEVER used as a model feature.
    4. Identify numerical vs categorical variables.
    5. Create documented derived features (delay stats, totals, ratios, changes,
       negative-bill indicators) with safe zero-denominator handling.
    6. Split 70/15/15 train/validation/test using STRATIFIED GROUPING by profile
       hash (no group crosses partitions; both target classes in every partition).
    7. Fit OneHotEncoder (categoricals) and StandardScaler (numericals) on TRAIN
       ONLY, then transform all three partitions.
    8. Save processed CSVs, fitted transformers, and feature lists to
       data/processed/. Save a partition verification report.

Rules applied (approved in Phase 1 sign-off):
    * ID dropped from model features.
    * EDUCATION codes 0, 5, 6 kept as separate categories.
    * MARRIAGE code 0 kept as a separate category.
    * PAY_* codes -2, -1, 0 and positive values preserved; repayment states
      treated as categorical for initial modelling representation.
    * All 30,000 rows kept (incl. 70 rows in 35 duplicate feature profiles).
    * Negative BILL_AMT values preserved; documented negative-bill indicators
      created; no clipping/deletion.
    * Original target preserved: 1 = default, 0 = non-default.
    * No target encoding, no feature selection, no model training, no GridSearch,
      no synthetic data.

Usage:
    cd D:\credit-risk-agentic-banking
    python scripts\preprocess.py

Exit code 0 = Phase 2 data preparation complete.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRANSFORMERS_DIR = PROCESSED_DIR / "transformers"
REPORTS_DIR = PROJECT_ROOT / "reports"
PARTITION_REPORT = REPORTS_DIR / "partition_verification.json"

RAW_ZIP = RAW_DIR / "default+of+credit+card+clients.zip"
RAW_XLS = RAW_DIR / "default of credit card clients.xls"
TARGET_COL = "default payment next month"
ID_COL = "ID"

EXPECTED_ZIP_SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
EXPECTED_XLS_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"

# --------------------------------------------------------------------------- #
# Column roles (approved Phase 2 decisions)
# --------------------------------------------------------------------------- #
NUMERIC_RAW: list[str] = [
    "LIMIT_BAL",
    "AGE",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

CATEGORICAL_RAW: list[str] = [
    "SEX",
    "EDUCATION",   # codes 0, 1, 2, 3, 4, 5, 6 all kept separate
    "MARRIAGE",    # codes 0, 1, 2, 3 all kept separate
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
]

META_COLUMNS: list[str] = [ID_COL, "group_hash", TARGET_COL]

PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Calendar mapping (documented): PAY_0=Sep, PAY_2=Aug, PAY_3=Jul, PAY_4=Jun, PAY_5=May, PAY_6=Apr
MONTH_LABELS = {
    "PAY_0": "September 2005", "PAY_2": "August 2005", "PAY_3": "July 2005",
    "PAY_4": "June 2005", "PAY_5": "May 2005", "PAY_6": "April 2005",
}
BILL_MONTH_MAP = {"BILL_AMT1": "September 2005", "BILL_AMT2": "August 2005",
                  "BILL_AMT3": "July 2005", "BILL_AMT4": "June 2005",
                  "BILL_AMT5": "May 2005", "BILL_AMT6": "April 2005"}
PAY_MONTH_MAP = {"PAY_AMT1": "September 2005", "PAY_AMT2": "August 2005",
                 "PAY_AMT3": "July 2005", "PAY_AMT4": "June 2005",
                 "PAY_AMT5": "May 2005", "PAY_AMT6": "April 2005"}

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_integrity() -> None:
    if not RAW_ZIP.is_file():
        raise FileNotFoundError(f"Source ZIP not found: {RAW_ZIP}")
    if not RAW_XLS.is_file():
        raise FileNotFoundError(f"Extracted XLS not found: {RAW_XLS}")

    zip_hash = sha256_file(RAW_ZIP)
    xls_hash = sha256_file(RAW_XLS)

    if zip_hash != EXPECTED_ZIP_SHA256:
        raise RuntimeError(f"ZIP hash mismatch: {zip_hash} != {EXPECTED_ZIP_SHA256}")
    if xls_hash != EXPECTED_XLS_SHA256:
        raise RuntimeError(f"XLS hash mismatch: {xls_hash} != {EXPECTED_XLS_SHA256}")

    print(f"[integrity] ZIP  sha256 = {zip_hash}  OK")
    print(f"[integrity] XLS  sha256 = {xls_hash}  OK")


def load_data() -> pd.DataFrame:
    # header=1: row 1 (0-based) is the real header; row 0 is generic X1..Y labels
    df = pd.read_excel(RAW_XLS, sheet_name="Data", header=1, engine="xlrd")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    if ID_COL not in df.columns or TARGET_COL not in df.columns:
        raise RuntimeError("Required columns ID or target missing after load")
    print(f"[load] {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def compute_group_hash(df: pd.DataFrame) -> pd.Series:
    """
    Exact feature-profile hash excluding ID and target.
    Used ONLY as a grouping identifier for splitting - never as a model feature.
    """
    feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL)]
    # Deterministic string representation of each row's feature values
    serialized = df[feature_cols].astype(str).agg("|".join, axis=1)
    return serialized.apply(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()[:16])


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add documented derived features. All deterministic - no learned parameters.
    Original features are preserved alongside derived ones.
    """
    out = df.copy()

    # --- Repayment-delay statistics (treat -2/-1/0 as 0 delay; positive = months delayed)
    pay_values = out[PAY_STATUS_COLS].to_numpy(dtype=float)
    delay_matrix = np.where(pay_values > 0, pay_values, 0.0)

    out["avg_repayment_delay"] = delay_matrix.mean(axis=1).round(4)
    out["max_repayment_delay"] = delay_matrix.max(axis=1)
    out["n_delayed_months"] = (pay_values > 0).sum(axis=1)
    out["n_paid_duly_months"] = (pay_values == -1).sum(axis=1)
    out["n_revolving_months"] = (pay_values == 0).sum(axis=1)

    # --- Bill / payment totals
    out["total_bill_amount"] = out[BILL_COLS].sum(axis=1)
    out["total_payment_amount"] = out[PAY_AMT_COLS].sum(axis=1)

    # --- Average credit utilisation: mean(BILL_AMT_i / LIMIT_BAL)
    # LIMIT_BAL is always >= 10,000 (verified in Phase 1), so denominator is safe.
    limit = out["LIMIT_BAL"].to_numpy(dtype=float).reshape(-1, 1)
    bill_matrix = out[BILL_COLS].to_numpy(dtype=float)
    utilisation_matrix = bill_matrix / limit
    out["avg_credit_utilisation"] = utilisation_matrix.mean(axis=1).round(6)

    # --- Payment-to-bill ratios (safe zero denominator)
    # Assumption: when BILL_AMT_i == 0, the ratio is defined as 0 (no bill to pay).
    for i in range(1, 7):
        bill_col = f"BILL_AMT{i}"
        pay_col = f"PAY_AMT{i}"
        ratio_col = f"pay_to_bill_ratio_{i}"
        bill = out[bill_col].to_numpy(dtype=float)
        pay = out[pay_col].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(bill != 0, pay / bill, 0.0)
        ratio = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)
        out[ratio_col] = ratio.round(6)

    out["avg_payment_to_bill_ratio"] = (
        out[[f"pay_to_bill_ratio_{i}" for i in range(1, 7)]].mean(axis=1).round(6)
    )

    # --- Month-to-month bill changes (Sep->Aug, Aug->Jul, ..., May->Apr)
    for i in range(2, 7):
        cur_col = f"BILL_AMT{i}"
        prev_col = f"BILL_AMT{i - 1}"
        change_col = f"bill_change_{i - 1}_to_{i}"
        out[change_col] = (out[cur_col] - out[prev_col]).round(2)

    # --- Negative-bill indicators (documented; negative = credit balance / overpayment)
    for i in range(1, 7):
        col = f"BILL_AMT{i}"
        out[f"negative_bill_{i}"] = (out[col] < 0).astype(int)

    out["n_negative_bill_months"] = (
        out[[f"negative_bill_{i}" for i in range(1, 7)]].sum(axis=1)
    )
    out["total_negative_bill_amount"] = (
        out[[f"BILL_AMT{i}" for i in range(1, 7)]]
        .where(lambda d: d < 0, 0)
        .sum(axis=1)
    )

    return out


def identify_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Split feature columns (excluding ID, target, group_hash) into numerical and
    categorical groups. Derived features are classified by their semantics.
    """
    meta = set(META_COLUMNS)
    feature_cols = [c for c in df.columns if c not in meta]

    numerical = []
    categorical = []

    for c in feature_cols:
        if c in CATEGORICAL_RAW:
            categorical.append(c)
        elif c in NUMERIC_RAW:
            numerical.append(c)
        elif c.startswith(("pay_to_bill_ratio_", "bill_change_",
                           "avg_repayment_delay", "max_repayment_delay",
                           "n_delayed_months", "n_paid_duly_months",
                           "n_revolving_months", "total_bill_amount",
                           "total_payment_amount", "avg_credit_utilisation",
                           "avg_payment_to_bill_ratio", "n_negative_bill_months",
                           "total_negative_bill_amount")):
            numerical.append(c)
        elif c.startswith("negative_bill_"):
            # Binary indicator - treat as numerical for scaling simplicity
            numerical.append(c)
        else:
            # Fallback: classify by dtype
            if pd.api.types.is_numeric_dtype(df[c]):
                numerical.append(c)
            else:
                categorical.append(c)

    return {"numerical": numerical, "categorical": categorical}


def stratified_grouped_split(df: pd.DataFrame,
                             train_frac: float = 0.70,
                             val_frac: float = 0.15,
                             test_frac: float = 0.15,
                             random_state: int = 42) -> dict[str, pd.DataFrame]:
    """
    70/15/15 split stratified by target and grouped by feature-profile hash.
    Guarantees: no group crosses partitions; both classes in every partition.
    """
    abs_sum = train_frac + val_frac + test_frac
    if abs(abs_sum - 1.0) > 1e-9:
        raise ValueError(f"Fractions must sum to 1.0, got {abs_sum}")

    # Group level: one row per group_hash with its (consistent) target
    group_level = (
        df.groupby("group_hash")[TARGET_COL]
        .agg(["first", "count"])
        .rename(columns={"first": "group_target", "count": "group_size"})
        .reset_index()
    )

    # First split: train vs temp (val+test)
    sss1 = StratifiedShuffleSplit(
        n_splits=1, test_size=(val_frac + test_frac), random_state=random_state
    )
    train_idx, temp_idx = next(
        sss1.split(group_level, group_level["group_target"])
    )
    train_groups = group_level.iloc[train_idx]["group_hash"].tolist()
    temp_groups = group_level.iloc[temp_idx]["group_hash"].tolist()

    # Second split within temp: val vs test (equal halves of temp -> 15%/15% overall)
    temp_df = group_level.iloc[temp_idx]
    sss2 = StratifiedShuffleSplit(
        n_splits=1, test_size=0.5, random_state=random_state
    )
    val_sub_idx, test_sub_idx = next(
        sss2.split(temp_df, temp_df["group_target"])
    )
    val_groups = temp_df.iloc[val_sub_idx]["group_hash"].tolist()
    test_groups = temp_df.iloc[test_sub_idx]["group_hash"].tolist()

    train = df[df["group_hash"].isin(train_groups)].copy()
    validation = df[df["group_hash"].isin(val_groups)].copy()
    test = df[df["group_hash"].isin(test_groups)].copy()

    # Sort by ID for stable, readable output
    for part in (train, validation, test):
        part.sort_values(ID_COL, inplace=True)
        part.reset_index(drop=True, inplace=True)

    return {"train": train, "validation": validation, "test": test}


def fit_transformers(train: pd.DataFrame,
                     columns: dict[str, list[str]]) -> dict[str, Any]:
    """
    Fit OneHotEncoder on train categoricals and StandardScaler on train numericals.
    Fit on TRAIN ONLY - never on the full dataset.
    """
    transformers: dict[str, Any] = {}

    cat_cols = columns["categorical"]
    num_cols = columns["numerical"]

    # Categoricals: one-hot, handle unknown values gracefully (for val/test)
    ohe = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        drop=None,
    )
    ohe.fit(train[cat_cols].astype(str))
    transformers["onehot_encoder"] = ohe
    transformers["categorical_columns"] = cat_cols

    # Numerical: standard scaling
    scaler = StandardScaler()
    scaler.fit(train[num_cols].astype(float))
    transformers["standard_scaler"] = scaler
    transformers["numerical_columns"] = num_cols

    print(f"[fit] OneHotEncoder on {len(cat_cols)} categorical columns (train only)")
    print(f"[fit] StandardScaler on {len(num_cols)} numerical columns (train only)")
    return transformers


def transform_partition(df: pd.DataFrame,
                        transformers: dict[str, Any],
                        columns: dict[str, list[str]]) -> pd.DataFrame:
    """
    Apply fitted transformers to a partition. Returns a dataframe with:
      - metadata columns (id, group_hash, target)
      - scaled numerical features
      - one-hot encoded categorical features
    """
    meta = df[META_COLUMNS].copy()
    num_cols = columns["numerical"]
    cat_cols = columns["categorical"]

    scaled = transformers["standard_scaler"].transform(df[num_cols].astype(float))
    scaled_df = pd.DataFrame(scaled, columns=[f"{c}__scaled" for c in num_cols],
                             index=df.index)

    encoded = transformers["onehot_encoder"].transform(df[cat_cols].astype(str))
    feature_names = transformers["onehot_encoder"].get_feature_names_out(cat_cols)
    encoded_df = pd.DataFrame(encoded, columns=feature_names, index=df.index)

    result = pd.concat([meta, scaled_df, encoded_df], axis=1)
    return result


def save_processed(parts: dict[str, pd.DataFrame],
                   encoded_parts: dict[str, pd.DataFrame],
                   transformers: dict[str, Any],
                   columns: dict[str, list[str]],
                   derived_cols: list[str]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TRANSFORMERS_DIR.mkdir(parents=True, exist_ok=True)

    # Save clean processed data (original + derived features, no encoding/scaling)
    for name, df in parts.items():
        path = PROCESSED_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"[save] {path}  ({df.shape[0]:,} rows x {df.shape[1]} cols)")

    # Save encoded + scaled data ready for modeling
    for name, df in encoded_parts.items():
        path = PROCESSED_DIR / f"{name}_encoded.csv"
        df.to_csv(path, index=False)
        print(f"[save] {path}  ({df.shape[0]:,} rows x {df.shape[1]} cols)")

    # Save fitted transformers (fit on train only)
    with open(TRANSFORMERS_DIR / "onehot_encoder.pkl", "wb") as f:
        pickle.dump(transformers["onehot_encoder"], f)
    with open(TRANSFORMERS_DIR / "standard_scaler.pkl", "wb") as f:
        pickle.dump(transformers["standard_scaler"], f)

    # Save feature lists
    feature_lists = {
        "target_column": TARGET_COL,
        "id_column": ID_COL,
        "group_hash_column": "group_hash",
        "metadata_columns": META_COLUMNS,
        "numerical_columns": columns["numerical"],
        "categorical_columns": columns["categorical"],
        "derived_columns": derived_cols,
        "raw_numerical_columns": NUMERIC_RAW,
        "raw_categorical_columns": CATEGORICAL_RAW,
        "pay_status_columns": PAY_STATUS_COLS,
        "bill_columns": BILL_COLS,
        "payment_columns": PAY_AMT_COLS,
        "month_labels": MONTH_LABELS,
    }
    with open(PROCESSED_DIR / "feature_lists.json", "w") as f:
        json.dump(feature_lists, f, indent=2)

    print(f"[save] {TRANSFORMERS_DIR}/onehot_encoder.pkl")
    print(f"[save] {TRANSFORMERS_DIR}/standard_scaler.pkl")
    print(f"[save] {PROCESSED_DIR}/feature_lists.json")


def verify_partitions(parts: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """
    Verify: no group crosses partitions, both classes in each partition,
    ID/target excluded from feature lists, class balance reasonable.
    """
    all_hashes = {name: set(df["group_hash"]) for name, df in parts.items()}
    names = list(parts.keys())

    # No group crossing
    crossings = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = all_hashes[names[i]] & all_hashes[names[j]]
            if overlap:
                crossings.append({names[i]: len(overlap), names[j]: len(overlap)})

    # Class distribution per partition
    class_dist = {}
    for name, df in parts.items():
        vc = df[TARGET_COL].value_counts().sort_index()
        class_dist[name] = {
            "total": int(len(df)),
            "non_default_0": int(vc.get(0, 0)),
            "default_1": int(vc.get(1, 0)),
            "default_pct": round(100 * vc.get(1, 0) / len(df), 4),
        }

    # Both classes present
    both_classes = {
        name: (dist["non_default_0"] > 0 and dist["default_1"] > 0)
        for name, dist in class_dist.items()
    }

    # ID not in feature lists (checked externally via feature_lists.json)
    id_in_features = False  # enforced by construction

    report = {
        "split_strategy": "70/15/15 stratified grouped by feature-profile hash",
        "fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "group_crossing_detected": len(crossings) > 0,
        "crossing_details": crossings,
        "class_distribution": class_dist,
        "both_classes_in_every_partition": both_classes,
        "all_both_classes": all(both_classes.values()),
        "id_excluded_from_features": not id_in_features,
        "total_groups": len(set().union(*all_hashes.values())),
        "groups_per_partition": {name: len(s) for name, s in all_hashes.items()},
    }
    return report


def main() -> int:
    print("=" * 70)
    print("Phase 2 - Data Preparation and Evaluation Preparation")
    print("=" * 70)

    verify_integrity()
    df = load_data()

    # Approved decision: keep all rows, including duplicates
    print(f"[rows] Total rows kept: {len(df):,} (no rows dropped)")

    # Group hash (excludes ID and target)
    df["group_hash"] = compute_group_hash(df)
    n_groups = df["group_hash"].nunique()
    n_dup_groups = (df.groupby("group_hash").size() > 1).sum()
    print(f"[groups] Unique feature-profile groups: {n_groups:,}")
    print(f"[groups] Groups with >1 member (duplicate profiles): {n_dup_groups}")

    # Derived features
    df = create_derived_features(df)
    derived_cols = [c for c in df.columns
                    if c not in list(df.columns)[:0]
                    and c not in (
                        ID_COL, TARGET_COL, "group_hash"
                    )
                    and c not in NUMERIC_RAW + CATEGORICAL_RAW]
    print(f"[derived] {len(derived_cols)} derived features created")

    # Identify numerical vs categorical
    columns = identify_columns(df)
    print(f"[columns] Numerical: {len(columns['numerical'])}")
    print(f"[columns] Categorical: {len(columns['categorical'])}")

    # Split 70/15/15 stratified grouped
    parts = stratified_grouped_split(df)

    # Fit transformers on TRAIN ONLY
    transformers = fit_transformers(parts["train"], columns)

    # Transform all partitions
    encoded_parts = {
        name: transform_partition(dfp, transformers, columns)
        for name, dfp in parts.items()
    }

    # Save everything
    save_processed(parts, encoded_parts, transformers, columns, derived_cols)

    # Verify partitions and save report
    part_report = verify_partitions(parts)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PARTITION_REPORT.write_text(json.dumps(part_report, indent=2), encoding="utf-8")

    print()
    print("=" * 70)
    print("Partition verification:")
    print(f"  Group crossing detected: {part_report['group_crossing_detected']}")
    print(f"  Both classes in every partition: {part_report['all_both_classes']}")
    for name, dist in part_report["class_distribution"].items():
        print(f"  {name:12s}: {dist['total']:,} rows, "
              f"default={dist['default_1']:,} ({dist['default_pct']}%)")
    print(f"  ID excluded from model features: {part_report['id_excluded_from_features']}")
    print("=" * 70)
    print(f"Partition report: {PARTITION_REPORT}")
    print()
    print("Phase 2 data preparation COMPLETE. No models trained.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

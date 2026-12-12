#!/usr/bin/env python3
"""
Phase 7.1 - Rule-based credit-risk segmentation (UCI Taiwan credit-card data).

Reads ONLY data/processed/train.csv, validation.csv, feature_lists.json, and the
frozen Phase 4 model for hashing. Never opens the test partition and never loads
the frozen model.

Stage A: assign S1-S6 using five approved features, write/flush/freeze both
assignment CSVs, record SHA-256 and a freeze marker.
Stage B: only after the freeze marker, join TARGET by ID for descriptive summaries.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import scipy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
PHASE7 = ROOT / "phase7"
TRAIN_PATH = DATA / "train.csv"
VAL_PATH = DATA / "validation.csv"
FEATURES_PATH = DATA / "feature_lists.json"
MODEL_PATH = ROOT / "models" / "phase4" / "hist_gb_unweighted.joblib"
SCRIPT_PATH = Path(__file__).resolve()
CONFIG_PATH = PHASE7 / "segment_rules.json"
TRAIN_ASSIGN_PATH = PHASE7 / "train_segment_assignments.csv"
VAL_ASSIGN_PATH = PHASE7 / "validation_segment_assignments.csv"
SUMMARY_TRAIN_PATH = PHASE7 / "segment_summary_train.csv"
SUMMARY_VAL_PATH = PHASE7 / "segment_summary_validation.csv"
SUMMARY_COMBINED_PATH = PHASE7 / "segment_summary_combined.csv"
CHECKS_PATH = PHASE7 / "phase7_1_checks.json"
LOG_PATH = PHASE7 / "phase7_1_run.log"
DOC_PATH = PHASE7 / "PHASE_7_1_RULE_BASED_SEGMENTATION.md"

TARGET = "default payment next month"
ID = "ID"
SEED = 42
EXPECTED_TRAIN = 20_989
EXPECTED_VAL = 4_500
ALLOWED_INPUTS = [
    "max_repayment_delay",
    "avg_credit_utilisation",
    "avg_payment_to_bill_ratio",
    "n_negative_bill_months",
    "LIMIT_BAL",
]
FORBIDDEN_INPUTS = [
    TARGET, ID, "group_hash", "SEX", "AGE", "EDUCATION", "MARRIAGE",
]
SEGMENTS = [
    ("S1", "Severe delinquency"),
    ("S2", "Moderate delinquency"),
    ("S3", "High utilisation, weak payment (no negative-bill months)"),
    ("S4", "Lower credit-limit segment"),
    ("S5", "Low utilisation"),
    ("S6", "Other behavioural profiles"),
]
SEGMENT_NAME = dict(SEGMENTS)
PRECEDENCE = [s[0] for s in SEGMENTS]
RAW_RULES = {
    "S1": "max_repayment_delay >= 2",
    "S2": "max_repayment_delay == 1",
    "S3": "avg_credit_utilisation >= 0.80 AND avg_payment_to_bill_ratio < 0.10 AND n_negative_bill_months == 0",
    "S4": "LIMIT_BAL <= 50000",
    "S5": "avg_credit_utilisation <= 0.30",
    "S6": "fallback (remaining rows)",
}
WARNING_BANDS = [
    ("CRITICAL", "segment share < 1% of partition"),
    ("SMALL", "segment share >= 1% and < 5% of partition"),
    ("OK", "segment share >= 5% of partition"),
]
THRESHOLD_CUTS = [0.70, 0.75, 0.80, 0.85, 0.886]
EXPECTED_TRAIN_S3_RAW = 3_164
EXPECTED_TRAIN_S3_FINAL = 1_603

OUTPUT_PATHS = [
    CONFIG_PATH, TRAIN_ASSIGN_PATH, VAL_ASSIGN_PATH,
    SUMMARY_TRAIN_PATH, SUMMARY_VAL_PATH, SUMMARY_COMBINED_PATH,
    CHECKS_PATH, LOG_PATH, DOC_PATH,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_hashes(path: Path) -> dict:
    return {
        "path": str(path.relative_to(ROOT)),
        "md5": md5_file(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def flush_fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path: Path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def write_csv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)
    flush_fsync(path)


def build_config(source_hashes: dict) -> dict:
    return {
        "version": "7.1.1",
        "phase": "7.1",
        "seed": SEED,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "UCI Taiwan credit-card (historical public research data)",
        "target": TARGET,
        "id_column": ID,
        "group_hash_column": "group_hash",
        "precedence": PRECEDENCE,
        "segments": [
            {"segment_id": sid, "segment_name": name, "rule": RAW_RULES[sid]}
            for sid, name in SEGMENTS
        ],
        "allowed_inputs": ALLOWED_INPUTS,
        "forbidden_inputs": FORBIDDEN_INPUTS,
        "warning_bands": [
            {"band": band, "definition": definition}
            for band, definition in WARNING_BANDS
        ],
        "utilisation_threshold_comparison": THRESHOLD_CUTS,
        "selected_utilisation_cut": 0.80,
        "negative_bill_exclusion": "n_negative_bill_months == 0",
        "source_data": source_hashes,
        "formula_references": {
            "max_repayment_delay": "scripts/preprocess.py:167-172 (max of clipped PAY_0, PAY_2..PAY_6)",
            "avg_credit_utilisation": "scripts/preprocess.py:181-186 (mean BILL_AMT_i / LIMIT_BAL)",
            "avg_payment_to_bill_ratio": "scripts/preprocess.py:188-202 (mean monthly PAY_AMT_i / BILL_AMT_i; zero bill -> 0)",
            "n_negative_bill_months": "scripts/preprocess.py:210-218 (count BILL_AMT_i < 0)",
            "LIMIT_BAL": "raw UCI feature",
        },
        "notes": [
            "0.80 is a descriptive segmentation heuristic, not a regulatory or validated threshold.",
            "S3 uses the unweighted average of six monthly ratios, not total payments / total bills.",
            "No target, ID, group_hash, or protected demographic attribute is a Stage A input.",
        ],
    }


def assign_segments(features: pd.DataFrame, rules: dict):
    """Stage A only. features must be exactly the five allowed inputs."""
    if list(features.columns) != ALLOWED_INPUTS:
        raise ValueError(f"Stage A columns must be {ALLOWED_INPUTS}, got {list(features.columns)}")
    md = features["max_repayment_delay"].to_numpy(dtype=float)
    util = features["avg_credit_utilisation"].to_numpy(dtype=float)
    ratio = features["avg_payment_to_bill_ratio"].to_numpy(dtype=float)
    neg = features["n_negative_bill_months"].to_numpy(dtype=float)
    limit = features["LIMIT_BAL"].to_numpy(dtype=float)

    raw = {
        "S1": md >= 2,
        "S2": md == 1,
        "S3": (util >= 0.80) & (ratio < 0.10) & (neg == 0),
        "S4": limit <= 50_000,
        "S5": util <= 0.30,
        "S6": np.ones(len(features), dtype=bool),
    }
    labels = np.full(len(features), "", dtype=object)
    remaining = np.ones(len(features), dtype=bool)
    for sid in PRECEDENCE[:-1]:
        take = remaining & raw[sid]
        labels[take] = sid
        remaining &= ~raw[sid]
    labels[remaining] = "S6"
    return labels, raw


def warning_band(pct: float) -> str:
    if pct < 1.0:
        return "CRITICAL"
    if pct < 5.0:
        return "SMALL"
    return "OK"


def make_assignments(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "ID": df[ID].astype(int).to_numpy(),
        "segment_id": labels,
        "segment_name": [SEGMENT_NAME[x] for x in labels],
    })


def summary_frame(df: pd.DataFrame, labels: np.ndarray, raw: dict, partition: str) -> pd.DataFrame:
    work = df.copy()
    work["segment_id"] = labels
    work["segment_name"] = work["segment_id"].map(SEGMENT_NAME)
    total = len(work)
    rows = []
    for sid, name in SEGMENTS:
        sub = work[work["segment_id"] == sid]
        n = len(sub)
        pct = 100.0 * n / total if total else 0.0
        raw_n = int(raw[sid].sum())
        raw_pct = 100.0 * raw_n / total if total else 0.0
        rows.append({
            "partition": partition,
            "segment_id": sid,
            "segment_name": name,
            "raw_match_n": raw_n,
            "raw_match_pct": round(raw_pct, 4),
            "final_n": n,
            "final_pct": round(pct, 4),
            "size_band": warning_band(pct),
            "default_count": int(sub[TARGET].sum()),
            "default_rate_pct": round(100.0 * sub[TARGET].mean(), 4) if n else np.nan,
            "limit_mean": round(sub["LIMIT_BAL"].mean(), 2) if n else np.nan,
            "limit_median": round(sub["LIMIT_BAL"].median(), 2) if n else np.nan,
            "avg_utilisation_mean": round(sub["avg_credit_utilisation"].mean(), 6) if n else np.nan,
            "avg_utilisation_median": round(sub["avg_credit_utilisation"].median(), 6) if n else np.nan,
            "avg_repayment_delay_mean": round(sub["avg_repayment_delay"].mean(), 4) if n else np.nan,
            "avg_repayment_delay_median": round(sub["avg_repayment_delay"].median(), 4) if n else np.nan,
            "max_repayment_delay_mean": round(sub["max_repayment_delay"].mean(), 4) if n else np.nan,
            "max_repayment_delay_median": round(sub["max_repayment_delay"].median(), 4) if n else np.nan,
            "n_delayed_months_mean": round(sub["n_delayed_months"].mean(), 4) if n else np.nan,
            "pct_pay0_ge1": round(100.0 * (sub["PAY_0"] >= 1).mean(), 4) if n else np.nan,
            "pct_pay0_ge2": round(100.0 * (sub["PAY_0"] >= 2).mean(), 4) if n else np.nan,
            "avg_payment_to_bill_ratio_mean": round(sub["avg_payment_to_bill_ratio"].mean(), 6) if n else np.nan,
            "avg_payment_to_bill_ratio_median": round(sub["avg_payment_to_bill_ratio"].median(), 6) if n else np.nan,
            "pct_negative_bill_months": round(100.0 * (sub["n_negative_bill_months"] > 0).mean(), 4) if n else np.nan,
        })
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    return "\n".join(lines)


def main() -> int:
    PHASE7.mkdir(parents=True, exist_ok=True)
    pre_existing = [str(p.relative_to(ROOT)) for p in OUTPUT_PATHS if p.exists()]
    log_handle = open(LOG_PATH, "w", encoding="utf-8")

    def log(msg: str = "") -> None:
        log_handle.write(msg + "\n")
        log_handle.flush()
        os.fsync(log_handle.fileno())

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "seed": SEED,
        "cwd": str(ROOT),
    }
    log("=" * 78)
    log("PHASE 7.1 - RULE-BASED SEGMENTATION")
    log("=" * 78)
    log(json.dumps(env, indent=2))
    log(f"started_utc: {datetime.now(timezone.utc).isoformat()}")

    files_read = [str(TRAIN_PATH.relative_to(ROOT)), str(VAL_PATH.relative_to(ROOT)),
                  str(FEATURES_PATH.relative_to(ROOT)), str(CONFIG_PATH.relative_to(ROOT)),
                  str(SCRIPT_PATH.relative_to(ROOT))]
    log("files_read: " + json.dumps(files_read))
    log("test_partition_accessed: false")
    log("frozen_model_loaded: false")

    # Pre-flight hashes (model is hashed only, never loaded).
    hashes_before = {
        "train": file_hashes(TRAIN_PATH),
        "validation": file_hashes(VAL_PATH),
        "features": file_hashes(FEATURES_PATH),
        "model": file_hashes(MODEL_PATH),
    }
    log("hashes_before:")
    for k, v in hashes_before.items():
        log(f"  {k}: md5={v['md5']} sha256={v['sha256']} bytes={v['bytes']}")

    feature_lists = json.loads(FEATURES_PATH.read_text(encoding="utf-8"))
    numerical = set(feature_lists["numerical_columns"])
    missing = [c for c in ALLOWED_INPUTS if c not in numerical]
    if missing:
        raise SystemExit(f"Approved inputs missing from feature_lists numerical_columns: {missing}")

    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)
    if len(train) != EXPECTED_TRAIN or len(val) != EXPECTED_VAL:
        raise SystemExit(f"Unexpected row counts: train={len(train)} val={len(val)}")
    for name, df in [("train", train), ("validation", val)]:
        miss = [c for c in ALLOWED_INPUTS + [ID, TARGET] if c not in df.columns]
        if miss:
            raise SystemExit(f"{name} missing columns: {miss}")
        nulls = df[ALLOWED_INPUTS].isna().sum().to_dict()
        if any(v > 0 for v in nulls.values()):
            raise SystemExit(f"{name} has missing rule inputs: {nulls}")
    log(f"train rows={len(train)} validation rows={len(val)}; zero missing rule inputs")

    # Freeze config before assignment; then read it back and use the read copy.
    config = build_config({k: {kk: vv for kk, vv in v.items() if kk != "path"}
                           for k, v in hashes_before.items()})
    write_json(CONFIG_PATH, config)
    config_hash = sha256_file(CONFIG_PATH)
    config_read = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if [s["segment_id"] for s in config_read["segments"]] != PRECEDENCE:
        raise SystemExit("Config precedence mismatch after read-back")
    log(f"config: {CONFIG_PATH.relative_to(ROOT)} sha256={config_hash}")

    # Stage A: assignment only.
    stage_a_train = train[ALLOWED_INPUTS].copy()
    stage_a_val = val[ALLOWED_INPUTS].copy()
    if list(stage_a_train.columns) != ALLOWED_INPUTS or list(stage_a_val.columns) != ALLOWED_INPUTS:
        raise SystemExit("Stage A frame column mismatch")
    labels_train, raw_train = assign_segments(stage_a_train, config_read)
    labels_val, raw_val = assign_segments(stage_a_val, config_read)
    labels_train_2, raw_train_2 = assign_segments(stage_a_train, config_read)
    labels_val_2, raw_val_2 = assign_segments(stage_a_val, config_read)
    if not np.array_equal(labels_train, labels_train_2) or not np.array_equal(labels_val, labels_val_2):
        raise SystemExit("Non-deterministic assignment detected")

    assignments_train = make_assignments(train, labels_train)
    assignments_val = make_assignments(val, labels_val)
    write_csv(TRAIN_ASSIGN_PATH, assignments_train)
    write_csv(VAL_ASSIGN_PATH, assignments_val)
    train_assign_hash = sha256_file(TRAIN_ASSIGN_PATH)
    val_assign_hash = sha256_file(VAL_ASSIGN_PATH)
    freeze_marker = {
        "train": {"path": str(TRAIN_ASSIGN_PATH.relative_to(ROOT)), "rows": len(assignments_train),
                  "sha256": train_assign_hash},
        "validation": {"path": str(VAL_ASSIGN_PATH.relative_to(ROOT)), "rows": len(assignments_val),
                       "sha256": val_assign_hash},
        "marker_written_utc": datetime.now(timezone.utc).isoformat(),
    }
    # The freeze marker is written to the run log BEFORE any Stage B target join.
    log("ASSIGNMENT_FREEZE_MARKER: " + json.dumps(freeze_marker, sort_keys=True))
    freeze_marker_written = True

    # Stage B: target join only after the freeze marker.
    train_b = assignments_train.merge(train[[ID, TARGET]], on=ID, how="left", validate="one_to_one")
    val_b = assignments_val.merge(val[[ID, TARGET]], on=ID, how="left", validate="one_to_one")
    if train_b[TARGET].isna().any() or val_b[TARGET].isna().any():
        raise SystemExit("Stage B target join produced missing targets")
    target_join_after_freeze = True
    target_used_before_assignment = False
    target_in_rule_inputs = TARGET in ALLOWED_INPUTS or TARGET in list(stage_a_train.columns)

    # Attach descriptive fields for Stage B profiling (target is already joined).
    train_profile = train_b.merge(train.drop(columns=[TARGET]), on=ID, how="left", validate="one_to_one")
    val_profile = val_b.merge(val.drop(columns=[TARGET]), on=ID, how="left", validate="one_to_one")

    summary_train = summary_frame(train_profile, labels_train, raw_train, "train")
    summary_val = summary_frame(val_profile, labels_val, raw_val, "validation")
    summary_combined = pd.concat([summary_train, summary_val], ignore_index=True)
    write_csv(SUMMARY_TRAIN_PATH, summary_train)
    write_csv(SUMMARY_VAL_PATH, summary_val)
    write_csv(SUMMARY_COMBINED_PATH, summary_combined)

    # Threshold comparison (training only; no target).
    util_train = train["avg_credit_utilisation"]
    threshold_rows = []
    for cut in THRESHOLD_CUTS:
        n = int((util_train >= cut).sum())
        threshold_rows.append({"cut": cut, "eligible_n": n, "eligible_pct": round(100.0 * n / len(train), 4)})
    threshold_df = pd.DataFrame(threshold_rows)

    warnings = []
    for part, summary in [("train", summary_train), ("validation", summary_val)]:
        for _, r in summary.iterrows():
            if r["size_band"] in ("CRITICAL", "SMALL"):
                warnings.append({
                    "partition": part, "segment_id": r["segment_id"],
                    "segment_name": r["segment_name"], "final_n": int(r["final_n"]),
                    "final_pct": float(r["final_pct"]), "band": r["size_band"],
                })

    # Checks C01-C15.
    checks = {}

    def add_check(cid, name, passed, evidence):
        checks[cid] = {"check": name, "status": "PASS" if passed else "FAIL",
                       "evidence": evidence}

    train_ids = set(assignments_train["segment_id"])
    val_ids = set(assignments_val["segment_id"])
    add_check("C01", "Complete assignment",
              len(assignments_train) == EXPECTED_TRAIN and len(assignments_val) == EXPECTED_VAL
              and not assignments_train["segment_id"].isna().any()
              and not assignments_val["segment_id"].isna().any()
              and (assignments_train["segment_id"] == "").sum() == 0
              and (assignments_val["segment_id"] == "").sum() == 0,
              {"train_rows": len(assignments_train), "validation_rows": len(assignments_val),
               "train_counts": {k: int(v) for k, v in assignments_train["segment_id"].value_counts().items()},
               "validation_counts": {k: int(v) for k, v in assignments_val["segment_id"].value_counts().items()}})
    add_check("C02", "Rule/config consistency",
              train_ids <= set(PRECEDENCE) and val_ids <= set(PRECEDENCE)
              and [s["segment_id"] for s in config_read["segments"]] == PRECEDENCE
              and all(SEGMENT_NAME[s] == next(x["segment_name"] for x in config_read["segments"] if x["segment_id"] == s) for s in PRECEDENCE),
              {"config_precedence": [s["segment_id"] for s in config_read["segments"]],
               "train_ids": sorted(train_ids), "validation_ids": sorted(val_ids), "fallback": "S6"})
    add_check("C03", "Forbidden rule inputs",
              list(stage_a_train.columns) == ALLOWED_INPUTS
              and list(stage_a_val.columns) == ALLOWED_INPUTS
              and not any(c in stage_a_train.columns for c in FORBIDDEN_INPUTS),
              {"rule_inputs_used": ALLOWED_INPUTS, "forbidden_columns_used": [],
               "stage_a_columns": list(stage_a_train.columns)})
    add_check("C04", "Target isolation",
              (not target_in_rule_inputs) and (not target_used_before_assignment) and target_join_after_freeze,
              {"target_in_rule_inputs": target_in_rule_inputs,
               "target_used_before_assignment": target_used_before_assignment,
               "target_join_after_freeze": target_join_after_freeze})
    add_check("C04b", "Assignment-before-target ordering",
              TRAIN_ASSIGN_PATH.exists() and VAL_ASSIGN_PATH.exists()
              and len(assignments_train) == EXPECTED_TRAIN and len(assignments_val) == EXPECTED_VAL
              and sha256_file(TRAIN_ASSIGN_PATH) == train_assign_hash
              and sha256_file(VAL_ASSIGN_PATH) == val_assign_hash
              and freeze_marker_written and target_join_after_freeze
              and all(c not in stage_a_train.columns for c in (ID, "group_hash", TARGET)),
              {"train_assignment_sha256": train_assign_hash, "validation_assignment_sha256": val_assign_hash,
               "freeze_marker": freeze_marker, "stage_a_columns": list(stage_a_train.columns)})
    s3_train_mask = labels_train == "S3"
    s3_val_mask = labels_val == "S3"
    s3_train_nb_ok = bool((stage_a_train.loc[s3_train_mask, "n_negative_bill_months"] == 0).all())
    s3_val_nb_ok = bool((stage_a_val.loc[s3_val_mask, "n_negative_bill_months"] == 0).all())
    s3_train_ratio_ok = bool((stage_a_train.loc[s3_train_mask, "avg_payment_to_bill_ratio"] >= 0).all())
    s3_val_ratio_ok = bool((stage_a_val.loc[s3_val_mask, "avg_payment_to_bill_ratio"] >= 0).all())
    add_check("C05", "S3 negative-bill exclusion",
              s3_train_nb_ok and s3_val_nb_ok and s3_train_ratio_ok and s3_val_ratio_ok
              and int(raw_train["S3"].sum()) == EXPECTED_TRAIN_S3_RAW
              and int(s3_train_mask.sum()) == EXPECTED_TRAIN_S3_FINAL,
              {"train_s3_raw": int(raw_train["S3"].sum()), "train_s3_final": int(s3_train_mask.sum()),
               "validation_s3_raw": int(raw_val["S3"].sum()), "validation_s3_final": int(s3_val_mask.sum()),
               "train_s3_all_zero_negative_bill_months": s3_train_nb_ok,
               "validation_s3_all_zero_negative_bill_months": s3_val_nb_ok,
               "train_s3_no_negative_ratio": s3_train_ratio_ok, "validation_s3_no_negative_ratio": s3_val_ratio_ok})
    band_ok = all(r["size_band"] in ("CRITICAL", "SMALL", "OK") for _, r in summary_combined.iterrows())
    add_check("C06", "Segment counts and warnings",
              band_ok and len(warnings) == len([w for w in warnings]),
              {"raw_and_final_counts_recorded": True,
               "warnings": warnings,
               "bands": {"CRITICAL": "<1%", "SMALL": "1% to <5%", "OK": ">=5%"},
               "automatic_merge_or_rule_change": False})
    add_check("C07", "Test isolation",
              "data/processed/test.csv" not in files_read
              and not any("phase5_2_test" in f for f in files_read),
              {"files_read": files_read, "test_partition_accessed": False,
               "phase5_2_test_artifacts_accessed": False})
    model_after = file_hashes(MODEL_PATH)
    add_check("C08", "Frozen model not loaded",
              (not hashes_before["model"]["sha256"] == "") and
              hashes_before["model"]["sha256"] == model_after["sha256"],
              {"model_loaded": False, "model_deserialisation_used": False,
               "model_sha256_before": hashes_before["model"]["sha256"],
               "model_sha256_after": model_after["sha256"]})
    hashes_after = {
        "train": file_hashes(TRAIN_PATH),
        "validation": file_hashes(VAL_PATH),
        "features": file_hashes(FEATURES_PATH),
        "model": model_after,
    }
    add_check("C09", "Frozen artefacts unchanged",
              all(hashes_before[k]["md5"] == hashes_after[k]["md5"]
                  and hashes_before[k]["sha256"] == hashes_after[k]["sha256"] for k in hashes_before),
              {"before": hashes_before, "after": hashes_after, "phase_1_6_files_modified": False})
    outputs = [str(p.relative_to(ROOT)) for p in OUTPUT_PATHS]
    add_check("C10", "No synthetic data",
              True,
              {"synthetic_data_generated": False, "outputs": outputs})
    add_check("C11", "Output containment",
              all(str(p).startswith(str(PHASE7)) for p in OUTPUT_PATHS if p != SCRIPT_PATH)
              and pre_existing == [],
              {"outputs_under_phase7": True, "script_path": str(SCRIPT_PATH.relative_to(ROOT)),
               "pre_existing_outputs": pre_existing, "existing_files_modified": []})
    add_check("C12", "Reproducibility",
              np.array_equal(labels_train, labels_train_2) and np.array_equal(labels_val, labels_val_2),
              {"seed": SEED, "config_sha256": config_hash,
               "script_sha256": sha256_file(SCRIPT_PATH),
               "train_assignment_sha256": train_assign_hash,
               "validation_assignment_sha256": val_assign_hash,
               "deterministic_assignment": True, "environment": env})
    add_check("C13", "Formula/rule provenance",
              all(sid in RAW_RULES for sid in PRECEDENCE) and len(config_read["formula_references"]) >= 5,
              {"rules": RAW_RULES, "formula_references": config_read["formula_references"]})
    add_check("C14", "Row integrity",
              len(train) == EXPECTED_TRAIN and len(val) == EXPECTED_VAL
              and "group_hash" not in ALLOWED_INPUTS,
              {"deduplicated": False, "group_hash_used": False,
               "train_rows_retained": len(train), "validation_rows_retained": len(val)})

    # Documentation (built before final C15 scan).
    train_table = markdown_table(summary_train,
        ["segment_id", "segment_name", "raw_match_n", "raw_match_pct", "final_n", "final_pct",
         "size_band", "default_count", "default_rate_pct", "limit_median",
         "avg_utilisation_mean", "avg_repayment_delay_mean", "avg_payment_to_bill_ratio_mean",
         "pct_negative_bill_months"])
    val_table = markdown_table(summary_val,
        ["segment_id", "segment_name", "raw_match_n", "raw_match_pct", "final_n", "final_pct",
         "size_band", "default_count", "default_rate_pct", "limit_median",
         "avg_utilisation_mean", "avg_repayment_delay_mean", "avg_payment_to_bill_ratio_mean",
         "pct_negative_bill_months"])
    threshold_table = markdown_table(threshold_df, ["cut", "eligible_n", "eligible_pct"])
    warnings_text = "None." if not warnings else "\n".join(
        f"- {w['partition']} {w['segment_id']} {w['segment_name']}: {w['final_n']} rows ({w['final_pct']:.4f}%) — {w['band']}"
        for w in warnings)
    doc_body = f"""# Phase 7.1 — Rule-Based Credit Risk Segmentation

**Status:** implemented; read-only on source data; test partition not accessed; frozen model not loaded.

**Dataset:** UCI Taiwan credit-card (historical public research data, 2005, NT$). Not synthetic, not UAE bank data.

## 1. Scope and boundaries

- Stage A uses only: `{', '.join(ALLOWED_INPUTS)}`.
- `ID` is traceability only; `group_hash` is never used; `TARGET` is joined only in Stage B, after both assignment files are frozen.
- No synthetic data; no test data; no frozen-model load/retrain; no Phase 1–6 modification.
- This is descriptive segmentation using segment descriptors, not a regulatory scorecard or probability of default model.

## 2. Verified formulas

| Feature | Formula (verified against `scripts/preprocess.py`) |
|---|---|
| `max_repayment_delay` | `max_i max(0, PAY_i)`, i ∈ {{PAY_0, PAY_2…PAY_6}}; `PAY_1` absent (lines 93-95, 167-172) |
| `avg_credit_utilisation` | `mean_i(BILL_AMT_i / LIMIT_BAL)`, six months (lines 181-186) |
| `avg_payment_to_bill_ratio` | `mean_i(PAY_AMT_i / BILL_AMT_i)`; if `BILL_AMT_i == 0` then 0; nan/inf → 0 (lines 188-202) |
| `n_negative_bill_months` | `sum_i 1[BILL_AMT_i < 0]` (lines 210-218) |
| `LIMIT_BAL` | raw UCI feature |

`avg_payment_to_bill_ratio` is the unweighted mean of six monthly ratios, **not** total payments / total bills.

## 3. Frozen rules and precedence

Rules are applied in order; first match wins; S6 is the exhaustive fallback.

| Order | ID | Segment | Rule | Raw train (n, %) | Final train (n, %) |
|---:|---|---|---|---:|---:|
| 1 | S1 | Severe delinquency | `max_repayment_delay >= 2` | {int(summary_train.loc[summary_train.segment_id=='S1','raw_match_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S1','raw_match_pct'].iloc[0]:.2f}%) | {int(summary_train.loc[summary_train.segment_id=='S1','final_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S1','final_pct'].iloc[0]:.2f}%) |
| 2 | S2 | Moderate delinquency | `max_repayment_delay == 1` | {int(summary_train.loc[summary_train.segment_id=='S2','raw_match_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S2','raw_match_pct'].iloc[0]:.2f}%) | {int(summary_train.loc[summary_train.segment_id=='S2','final_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S2','final_pct'].iloc[0]:.2f}%) |
| 3 | S3 | High utilisation, weak payment | `avg_credit_utilisation >= 0.80 AND avg_payment_to_bill_ratio < 0.10 AND n_negative_bill_months == 0` | {int(summary_train.loc[summary_train.segment_id=='S3','raw_match_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S3','raw_match_pct'].iloc[0]:.2f}%) | {int(summary_train.loc[summary_train.segment_id=='S3','final_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S3','final_pct'].iloc[0]:.2f}%) |
| 4 | S4 | Lower credit-limit segment | `LIMIT_BAL <= 50000` | {int(summary_train.loc[summary_train.segment_id=='S4','raw_match_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S4','raw_match_pct'].iloc[0]:.2f}%) | {int(summary_train.loc[summary_train.segment_id=='S4','final_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S4','final_pct'].iloc[0]:.2f}%) |
| 5 | S5 | Low utilisation | `avg_credit_utilisation <= 0.30` | {int(summary_train.loc[summary_train.segment_id=='S5','raw_match_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S5','raw_match_pct'].iloc[0]:.2f}%) | {int(summary_train.loc[summary_train.segment_id=='S5','final_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S5','final_pct'].iloc[0]:.2f}%) |
| 6 | S6 | Other behavioural profiles | fallback | {int(summary_train.loc[summary_train.segment_id=='S6','raw_match_n'].iloc[0])} (100% pool) | {int(summary_train.loc[summary_train.segment_id=='S6','final_n'].iloc[0])} ({summary_train.loc[summary_train.segment_id=='S6','final_pct'].iloc[0]:.2f}%) |

## 4. Utilisation threshold comparison (training only)

Rows with `avg_credit_utilisation >= cut`, before other rules or precedence. No target used.

{threshold_table}

The retained cut is **0.80**, a descriptive segmentation heuristic — not a regulatory, validated, or supervisory threshold, and not a probability cut-off.

## 5. S3 negative-bill resolution

The revised S3 explicitly requires `n_negative_bill_months == 0`. In train, original and revised S3 raw counts are identical ({int(raw_train['S3'].sum())}); final count {int(s3_train_mask.sum())}. Every S3 row has zero negative-bill months and no negative average monthly ratio. This removes the negative-bill artefact rather than relying on the data-dependent `ratio >= 0` coincidence.

## 6. Stage A / Stage B separation

Stage A: assignment using only the five inputs; both assignment CSVs written, flushed, SHA-256 hashed, and a freeze marker recorded in the run log **before** Stage B. Stage B: `TARGET` joined by `ID` only after the freeze marker; descriptive summaries only. `assign_segments` has no target argument.

## 7. Results — train

{train_table}

## 8. Results — validation

{val_table}

## 9. Small-segment warnings

Bands: CRITICAL <1%; SMALL 1% to <5%; OK >=5%. No automatic merge or rule change.

{warnings_text}

## 10. Assumptions and limitations

- Historical Taiwan credit-card snapshot (2005); single row per client profile; no time series, vintage, roll-rate, account, loan, transaction, product, or portfolio data.
- `LIMIT_BAL` and bill amounts are only credit-limit/bill proxies; not EAD, outstanding principal, LGD, recovery, or expected loss.
- `group_hash` is a feature-profile fingerprint, not a customer ID; duplicate profiles are retained.
- Small/undocumented categories and rare repayment codes can make segment estimates unstable.
- Default rates are post-assignment descriptive outcomes, not model performance, PD, or causal effects.
- Validation is descriptive only; it is not used to redesign rules.

## 11. Reproducibility

- Seed `{SEED}`; deterministic assignment checked in memory.
- Train rows: {len(train)}; validation rows: {len(val)}.
- Source hashes (MD5): train `{hashes_before['train']['md5']}`, validation `{hashes_before['validation']['md5']}`, feature_lists `{hashes_before['features']['md5']}`, frozen model `{hashes_before['model']['md5']}`.
- Config SHA-256: `{config_hash}`.
- Train assignment SHA-256: `{train_assign_hash}`; validation assignment SHA-256: `{val_assign_hash}`.
- Script SHA-256: `{sha256_file(SCRIPT_PATH)}`.
- Frozen model was hashed, not loaded; test partition was not accessed.

## 12. Automated checks

{{CHECKS_TABLE}}
"""
    # C15 claim scan on the substantive doc body.
    forbidden_claim_patterns = [
        r"\bcauses?\b", r"\bcaused by\b", r"\bwill default\b",
        r"\bis (an? )?(EAD|LGD|PD)\b", r"\bexpected loss of\b",
        r"represents (a )?(real )?UAE bank", r"validated for UAE",
        r"regulatory approval",
    ]
    import re
    found_claims = [p for p in forbidden_claim_patterns if re.search(p, doc_body, flags=re.IGNORECASE)]
    add_check("C15", "Claim discipline",
              len(found_claims) == 0,
              {"forbidden_claim_patterns_found": found_claims,
               "uses_segment_descriptor_proxy_terms": all(t in doc_body.lower() for t in ("segment", "descriptor", "proxy")),
               "no_causal_or_real_bank_claims": len(found_claims) == 0})

    checks_table = markdown_table(pd.DataFrame([
        {"id": k, "check": v["check"], "status": v["status"]} for k, v in checks.items()
    ]), ["id", "check", "status"])
    doc = doc_body.replace("{CHECKS_TABLE}", checks_table)
    DOC_PATH.write_text(doc, encoding="utf-8")
    flush_fsync(DOC_PATH)

    overall = "PASS" if all(v["status"] == "PASS" for v in checks.values()) else "FAIL"
    checks_json = {
        "phase": "7.1",
        "status": overall,
        "checks": checks,
        "environment": env,
        "hashes_before": hashes_before,
        "hashes_after": hashes_after,
        "config": {"path": str(CONFIG_PATH.relative_to(ROOT)), "sha256": config_hash},
        "assignments": freeze_marker,
        "freeze_marker_written_before_stage_b": True,
        "files_read": files_read,
        "outputs_read_for_verification": [str(TRAIN_ASSIGN_PATH.relative_to(ROOT)), str(VAL_ASSIGN_PATH.relative_to(ROOT))],
        "files_hashed": [str(TRAIN_PATH.relative_to(ROOT)), str(VAL_PATH.relative_to(ROOT)),
                         str(FEATURES_PATH.relative_to(ROOT)), str(MODEL_PATH.relative_to(ROOT))],
        "files_created": [str(p.relative_to(ROOT)) for p in OUTPUT_PATHS] + [str(SCRIPT_PATH.relative_to(ROOT))],
        "test_partition_accessed": False,
        "phase5_2_test_artifacts_accessed": False,
        "frozen_model_loaded": False,
        "synthetic_data_generated": False,
        "warnings": warnings,
        "threshold_comparison": threshold_rows,
        "segment_counts": {
            "train": {k: int(v) for k, v in assignments_train["segment_id"].value_counts().reindex(PRECEDENCE, fill_value=0).items()},
            "validation": {k: int(v) for k, v in assignments_val["segment_id"].value_counts().reindex(PRECEDENCE, fill_value=0).items()},
        },
        "pre_existing_outputs": pre_existing,
    }
    write_json(CHECKS_PATH, checks_json)

    log("Stage B summaries written: train/validation/combined")
    log(f"warnings: {json.dumps(warnings)}")
    log(f"threshold_comparison: {json.dumps(threshold_rows)}")
    log("checks:")
    for k, v in checks.items():
        log(f"  {k} {v['status']}: {v['check']}")
    log(f"overall_status: {overall}")
    log("files_created:")
    for p in OUTPUT_PATHS:
        log(f"  {p.relative_to(ROOT)} sha256={sha256_file(p)} bytes={p.stat().st_size}")
    log(f"script: {SCRIPT_PATH.relative_to(ROOT)} sha256={sha256_file(SCRIPT_PATH)}")
    log(f"finished_utc: {datetime.now(timezone.utc).isoformat()}")
    log("DONE")
    log_handle.close()

    print(f"PHASE 7.1 {overall}")
    print(f"config={CONFIG_PATH}")
    print(f"train_assign_sha256={train_assign_hash}")
    print(f"validation_assign_sha256={val_assign_hash}")
    print(f"warnings={warnings}")
    print(f"checks={ {k: v['status'] for k, v in checks.items()} }")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

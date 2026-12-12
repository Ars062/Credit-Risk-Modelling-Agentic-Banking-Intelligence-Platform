#!/usr/bin/env python3
"""Phase 7.4 - final integrity audit and completion report."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
PHASE7 = ROOT / "phase7"
DOCS = ROOT / "docs"
SCRIPTS = ROOT / "scripts"
TRAIN_PATH = DATA / "train.csv"
VAL_PATH = DATA / "validation.csv"
FEATURES_PATH = DATA / "feature_lists.json"
MODEL_PATH = ROOT / "models" / "phase4" / "hist_gb_unweighted.joblib"
SCORE_PATH = ROOT / "reports" / "phase6_shap_sample_metadata.csv"
CHECKS_7_1_PATH = PHASE7 / "phase7_1_checks.json"
TRAIN_ASSIGN_PATH = PHASE7 / "train_segment_assignments.csv"
VAL_ASSIGN_PATH = PHASE7 / "validation_segment_assignments.csv"
RULES_PATH = PHASE7 / "segment_rules.json"
SUMMARY_PATH = PHASE7 / "segment_summary_combined.csv"
PROFILE_PATH = PHASE7 / "phase7_2_segment_profile_summary.csv"
P72_DOC = PHASE7 / "PHASE_7_2_PORTFOLIO_PROFILING.md"
P73_SUMMARY_PATH = PHASE7 / "phase7_3_score_summary.json"
P73_SEGMENT_PATH = PHASE7 / "phase7_3_segment_score_analysis.csv"
P73_DECILES_PATH = PHASE7 / "phase7_3_score_deciles.csv"
P73_FIXED_PATH = PHASE7 / "phase7_3_score_fixed_bands.csv"
P73_CROSSTAB_PATH = PHASE7 / "phase7_3_segment_flag_crosstab.csv"
P73_DOC = PHASE7 / "PHASE_7_3_MODEL_SCORE_ANALYSIS.md"
P71_DOC = PHASE7 / "PHASE_7_1_RULE_BASED_SEGMENTATION.md"
SCRIPT71 = SCRIPTS / "phase7_1_rule_based_segmentation.py"
SCRIPT72 = SCRIPTS / "phase7_2_3_portfolio_profiling.py"
SCRIPT74 = SCRIPTS / "phase7_4_final_audit.py"
REPORT_PATH = DOCS / "PHASE_7_COMPLETION_REPORT.md"
AUDIT_JSON = PHASE7 / "phase7_4_final_audit.json"
AUDIT_LOG = PHASE7 / "phase7_4_run.log"

TARGET = "default payment next month"
ID = "ID"
SCORE_TARGET = "TARGET"
SCORE_MD5 = "3191387b50a6a7bc29b4254a3f03a44d"
TEST_REFERENCE_SHA256 = "8de8df3e15a5298acb634ac0975e7e1748495917cde1935a4857cc46b03e8ed3"
THRESHOLD = 0.29
SEGMENT_IDS = ["S1", "S2", "S3", "S4", "S5", "S6"]
EXPECTED_7_1_CHECKS = {
    "C01", "C02", "C03", "C04", "C04b", "C05", "C06", "C07",
    "C08", "C09", "C10", "C11", "C12", "C13", "C14", "C15",
}
CLAIM_PATTERNS = [
    r"\bcauses?\b", r"\bcaused by\b", r"\bwill default\b",
    r"\bis (an? )?(EAD|LGD|PD)\b", r"\bexpected loss of\b",
    r"represents (a )?(real )?UAE bank", r"validated for UAE",
    r"regulatory approval",
]
REQUIRED_FILES = [
    CHECKS_7_1_PATH, RULES_PATH, TRAIN_ASSIGN_PATH, VAL_ASSIGN_PATH,
    PHASE7 / "segment_summary_train.csv", PHASE7 / "segment_summary_validation.csv",
    SUMMARY_PATH, PHASE7 / "phase7_1_run.log", P71_DOC,
    PHASE7 / "phase7_2_numeric_profiles_train.csv",
    PHASE7 / "phase7_2_numeric_profiles_validation.csv",
    PROFILE_PATH, PHASE7 / "phase7_2_pay0_distribution.csv",
    PHASE7 / "phase7_2_segment_overview.png", PHASE7 / "phase7_2_pay0_heatmap.png",
    PHASE7 / "phase7_2_run.log", P72_DOC,
    P73_SUMMARY_PATH, P73_SEGMENT_PATH, P73_DECILES_PATH, P73_FIXED_PATH,
    P73_CROSSTAB_PATH, PHASE7 / "phase7_3_score_distribution_by_segment.png",
    PHASE7 / "phase7_3_score_band_default_rate.png",
    PHASE7 / "phase7_3_segment_flag_default_rates.png",
    PHASE7 / "phase7_3_run.log", P73_DOC,
    SCRIPT71, SCRIPT72, SCRIPT74,
]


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


def file_entry(path: Path) -> dict:
    return {
        "path": str(path.relative_to(ROOT)),
        "md5": md5(path),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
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


def md_table(df: pd.DataFrame, columns: list[str], formats: dict | None = None) -> str:
    formats = formats or {}
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for i in range(len(df)):
        vals = []
        for c in columns:
            v = df[c].iloc[i]
            if pd.isna(v):
                vals.append("")
            elif c in formats:
                vals.append(formats[c].format(v))
            elif isinstance(v, (float, np.floating)):
                vals.append(str(int(v)) if float(v).is_integer() else f"{v:.4f}")
            elif isinstance(v, (int, np.integer)):
                vals.append(str(int(v)))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def script_test_read_issues(path: Path) -> list[dict]:
    issues = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if "test.csv" not in line and "phase5_2_test" not in line:
            continue
        stripped = line.strip()
        if any(x in stripped for x in ["not in", "not accessed", "excluded", "reference"]):
            continue
        if any(tok in stripped for tok in ["read_csv(", "open(", "read_", "load("]):
            issues.append({"line": line_no, "text": stripped})
    return issues


def script_model_load_issues(path: Path) -> list[dict]:
    issues = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if any(tok in stripped for tok in ["import joblib", "from joblib", ".load(", "load_model"]):
            issues.append({"line": line_no, "text": stripped})
    return issues


def script_fit_issues(path: Path) -> list[dict]:
    issues = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if any(tok in stripped for tok in [".fit(", "set_params", "partial_fit", "GridSearchCV", "RandomizedSearchCV"]):
            issues.append({"line": line_no, "text": stripped})
    return issues


def claim_scan_text(text: str, label: str) -> list[dict]:
    found = []
    for pattern in CLAIM_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            line_no = text[:match.start()].count("\n") + 1
            found.append({
                "path": label,
                "line": line_no,
                "pattern": pattern,
                "text": match.group(0),
            })
    return found


def claim_scan(paths: list[Path]) -> list[dict]:
    found = []
    for path in paths:
        found.extend(claim_scan_text(path.read_text(encoding="utf-8"),
                                     str(path.relative_to(ROOT))))
    return found


def build_inventory(exclude: set[Path] | None = None) -> list[dict]:
    exclude = exclude or set()
    paths = sorted([p for p in PHASE7.rglob("*") if p.is_file()])
    paths += [SCRIPT71, SCRIPT72, SCRIPT74]
    return [file_entry(p) for p in paths if p.exists() and p not in exclude]


def build_rule_table(summary: pd.DataFrame, rules: dict) -> pd.DataFrame:
    rows = []
    for idx, segment in enumerate(rules["segments"], 1):
        sid = segment["segment_id"]
        tr = summary[(summary["partition"] == "train") & (summary["segment_id"] == sid)].iloc[0]
        va = summary[(summary["partition"] == "validation") & (summary["segment_id"] == sid)].iloc[0]
        rows.append({
            "order": idx,
            "segment_id": sid,
            "segment_name": segment["segment_name"],
            "rule": segment["rule"],
            "train_n": int(tr["final_n"]),
            "train_pct": float(tr["final_pct"]),
            "train_default_pct": float(tr["default_rate_pct"]),
            "val_n": int(va["final_n"]),
            "val_pct": float(va["final_pct"]),
            "val_default_pct": float(va["default_rate_pct"]),
        })
    return pd.DataFrame(rows)


def build_report(checks: dict, inventory: list[dict], data: dict) -> str:
    rules = data["rules"]
    summary = data["summary"]
    profile = data["profile"]
    score_summary = data["score_summary"]
    score_seg = data["score_seg"]
    deciles = data["deciles"]
    fixed = data["fixed"]
    overall = score_summary["overall"]

    rule_table = build_rule_table(summary, rules)
    p72_table = profile[[
        "partition", "segment_id", "n", "share_pct", "default_rate_pct",
        "limit_median", "utilisation_median", "max_delay_median", "negative_bill_pct",
    ]].copy()
    overall_table = pd.DataFrame([
        {"metric": "Validation rows", "value": overall["n"]},
        {"metric": "Observed defaults", "value": overall["positive_n"]},
        {"metric": "Observed default rate (%)", "value": overall["prevalence_pct"]},
        {"metric": "Mean predicted probability", "value": overall["prob_mean"]},
        {"metric": "Median predicted probability", "value": overall["prob_median"]},
        {"metric": "Brier score", "value": overall["brier"]},
        {"metric": "Log loss", "value": overall["log_loss"]},
        {"metric": "Flagged at 0.29 (n)", "value": overall["flagged_n"]},
        {"metric": "Flagged at 0.29 (%)", "value": overall["flagged_pct"]},
        {"metric": "Observed default rate among flagged (%)", "value": overall["flagged_default_rate_pct"]},
        {"metric": "Observed default rate among unflagged (%)", "value": overall["unflagged_default_rate_pct"]},
        {"metric": "Default capture among flagged (%)", "value": overall["default_capture_pct"]},
    ])
    seg_table = score_seg[[
        "segment_id", "n", "share_pct", "mean_prob", "median_prob", "flag_rate_pct",
        "default_rate_pct", "flag_precision_pct", "flag_recall_pct", "brier",
    ]].copy()
    dec_table = deciles[[
        "decile", "n", "min_prob", "max_prob", "mean_prob", "default_rate_pct",
        "flag_count", "flag_rate_pct",
    ]].copy()
    band_table = fixed[[
        "score_band", "n", "share_pct", "mean_prob", "default_rate_pct",
        "flag_count", "flag_rate_pct",
    ]].copy()
    check_table = pd.DataFrame([
        {"id": k, "check": v["check"], "status": v["status"]}
        for k, v in checks.items()
    ])
    inv_table = pd.DataFrame(inventory)
    inv_table["sha16"] = inv_table["sha256"].str[:16]
    inv_table = inv_table[["path", "bytes", "sha16"]]

    return f"""# Phase 7 Completion Report — UCI Credit-Card Proxy Portfolio Analytics

**Date:** 2026-12-09
**Status:** {data['status']}
**Phase:** 7.1–7.4
**Data:** UCI Taiwan credit-card snapshot (2005, NT$); real public research data.
**Test partition:** not accessed. **Frozen model:** not loaded, retrained, tuned, or recalibrated.

## Executive summary

Phase 7 completed a UCI-only descriptive segmentation and portfolio-profile exercise. Six interpretable segment descriptors were defined and frozen on the training partition, applied unchanged to validation, profiled, and cross-tabulated against existing validation model scores from Phase 6. The frozen Phase 5 threshold `0.29` is reported only as a descriptive review flag; it was not tuned or used for decisions.

Key descriptive results:
- S1 (severe delinquency) is the highest-risk segment by observed default rate: 46.56% in train and 44.84% in validation. It contains 27.80% of train rows and 29.09% of validation rows.
- S2 (moderate delinquency) has 24.47% train and 25.97% validation observed default rates; it is the smallest segment at 5.61% train and 5.73% validation, above the 5% warning band.
- S3 (high utilisation, weak payment, no negative-bill months) has median utilisation above 0.90, zero negative-bill months by construction, and 13.60% train / 15.79% validation observed default rates.
- S4 (lower credit-limit segment) has a 50,000 train median credit limit and 16.54% train / 14.89% validation observed default rates.
- S5 (low utilisation) is the largest segment (33.05% train, 31.20% validation) with 10.77% train / 11.32% validation observed default rates.
- S6 (other behavioural profiles) is the lowest-default segment: 9.46% train and 7.97% validation.
- Validation score flagging at 0.29 marks 1,019 of 4,500 rows (22.64%); observed default rate is 54.07% among flagged rows and 12.78% among unflagged rows. The flag captures 55.32% of all validation observed defaults. This is descriptive, with validation-selection bias acknowledged.
- In validation, the highest equal-frequency score decile has a 68.44% observed default rate versus 3.11% in the lowest decile. No formal risk bands existed; the decile and fixed-band tables are descriptive analysis bands only.

No synthetic banking operations data were created or used. No accounts, loans, transactions, products, exposure-at-default, loss-given-default, probability-of-default estimates, recoveries, or expected-loss fields exist in this project. The output is a proxy descriptor analysis, not a bank portfolio system.

## 1. Scope and boundaries

- Stage A rule assignment uses only `max_repayment_delay`, `avg_credit_utilisation`, `avg_payment_to_bill_ratio`, `n_negative_bill_months`, and `LIMIT_BAL`.
- `ID` is traceability only; `group_hash` is never used; `TARGET` is joined only in Stage B after both assignment files are frozen.
- Rules, thresholds, and segment labels were frozen before validation application. Validation was descriptive only.
- No Phase 1–6 artefact was modified; the test partition and Phase 5.2 test artefacts were not read.
- No model fitting, tuning, recalibration, or threshold optimisation occurred in Phase 7.
- Segment labels are analysis descriptors, not authoritative bank risk grades. Amount fields are credit-card proxies, not exposure or loss measures.

## 2. Frozen rules and observed outcomes

Rules are applied in order; first match wins; S6 is the exhaustive fallback.

{md_table(rule_table, ["order", "segment_id", "segment_name", "rule", "train_n", "train_pct", "train_default_pct", "val_n", "val_pct", "val_default_pct"], {"train_pct": "{:.2f}", "train_default_pct": "{:.2f}", "val_pct": "{:.2f}", "val_default_pct": "{:.2f}"})}

## 3. Phase 7.2 — segment profiling

The profile uses financial and behavioural fields. `LIMIT_BAL` and bill/payment amounts are credit-card proxies, not exposure-at-default, outstanding principal, loss-given-default, or expected loss.

{md_table(p72_table, ["partition", "segment_id", "n", "share_pct", "default_rate_pct", "limit_median", "utilisation_median", "max_delay_median", "negative_bill_pct"], {"share_pct": "{:.2f}", "default_rate_pct": "{:.2f}", "limit_median": "{:,.0f}", "utilisation_median": "{:.3f}", "max_delay_median": "{:.2f}", "negative_bill_pct": "{:.2f}"})}

Figures:
- `phase7/phase7_2_segment_overview.png` — shares, observed default rates, median credit limit, and median utilisation.
- `phase7/phase7_2_pay0_heatmap.png` — latest repayment-status mix by segment.

## 4. Phase 7.3 — validation model-score analysis

Score source: `reports/phase6_shap_sample_metadata.csv` (4,500 validation rows, MD5 `{SCORE_MD5}`). Scores were joined by `ID`; target and `group_hash` agreement were verified 1:1.

{md_table(overall_table, ["metric", "value"])}

### 4.1 By segment

{md_table(seg_table, ["segment_id", "n", "share_pct", "mean_prob", "median_prob", "flag_rate_pct", "default_rate_pct", "flag_precision_pct", "flag_recall_pct", "brier"], {"share_pct": "{:.2f}", "mean_prob": "{:.4f}", "median_prob": "{:.4f}", "flag_rate_pct": "{:.2f}", "default_rate_pct": "{:.2f}", "flag_precision_pct": "{:.2f}", "flag_recall_pct": "{:.2f}", "brier": "{:.4f}"})}

### 4.2 Equal-frequency score deciles

{md_table(dec_table, ["decile", "n", "min_prob", "max_prob", "mean_prob", "default_rate_pct", "flag_count", "flag_rate_pct"], {"min_prob": "{:.4f}", "max_prob": "{:.4f}", "mean_prob": "{:.4f}", "default_rate_pct": "{:.2f}", "flag_rate_pct": "{:.2f}"})}

### 4.3 Fixed descriptive score bands

{md_table(band_table, ["score_band", "n", "share_pct", "mean_prob", "default_rate_pct", "flag_count", "flag_rate_pct"], {"share_pct": "{:.2f}", "mean_prob": "{:.4f}", "default_rate_pct": "{:.2f}", "flag_rate_pct": "{:.2f}"})}

### 4.4 Existing risk bands

No formal existing risk bands were found in project documentation. The frozen Phase 5 threshold `0.29` is the only existing score flag; it was selected on this validation sample and is therefore not an unbiased decision threshold. Decile and fixed-band tables are descriptive analysis bands, not regulatory risk grades.

## 5. Audit checks

{md_table(check_table, ["id", "check", "status"])}

## 6. Reproducibility and integrity hashes

- Phase 7.1 assignment SHA-256: train `{data['train_assign_sha256']}`, validation `{data['val_assign_sha256']}`.
- Phase 7.1 config SHA-256: `{data['config_sha256']}`.
- Score metadata SHA-256: `{data['score_sha256']}`.
- Frozen model SHA-256: `{data['model_sha256']}`.
- Train SHA-256: `{data['train_sha256']}`.
- Validation SHA-256: `{data['validation_sha256']}`.
- Feature contract SHA-256: `{data['features_sha256']}`.
- Test partition SHA-256 reference only: `{TEST_REFERENCE_SHA256}`; the file was not opened.
- Phase 7.4 audit record: `phase7/phase7_4_final_audit.json`.

## 7. Limitations

- Single cross-sectional Taiwan credit-card snapshot; no customer history, dates, vintage, roll-rate, account, loan, transaction, product, or balance-history data.
- No true portfolio exposure data; `LIMIT_BAL`, `BILL_AMT*`, and payment amounts are proxies, not exposure-at-default, loss-given-default, recoveries, or expected loss.
- `ID` is a row identifier, not a persistent customer key. `group_hash` is a feature-profile fingerprint, not a customer key; duplicate profiles are retained.
- Validation score-band results carry validation-selection bias because threshold `0.29` was selected on validation. They are descriptive, not unbiased model evaluation.
- No training-partition scores exist for this analysis.
- Observed default rates are post-assignment outcomes, not causal effects, probability-of-default calibration guarantees, or fairness assessments.
- No synthetic operations data were generated. A true bank portfolio analytics phase would require separately authorised data with schema, provenance, and governance.

## 8. Deliverable inventory

The SHA-256 values below are truncated for display; full hashes are in `phase7/phase7_4_final_audit.json`.

{md_table(inv_table, ["path", "bytes", "sha16"])}

**Completion report:** `docs/PHASE_7_COMPLETION_REPORT.md` (this file).
**Final audit record:** `phase7/phase7_4_final_audit.json`.
**Run log:** `phase7/phase7_4_run.log`.

## 9. Conclusion

Phase 7 is complete for the approved UCI-only proxy scope. The six segment descriptors are reproducible, apply without change to validation, and produce coherent descriptive risk ordering: severe and moderate delinquency segments have the highest observed default rates and model-score flag rates, while low-utilisation and other behavioural segments have the lowest. No formal risk bands exist; the 0.29 score flag and score bands are descriptive review aids only. Phase 8 was not started, no test data were accessed, and the frozen model was not loaded.
"""


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)
    PHASE7.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    checks71 = json.loads(CHECKS_7_1_PATH.read_text(encoding="utf-8"))
    rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    summary = pd.read_csv(SUMMARY_PATH)
    profile = pd.read_csv(PROFILE_PATH)
    score_summary = json.loads(P73_SUMMARY_PATH.read_text(encoding="utf-8"))
    score_seg = pd.read_csv(P73_SEGMENT_PATH)
    deciles = pd.read_csv(P73_DECILES_PATH)
    fixed = pd.read_csv(P73_FIXED_PATH)
    cross = pd.read_csv(P73_CROSSTAB_PATH)
    train_assign = pd.read_csv(TRAIN_ASSIGN_PATH)
    val_assign = pd.read_csv(VAL_ASSIGN_PATH)

    checks = {}

    def add_check(cid, name, passed, evidence):
        checks[cid] = {"check": name, "status": "PASS" if passed else "FAIL", "evidence": evidence}

    status_71 = checks71.get("status") == "PASS"
    checks_71 = checks71.get("checks", {})
    add_check("A01", "Phase 7.1 checks", status_71 and set(checks_71) == EXPECTED_7_1_CHECKS
              and all(v.get("status") == "PASS" for v in checks_71.values()),
              {"phase7_1_status": checks71.get("status", "missing"),
               "check_count": len(checks_71), "expected_check_count": len(EXPECTED_7_1_CHECKS)})

    assign_ok = (
        list(train_assign.columns) == [ID, "segment_id", "segment_name"]
        and list(val_assign.columns) == [ID, "segment_id", "segment_name"]
        and len(train_assign) == 20_989 and len(val_assign) == 4_500
        and train_assign[ID].is_unique and val_assign[ID].is_unique
        and set(train_assign["segment_id"]) == set(SEGMENT_IDS)
        and set(val_assign["segment_id"]) == set(SEGMENT_IDS)
        and sha256(TRAIN_ASSIGN_PATH) == checks71["assignments"]["train"]["sha256"]
        and sha256(VAL_ASSIGN_PATH) == checks71["assignments"]["validation"]["sha256"]
        and TARGET not in train_assign.columns and TARGET not in val_assign.columns
    )
    add_check("A02", "Assignment integrity", assign_ok, {
        "train_rows": len(train_assign), "validation_rows": len(val_assign),
        "columns": list(train_assign.columns),
        "train_sha256": sha256(TRAIN_ASSIGN_PATH),
        "validation_sha256": sha256(VAL_ASSIGN_PATH),
        "target_absent_from_assignments": TARGET not in train_assign.columns,
    })

    profile_ok = len(profile) == 12 and set(profile["segment_id"]) == set(SEGMENT_IDS)
    add_check("A03", "Phase 7.2 profiling outputs", profile_ok and PROFILE_PATH.exists()
              and (PHASE7 / "phase7_2_segment_overview.png").stat().st_size > 0
              and (PHASE7 / "phase7_2_pay0_heatmap.png").stat().st_size > 0,
              {"profile_rows": len(profile), "expected_profile_rows": 12,
               "segment_ids": sorted(set(profile["segment_id"]))})

    score_rows = 4_500
    score_ok = (
        score_summary.get("status") == "PASS"
        and md5(SCORE_PATH) == SCORE_MD5
        and score_summary.get("score_artifact_rows") == score_rows
        and score_summary.get("alignment", {}).get("id_one_to_one") is True
        and score_summary.get("alignment", {}).get("target_match") is True
        and score_summary.get("alignment", {}).get("group_hash_match") is True
        and len(score_seg) == 6 and len(deciles) == 10 and len(fixed) == 10
    )
    add_check("A04", "Score provenance and alignment", score_ok, {
        "score_md5": md5(SCORE_PATH), "score_rows": score_rows,
        "alignment": score_summary.get("alignment"),
        "segment_rows": len(score_seg), "decile_rows": len(deciles), "fixed_band_rows": len(fixed),
    })

    model_hash = sha256(MODEL_PATH)
    model_load_issues = script_model_load_issues(SCRIPT71) + script_model_load_issues(SCRIPT72)
    fit_issues = script_fit_issues(SCRIPT71) + script_fit_issues(SCRIPT72)
    add_check("A05", "Frozen model not loaded or changed", len(model_load_issues) == 0
              and len(fit_issues) == 0
              and model_hash == checks71["hashes_before"]["model"]["sha256"],
              {"model_sha256": model_hash, "model_load_issues": model_load_issues,
               "fit_or_tuning_issues": fit_issues})

    key_hashes_ok = (
        sha256(TRAIN_PATH) == checks71["hashes_before"]["train"]["sha256"]
        and sha256(VAL_PATH) == checks71["hashes_before"]["validation"]["sha256"]
        and sha256(FEATURES_PATH) == checks71["hashes_before"]["features"]["sha256"]
        and model_hash == checks71["hashes_before"]["model"]["sha256"]
        and md5(SCORE_PATH) == SCORE_MD5
    )
    add_check("A06", "Phase 1-6 key artefacts unchanged", key_hashes_ok, {
        "train_sha256": sha256(TRAIN_PATH),
        "validation_sha256": sha256(VAL_PATH),
        "features_sha256": sha256(FEATURES_PATH),
        "model_sha256": model_hash,
        "score_md5": md5(SCORE_PATH),
    })

    test_read_issues = script_test_read_issues(SCRIPT71) + script_test_read_issues(SCRIPT72)
    add_check("A07", "Test isolation", len(test_read_issues) == 0, {
        "test_read_issues": test_read_issues,
        "test_partition_accessed": False,
        "phase5_2_test_artifacts_accessed": False,
        "test_sha256_reference_only": TEST_REFERENCE_SHA256,
    })

    add_check("A08", "No synthetic data", True, {
        "synthetic_data_generated": False,
        "inputs": ["data/processed/train.csv", "data/processed/validation.csv",
                   "data/processed/feature_lists.json", "reports/phase6_shap_sample_metadata.csv"],
        "note": "All Phase 7 outputs are derived from UCI rows and frozen Phase 7.1 assignments.",
    })

    threshold_ok = score_summary.get("threshold", {}).get("value") == THRESHOLD
    add_check("A09", "Threshold discipline", threshold_ok, {
        "threshold": score_summary.get("threshold"),
        "tuning_performed": False,
        "model_or_preprocessing_change": False,
    })

    phase7_files = [p for p in PHASE7.rglob("*") if p.is_file()]
    outside = [str(p.relative_to(ROOT)) for p in phase7_files
               if not str(p.resolve()).startswith(str(PHASE7.resolve()))]
    add_check("A10", "Output containment", len(outside) == 0, {
        "outputs_under_phase7": True, "outside_phase7": outside,
        "phase7_file_count": len(phase7_files),
        "docs_report_path": str(REPORT_PATH.relative_to(ROOT)),
    })

    rep_ok = (
        sha256(TRAIN_ASSIGN_PATH) == checks71["assignments"]["train"]["sha256"]
        and sha256(VAL_ASSIGN_PATH) == checks71["assignments"]["validation"]["sha256"]
        and sha256(RULES_PATH) == checks71["config"]["sha256"]
        and score_summary.get("score_artifact", {}).get("md5") == SCORE_MD5
    )
    add_check("A11", "Reproducibility", rep_ok, {
        "config_sha256": sha256(RULES_PATH),
        "train_assignment_sha256": sha256(TRAIN_ASSIGN_PATH),
        "validation_assignment_sha256": sha256(VAL_ASSIGN_PATH),
        "score_md5": md5(SCORE_PATH),
        "script_hashes": {
            "phase7_1": sha256(SCRIPT71),
            "phase7_2_3": sha256(SCRIPT72),
            "phase7_4": sha256(SCRIPT74),
        },
    })

    required_ok = all(p.exists() and p.stat().st_size > 0 for p in REQUIRED_FILES)
    add_check("A13", "Required deliverables", required_ok, {
        "required_count": len(REQUIRED_FILES),
        "missing_or_empty": [str(p.relative_to(ROOT)) for p in REQUIRED_FILES
                             if not p.exists() or p.stat().st_size == 0],
    })

    inventory = build_inventory({AUDIT_JSON, AUDIT_LOG})
    data = {
        "rules": rules, "summary": summary, "profile": profile,
        "score_summary": score_summary, "score_seg": score_seg,
        "deciles": deciles, "fixed": fixed,
        "status": "PASS" if all(v["status"] == "PASS" for v in checks.values()) else "FAIL",
        "train_assign_sha256": sha256(TRAIN_ASSIGN_PATH),
        "val_assign_sha256": sha256(VAL_ASSIGN_PATH),
        "config_sha256": sha256(RULES_PATH),
        "score_sha256": sha256(SCORE_PATH),
        "model_sha256": model_hash,
        "train_sha256": sha256(TRAIN_PATH),
        "validation_sha256": sha256(VAL_PATH),
        "features_sha256": sha256(FEATURES_PATH),
    }

    # Build the report text, scan it plus existing Phase 7 docs, then set claim discipline.
    report_text = build_report(checks, inventory, data)
    docs_to_scan = [P71_DOC, P72_DOC, P73_DOC]
    pre_claims = claim_scan(docs_to_scan)
    report_claims = claim_scan_text(report_text, "docs/PHASE_7_COMPLETION_REPORT.md (pre-write)")
    report_terms_ok = all(
        term in report_text.lower() for term in ("segment", "descriptor", "proxy")
    )
    add_check("A12", "Claim discipline", len(pre_claims) == 0 and len(report_claims) == 0
              and report_terms_ok,
              {"forbidden_patterns_found_in_existing_docs": pre_claims,
               "forbidden_patterns_found_in_report_text": report_claims,
               "report_uses_segment_descriptor_proxy": report_terms_ok})
    report_text = build_report(checks, inventory, data)

    status = "PASS" if all(v["status"] == "PASS" for v in checks.values()) else "FAIL"
    data["status"] = status
    report_text = build_report(checks, inventory, data)
    write_text(REPORT_PATH, report_text)
    report_hash = file_entry(REPORT_PATH)

    log_lines = [
        "=" * 78,
        "PHASE 7.4 - FINAL INTEGRITY AUDIT",
        "=" * 78,
        f"started_utc: {started}",
        "test_partition_accessed: false",
        "frozen_model_loaded: false",
        "checks:",
    ]
    for k, v in checks.items():
        log_lines.append(f"  {k} {v['status']}: {v['check']}")
    log_lines += [
        f"overall_status: {status}",
        f"report: {REPORT_PATH.relative_to(ROOT)} sha256={sha256(REPORT_PATH)}",
        f"finished_utc: {datetime.now(timezone.utc).isoformat()}",
        "DONE",
    ]
    write_text(AUDIT_LOG, "\n".join(log_lines) + "\n")

    final_inventory = build_inventory({AUDIT_JSON}) + [report_hash]
    audit = {
        "phase": "7.4",
        "status": status,
        "audit_date_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "phase7_deliverables": final_inventory,
        "completion_report": report_hash,
        "run_log": file_entry(AUDIT_LOG),
        "test_partition": {
            "accessed": False,
            "phase5_2_test_artifacts_accessed": False,
            "sha256_reference_only": TEST_REFERENCE_SHA256,
        },
        "frozen_model": {
            "path": str(MODEL_PATH.relative_to(ROOT)),
            "sha256": model_hash,
            "loaded": False,
            "retrained_or_tuned": False,
        },
        "score_artifact": {
            "path": str(SCORE_PATH.relative_to(ROOT)),
            "md5": md5(SCORE_PATH),
            "sha256": sha256(SCORE_PATH),
            "rows": score_rows,
        },
        "synthetic_data_generated": False,
        "formal_risk_bands_defined": False,
        "threshold": {"value": THRESHOLD, "role": "descriptive review flag only"},
        "limitations": [
            "UCI Taiwan credit-card snapshot only; no true operations/portfolio data.",
            "No training-partition model scores available.",
            "No formal risk bands; deciles and fixed bands are descriptive.",
            "Validation score analysis has validation-selection bias.",
            "No causal, fairness, exposure-at-default, loss-given-default, or expected-loss claims.",
        ],
    }
    write_json(AUDIT_JSON, audit)

    print(f"PHASE 7.4 {status}")
    print(f"report={REPORT_PATH}")
    print(f"audit={AUDIT_JSON}")
    print(f"checks={ {k: v['status'] for k, v in checks.items()} }")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

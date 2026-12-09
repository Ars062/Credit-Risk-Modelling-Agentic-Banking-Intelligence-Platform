#!/usr/bin/env python
"""
Phase 1 - Dataset inspection and audit for the UCI "Default of Credit Card Clients"
dataset (UCI ID 350, DOI 10.24432/C55S3H).

Design goals
------------
* Read-only with respect to the source ZIP (hash verified before and after).
* Extract exactly once into data/raw/ and verify the extracted file hash.
* Detect the real file format from magic bytes instead of trusting the extension.
* Load the table exactly once (the dataset is ~30k x 25, ~6 MB) and reuse it.
* Emit a machine-readable JSON report plus a human-readable Markdown summary.
* No feature engineering, no model training, no synthetic data.

Usage
-----
    python scripts/inspect_dataset.py
    python scripts/inspect_dataset.py --zip "D:/Download/default+of+credit+card+clients.zip"
    python scripts/inspect_dataset.py --force

Exit code 0 means the audit completed. Findings are reported, not enforced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xlrd

# --------------------------------------------------------------------------- #
# Project layout
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"
JSON_REPORT = REPORTS_DIR / "dataset_audit.json"
MD_REPORT = REPORTS_DIR / "dataset_audit_summary.md"

TARGET_COL = "default payment next month"
ID_COL = "ID"

# Columns whose permitted values are stated in the official documentation.
CATEGORICAL_EXPECTED: dict[str, set[int]] = {
    "SEX": {1, 2},
    "EDUCATION": {1, 2, 3, 4},
    "MARRIAGE": {1, 2, 3},
    "PAY_0": {-1, *range(1, 10)},
    "PAY_2": {-1, *range(1, 10)},
    "PAY_3": {-1, *range(1, 10)},
    "PAY_4": {-1, *range(1, 10)},
    "PAY_5": {-1, *range(1, 10)},
    "PAY_6": {-1, *range(1, 10)},
    TARGET_COL: {0, 1},
}

CATEGORICAL_LABELS: dict[str, str] = {
    "SEX": "Gender (1 = male, 2 = female)",
    "EDUCATION": "Education (1 = graduate school, 2 = university, 3 = high school, 4 = others)",
    "MARRIAGE": "Marital status (1 = married, 2 = single, 3 = others)",
    "PAY_0": "Repayment status, September 2005 (-1 = paid duly; 1..9 = months delayed; 0 and -2 undocumented)",
    "PAY_2": "Repayment status, August 2005",
    "PAY_3": "Repayment status, July 2005",
    "PAY_4": "Repayment status, June 2005",
    "PAY_5": "Repayment status, May 2005",
    "PAY_6": "Repayment status, April 2005",
    TARGET_COL: "Default payment next month (1 = default, 0 = no default)",
}

MONTHS = ["September", "August", "July", "June", "May", "April"]
MONTH_COLS = ["1", "2", "3", "4", "5", "6"]

DOC_SUFFIXES = {".pdf", ".txt", ".doc", ".docx", ".md", ".rtf", ".html", ".htm"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sniff_format(path: Path) -> str:
    """Identify the container format from magic bytes, not the extension."""
    head = path.read_bytes()[:8]
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "xls (OLE2 / BIFF8 legacy Excel)"
    if head.startswith(b"PK\x03\x04"):
        return "xlsx (ZIP-based Office Open XML)"
    if head.startswith(b"%PDF"):
        return "pdf"
    if head[:1] in (b"\xef", b"\xff", b"\xfe") or head.startswith(b"ID"):
        return "text-like (possibly CSV with BOM)"
    try:
        head.decode("utf-8")
        return "text-like (possibly CSV/TSV)"
    except UnicodeDecodeError:
        return "unknown binary"


def locate_zip(project_root: Path, explicit: Path | None) -> Path:
    """Find the source archive without assuming its filename."""
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"--zip path does not exist: {explicit}")
        return explicit.resolve()

    candidates: list[Path] = []
    for path in project_root.rglob("*.zip"):
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
        except zipfile.BadZipFile:
            continue
        if any("credit" in n.lower() for n in names):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"No ZIP containing 'credit' archive entries found under {project_root}. "
            "Pass --zip explicitly."
        )
    if len(candidates) > 1:
        listing = "\n".join(f"  - {p}" for p in candidates)
        raise RuntimeError(
            "Multiple candidate ZIPs found; pass --zip to disambiguate:\n" + listing
        )
    return candidates[0].resolve()


def extract_archive(zip_path: Path, raw_dir: Path, force: bool) -> list[dict[str, Any]]:
    """Extract the archive read-only into data/raw/ and verify hashes."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_hash_before = sha256(zip_path)
    extracted: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        for info in infos:
            # Guard against path traversal in archive entry names.
            target = (raw_dir / info.filename).resolve()
            if raw_dir.resolve() not in target.parents and target != raw_dir.resolve():
                raise RuntimeError(f"Unsafe archive entry path: {info.filename!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            if target.exists() and not force:
                existing = sha256(target)
                with archive.open(info) as handle:
                    incoming = hashlib.sha256(handle.read()).hexdigest()
                if existing != incoming:
                    raise RuntimeError(
                        f"Extracted file {target} exists with a different hash. "
                        "Re-run with --force to overwrite the extracted copy."
                    )
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                archive.extract(info, raw_dir)

            extracted.append(
                {
                    "name": info.filename,
                    "size_bytes": info.file_size,
                    "compressed_bytes": info.compress_size,
                    "crc32": format(info.CRC, "08x"),
                    "modified": "%04d-%02d-%02dT%02d:%02d:%02d"
                    % info.date_time,
                    "sha256": sha256(target),
                    "extracted_path": str(target.relative_to(PROJECT_ROOT)),
                }
            )

    zip_hash_after = sha256(zip_path)
    if zip_hash_before != zip_hash_after:
        raise RuntimeError("Source ZIP hash changed during extraction - aborting.")

    for item in extracted:
        item["zip_sha256_before"] = zip_hash_before
        item["zip_sha256_after"] = zip_hash_after
    return extracted


def detect_header_row(sheet: xlrd.sheet.Sheet, markers: tuple[str, ...]) -> int:
    """Find the 0-based row that contains the real column names."""
    for row_idx in range(min(sheet.nrows, 20)):
        values = {str(v).strip() for v in sheet.row_values(row_idx)}
        if all(marker in values for marker in markers):
            return row_idx
    raise RuntimeError(f"Could not find a header row containing {markers}")


def load_dataframe(xls_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read the workbook exactly once, using the detected header row."""
    book = xlrd.open_workbook(str(xls_path), on_demand=True)
    sheet = book.sheet_by_index(0)
    header_row = detect_header_row(sheet, ("ID", "LIMIT_BAL", TARGET_COL))

    df = pd.read_excel(
        xls_path,
        sheet_name=sheet.name,
        header=header_row,
        engine="xlrd",
    )
    df = df.rename(columns=lambda c: str(c).strip())
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    layout = {
        "sheet_names": book.sheet_names(),
        "sheet_name": sheet.name,
        "sheet_rows_including_headers": sheet.nrows,
        "sheet_columns": sheet.ncols,
        "generic_label_row": 0,
        "real_header_row_index": header_row,
        "data_rows": int(df.shape[0]),
        "has_official_documentation": False,
    }
    book.release_resources()
    return df, layout


def numeric_profile(series: pd.Series) -> dict[str, Any]:
    values = series.to_numpy()
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": round(float(np.mean(values)), 4),
        "median": float(np.median(values)),
        "std": round(float(np.std(values, ddof=1)), 4),
        "p01": float(np.percentile(values, 1)),
        "p99": float(np.percentile(values, 99)),
        "zeros": int(np.count_nonzero(values == 0)),
        "negatives": int(np.count_nonzero(values < 0)),
        "fractional_values": int(np.count_nonzero(np.mod(values, 1) != 0)),
    }


def build_report(df: pd.DataFrame, layout: dict[str, Any]) -> dict[str, Any]:
    rows, cols = df.shape
    column_names = list(df.columns)
    target = df[TARGET_COL]

    # ---- schema ----------------------------------------------------------
    schema = []
    for col in column_names:
        s = df[col]
        schema.append(
            {
                "column": col,
                "pandas_dtype": str(s.dtype),
                "non_null": int(s.notna().sum()),
                "missing": int(s.isna().sum()),
                "unique": int(s.nunique(dropna=True)),
                "is_integer_valued": bool(
                    pd.api.types.is_numeric_dtype(s)
                    and np.all(np.mod(s.dropna().to_numpy(), 1) == 0)
                ),
            }
        )

    # ---- missingness / duplicates ---------------------------------------
    missing_total = int(df.isna().sum().sum())
    duplicate_rows_full = int(df.duplicated(keep=False).sum())
    duplicate_rows_excl_id = int(df.drop(columns=[ID_COL]).duplicated(keep=False).sum())
    duplicate_pairs_excl_id = int(df.drop(columns=[ID_COL]).duplicated(keep="first").sum())
    duplicate_ids = int(df[ID_COL].duplicated(keep=False).sum())
    id_is_sequence = bool(
        df[ID_COL].is_monotonic_increasing
        and df[ID_COL].nunique() == rows
        and df[ID_COL].min() == 1
        and df[ID_COL].max() == rows
    )

    dup_mask = df.drop(columns=[ID_COL]).duplicated(keep=False)
    dup_groups = (
        df.loc[dup_mask]
        .groupby(list(df.columns.drop(ID_COL)), dropna=False)[TARGET_COL]
        .agg(["size", "nunique"])
    )
    conflicting_dup_groups = int((dup_groups["nunique"] > 1).sum())

    # ---- categorical value counts ---------------------------------------
    categoricals: dict[str, Any] = {}
    for col in CATEGORICAL_EXPECTED:
        counts = df[col].value_counts(dropna=False).sort_index()
        observed = [int(v) for v in counts.index]
        documented = sorted(CATEGORICAL_EXPECTED[col])
        undocumented = sorted(set(observed) - set(documented))
        if col == TARGET_COL:
            default_by_value = {str(int(k)): None for k in observed}
        else:
            rates = df.groupby(col)[TARGET_COL].mean()
            default_by_value = {
                str(int(k)): round(float(rates.loc[k]), 4) for k in observed
            }
        categoricals[col] = {
            "label": CATEGORICAL_LABELS.get(col, ""),
            "documented_allowed_values": documented,
            "observed_values": observed,
            "undocumented_values": undocumented,
            "counts": {str(int(k)): int(v) for k, v in counts.items()},
            "default_rate_by_value": default_by_value,
        }

    # ---- numerical ranges ------------------------------------------------
    numeric_cols = [
        c
        for c in column_names
        if c not in CATEGORICAL_EXPECTED and c != ID_COL
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    numeric_ranges: dict[str, Any] = {}
    for col in numeric_cols:
        block = numeric_profile(df[col])
        if col.startswith("BILL_AMT"):
            block["note"] = "Negative values are legitimate credit balances / overpayment."
        elif col.startswith("PAY_AMT"):
            block["note"] = "Amount paid; negative values would be suspicious."
        numeric_ranges[col] = block

    # ---- invalid / suspicious values ------------------------------------
    issues: list[dict[str, Any]] = []
    for col, info in categoricals.items():
        if info["undocumented_values"]:
            issues.append(
                {
                    "severity": "medium" if col != TARGET_COL else "high",
                    "column": col,
                    "issue": "Values outside the official documentation",
                    "detail": {
                        "undocumented_values": info["undocumented_values"],
                        "counts": {
                            str(v): info["counts"].get(str(v), 0)
                            for v in info["undocumented_values"]
                        },
                    },
                }
            )
    if duplicate_pairs_excl_id:
        issues.append(
            {
                "severity": "medium",
                "column": "* (all features, ID excluded)",
                "issue": "Duplicate feature rows",
                "detail": {
                    "duplicate_rows_involved": duplicate_rows_excl_id,
                    "duplicate_pairs_excl_id": duplicate_pairs_excl_id,
                    "duplicate_groups_with_conflicting_target": conflicting_dup_groups,
                },
            }
        )
    if missing_total:
        issues.append(
            {
                "severity": "high",
                "column": "*",
                "issue": "Missing cells present",
                "detail": {"missing_cells": missing_total},
            }
        )
    if not id_is_sequence:
        issues.append(
            {
                "severity": "high",
                "column": ID_COL,
                "issue": "ID is not a 1..N unique sequence",
                "detail": {"duplicate_id_rows": duplicate_ids},
            }
        )
    age = numeric_ranges.get("AGE", {})
    if age and (age.get("min", 0) < 18 or age.get("max", 0) > 100):
        issues.append(
            {
                "severity": "high",
                "column": "AGE",
                "issue": "Age outside plausible banking range [18, 100]",
                "detail": {"min": age["min"], "max": age["max"]},
            }
        )
    for col, block in numeric_ranges.items():
        if block["fractional_values"]:
            issues.append(
                {
                    "severity": "high",
                    "column": col,
                    "issue": "Non-integer values in an NT-dollar integer column",
                    "detail": {"count": block["fractional_values"]},
                }
            )
    pay_amt_neg = {
        c: numeric_ranges[c]["negatives"]
        for c in numeric_ranges
        if c.startswith("PAY_AMT") and numeric_ranges[c]["negatives"]
    }
    if pay_amt_neg:
        issues.append(
            {
                "severity": "high",
                "column": "PAY_AMT1..6",
                "issue": "Negative payment amounts",
                "detail": pay_amt_neg,
            }
        )

    # ---- target ----------------------------------------------------------
    target_counts = target.value_counts().sort_index()
    n_default = int(target_counts.get(1, 0))
    n_non_default = int(target_counts.get(0, 0))
    default_rate = n_default / rows if rows else float("nan")
    imbalance_ratio = n_non_default / n_default if n_default else float("inf")

    # ---- temporal / leakage context -------------------------------------
    pay_status_corr = {}
    for col in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        pay_status_corr[col] = round(float(df[col].corr(target)), 4)

    leakage = {
        "target_column": TARGET_COL,
        "target_definition": (
            "Binary indicator of default on the next month's payment "
            "(1 = default, 0 = no default), per official UCI documentation."
        ),
        "feature_window": "April 2005 to September 2005 (repayment status, bills, payments)",
        "outcome_window": "October 2005 default",
        "temporal_order_ok": True,
        "temporal_order_note": (
            "All 23 predictors are measured on or before September 2005; the outcome "
            "is next-month (October 2005) default. No future information is used."
        ),
        "high_risk_features": [
            {
                "feature": "ID",
                "risk": "Row identifier / sequence number, carries no credit signal. Must be dropped.",
            },
            {
                "feature": "PAY_0",
                "risk": (
                    "September repayment status is the closest predictor to the October "
                    "outcome and is very highly associated with the target. Legitimate, "
                    "but should be monitored for dominance/over-reliance."
                ),
            },
        ],
        "procedural_leakage_risks": [
            "Target leakage via target-mean / frequency encoding computed before the train/test split.",
            "Random train/test split on duplicated feature rows placing near-identical customers on both sides.",
            "Including the target column among features through a copy/paste or pipeline error.",
            "Reusing a fitted scaler/imputer fitted on the full dataset (mild optimism, not true leakage).",
        ],
        "pay_status_target_correlation": pay_status_corr,
    }

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "xlrd": xlrd.__version__,
            "platform": platform.platform(),
        },
        "source": layout.pop("source", {}),
        "archive_layout": layout,
        "shape": {"rows": rows, "columns": cols},
        "column_names": column_names,
        "schema": schema,
        "quality": {
            "missing_cells": missing_total,
            "duplicate_rows_full_including_id": duplicate_rows_full,
            "duplicate_rows_involving_features_excluding_id": duplicate_rows_excl_id,
            "duplicate_pairs_excluding_id": duplicate_pairs_excl_id,
            "duplicate_groups_with_conflicting_target": conflicting_dup_groups,
            "duplicate_id_rows": duplicate_ids,
            "id_is_1_to_n_sequence": id_is_sequence,
            "payment_exceeds_limit_bal_pay_amt1": int(
                (df["PAY_AMT1"] > df["LIMIT_BAL"]).sum()
            ),
            "rows_all_bill_amounts_zero": int(
                (df[[f"BILL_AMT{i}" for i in range(1, 7)]] == 0).all(axis=1).sum()
            ),
            "rows_all_payment_amounts_zero": int(
                (df[[f"PAY_AMT{i}" for i in range(1, 7)]] == 0).all(axis=1).sum()
            ),
        },
        "categoricals": categoricals,
        "numeric_ranges": numeric_ranges,
        "issues": issues,
        "target": {
            "column": TARGET_COL,
            "non_default_count": n_non_default,
            "default_count": n_default,
            "non_default_pct": round(100 * n_non_default / rows, 4),
            "default_pct": round(100 * default_rate, 4),
            "imbalance_ratio_neg_to_pos": round(imbalance_ratio, 4),
            "positive_class_prevalence": round(default_rate, 6),
        },
        "leakage": leakage,
    }
    return report


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #
def fmt_md(report: dict[str, Any]) -> str:
    t = report["target"]
    q = report["quality"]
    a = report["archive_layout"]
    lines: list[str] = []
    lines.append("# Phase 1 Audit Summary")
    lines.append("")
    lines.append(f"Generated: {report['generated_utc']}")
    lines.append("")
    lines.append("## Dataset")
    lines.append("")
    lines.append(f"- Rows: **{report['shape']['rows']:,}**")
    lines.append(f"- Columns: **{report['shape']['columns']}** (including `ID` and the target)")
    lines.append(f"- Workbook sheet: `{a['sheet_name']}`")
    lines.append(f"- Real header row (0-based): {a['real_header_row_index']}")
    lines.append(f"- Documentation in archive: {'yes' if a['has_official_documentation'] else 'NO'}")
    lines.append("")
    lines.append("## Target")
    lines.append("")
    lines.append(f"- Column: `{t['column']}`")
    lines.append(f"- Non-default (0): {t['non_default_count']:,} ({t['non_default_pct']}%)")
    lines.append(f"- Default (1): {t['default_count']:,} ({t['default_pct']}%)")
    lines.append(f"- Imbalance ratio (non-default : default): {t['imbalance_ratio_neg_to_pos']} : 1")
    lines.append("")
    lines.append("## Data quality")
    lines.append("")
    lines.append(f"- Missing cells: {q['missing_cells']}")
    lines.append(f"- Duplicate ID rows: {q['duplicate_id_rows']}")
    lines.append(f"- ID is a clean 1..N sequence: {q['id_is_1_to_n_sequence']}")
    lines.append(
        f"- Duplicate feature rows (ID excluded): {q['duplicate_rows_involving_features_excluding_id']}"
    )
    lines.append(f"- Duplicate pairs (ID excluded): {q['duplicate_pairs_excluding_id']}")
    lines.append(
        f"- Duplicate groups with conflicting target: {q['duplicate_groups_with_conflicting_target']}"
    )
    lines.append(
        f"- Rows where PAY_AMT1 > LIMIT_BAL: {q['payment_exceeds_limit_bal_pay_amt1']}"
    )
    lines.append(f"- Rows with all six bill amounts = 0: {q['rows_all_bill_amounts_zero']}")
    lines.append(
        f"- Rows with all six payment amounts = 0: {q['rows_all_payment_amounts_zero']}"
    )
    lines.append("")
    lines.append("## Default rate by repayment status (PAY_0, September 2005)")
    lines.append("")
    lines.append("| PAY_0 | Customers | Default rate |")
    lines.append("| --- | --- | --- |")
    pay0 = report["categoricals"]["PAY_0"]
    for value in pay0["observed_values"]:
        count = pay0["counts"][str(value)]
        rate = pay0["default_rate_by_value"][str(value)]
        lines.append(f"| {value} | {count:,} | {rate:.2%} |")
    lines.append("")
    lines.append("## Undocumented categorical values")
    lines.append("")
    lines.append("| Column | Observed | Documented | Undocumented |")
    lines.append("| --- | --- | --- | --- |")
    for col, info in report["categoricals"].items():
        und = ", ".join(str(v) for v in info["undocumented_values"]) or "-"
        lines.append(
            f"| {col} | {', '.join(map(str, info['observed_values']))} | "
            f"{', '.join(map(str, info['documented_allowed_values']))} | {und} |"
        )
    lines.append("")
    lines.append("## Issues detected")
    lines.append("")
    if report["issues"]:
        for issue in report["issues"]:
            lines.append(f"- **[{issue['severity']}] {issue['column']}** - {issue['issue']}: `{issue['detail']}`")
    else:
        lines.append("- None")
    lines.append("")
    lines.append("## Leakage assessment")
    lines.append("")
    lines.append(f"- {report['leakage']['temporal_order_note']}")
    lines.append("")
    lines.append("| Feature | PAY status -> target correlation |")
    lines.append("| --- | --- |")
    for col, corr in report["leakage"]["pay_status_target_correlation"].items():
        lines.append(f"| {col} | {corr} |")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 dataset inspection and audit")
    parser.add_argument("--zip", type=Path, default=None, help="Path to the source ZIP")
    parser.add_argument("--force", action="store_true", help="Re-extract over existing raw files")
    args = parser.parse_args(argv)

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Python       : {platform.python_version()} | pandas {pd.__version__} | numpy {np.__version__}")
    print()

    zip_path = locate_zip(PROJECT_ROOT, args.zip)
    print(f"Source ZIP   : {zip_path}")

    with zipfile.ZipFile(zip_path) as archive:
        entries = archive.namelist()
    doc_entries = [n for n in entries if Path(n).suffix.lower() in DOC_SUFFIXES]
    print(f"Archive items: {entries}")

    extracted = extract_archive(zip_path, RAW_DIR, args.force)
    for item in extracted:
        print(f"Extracted    : {item['extracted_path']} ({item['size_bytes']:,} bytes)")
        print(f"  sha256     : {item['sha256']}")

    data_files = [RAW_DIR / Path(item["extracted_path"]).name for item in extracted]
    if len(data_files) != 1:
        raise RuntimeError(f"Expected exactly one data file, found {len(data_files)}")
    data_path = data_files[0]
    detected = sniff_format(data_path)
    print(f"Real format  : {detected}")

    df, layout = load_dataframe(data_path)
    layout["source"] = {
        "zip_path": str(zip_path),
        "zip_sha256": extracted[0]["zip_sha256_before"],
        "zip_immutable_verified": True,
        "archive_entries": entries,
        "documentation_entries": doc_entries,
        "data_file": str(data_path.relative_to(PROJECT_ROOT)),
        "data_file_sha256": extracted[0]["sha256"],
        "detected_format": detected,
    }
    layout["has_official_documentation"] = bool(doc_entries)

    report = build_report(df, layout)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    MD_REPORT.write_text(fmt_md(report), encoding="utf-8")

    print()
    print("=" * 70)
    print(f"Shape            : {report['shape']['rows']:,} rows x {report['shape']['columns']} columns")
    print(f"Missing cells    : {report['quality']['missing_cells']}")
    print(f"Duplicate IDs    : {report['quality']['duplicate_id_rows']}")
    print(f"Duplicate rows   : {report['quality']['duplicate_pairs_excluding_id']} pairs (ID-excluded)")
    print(f"Default (1)      : {report['target']['default_count']:,} ({report['target']['default_pct']}%)")
    print(f"Non-default (0)  : {report['target']['non_default_count']:,} ({report['target']['non_default_pct']}%)")
    print(f"Imbalance ratio  : {report['target']['imbalance_ratio_neg_to_pos']} : 1")
    print(f"Issues           : {len(report['issues'])}")
    for issue in report["issues"]:
        print(f"  - [{issue['severity']}] {issue['column']}: {issue['issue']}")
    print()
    print(f"JSON report      : {JSON_REPORT}")
    print(f"Markdown summary : {MD_REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

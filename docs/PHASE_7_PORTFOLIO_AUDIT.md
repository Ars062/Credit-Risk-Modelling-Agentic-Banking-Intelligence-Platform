# Phase 7 Read-Only Audit — Portfolio Analytics & Customer Segmentation

**Date:** 2026-12-09
**Phase:** 7 — Portfolio Analytics & Customer Segmentation
**Status:** Audit COMPLETE — read-only. No project data, model, or preprocessing artefacts were modified during the audit. This document was added after the audit with approval.
**Test partition:** `data/processed/test.csv` and `reports/phase5_2_test_*` were **not opened** during the audit.
**Frozen model:** `models/phase4/hist_gb_unweighted.joblib` — not loaded, retrained, tuned, or modified.

**Headline finding:** **No synthetic banking operations or portfolio datasets exist.** The project contains only the UCI credit-card client dataset and its derived artefacts. A literal "portfolio analytics on accounts/loans/transactions/products" phase is **not supported by the current data**; only a UCI-only proxy analysis is possible without new, explicitly authorised synthetic data.

---

## 1. Dataset inventory

All paths relative to the project root `/home/abdur/industrial_ai/ai -banking/credit-risk-agentic-banking`.

| Path | Format | Rows × Cols | Size (B) | Purpose | Audited? |
|---|---|---:|---:|---|---|
| `data/processed/train.csv` | CSV | 20,989 × 54 | 5,139,112 | UCI modelling train partition | Yes |
| `data/processed/validation.csv` | CSV | 4,500 × 54 | 1,100,789 | UCI validation partition | Yes |
| `data/processed/train_encoded.csv` | CSV | 20,989 × 120 | 24,677,986 | Scaled/one-hot train matrix | Yes |
| `data/processed/validation_encoded.csv` | CSV | 4,500 × 120 | 5,291,926 | Scaled/one-hot validation matrix | Yes |
| `data/processed/test.csv` | CSV | 4,511 × 54 | 1,105,879 | Held-out test partition | **NO — excluded** |
| `data/processed/feature_lists.json` | JSON | — | 3,227 | Feature contract | Yes |
| `data/processed/transformers/onehot_encoder.pkl` | pickle | — | 1,227 | Fitted encoder | Metadata only |
| `data/processed/transformers/standard_scaler.pkl` | pickle | — | 2,276 | Fitted scaler | Metadata only |

**Verified absent:** `data/raw/`, `test_encoded.csv`, any `.parquet`, `.xlsx`, `.db`, `.sqlite`, `.sql`, `.feather`, or database/SQL schema file anywhere in the project or searched mounts.

**Evidence:** directory listing of `data/processed/`; recursive file search under the project (excluding `.venv`) and under `/mnt`, `/media`, `/run/media`, `/data`, `/workspace`, `/srv`, `/opt`, `/tmp`, `/root`; ZIP inspection of `../BANKING_AI_PROJECT_PHASE3_TRANSFER.zip` (23 files, all UCI-derived; no synthetic data, no test file).

**Synthetic operations/portfolio data:** **NONE.**
- `docs/PROJECT_OVERVIEW.md` lines 63–69: "Synthetic data: NONE created, and none is planned. All modelling uses the real UCI dataset only. No synthetic banking data will be generated at any phase."
- `docs/PROJECT_PROGRESS_AND_PHASES.md` (Phase 7 section, lines ~19 and ~151–156): Phase 7 marked "Future / Not started"; only a one-line method note ("Clustering / rule-based segmentation on model scores and features; default-rate analysis by segment; exposure-at-default proxies") with no schema or definitions.
- No SQL schema, database, customer master, account/loan/transaction/product table, or policy corpus exists. Phase 9 corpus is explicitly "not yet created."

---

## 2. Schema and relationship map

### 2.1 UCI partition schema (identical for train/validation/test)

54 columns = **42 numerical + 9 categorical + 3 metadata** (`data/processed/feature_lists.json`; `docs/FEATURE_DICTIONARY.md`).

| Group | Columns |
|---|---|
| Metadata (3) | `ID`, `group_hash`, `default payment next month` |
| Raw numerical (14) | `LIMIT_BAL`, `AGE`, `BILL_AMT1`–`BILL_AMT6`, `PAY_AMT1`–`PAY_AMT6` |
| Derived numerical (28) | `avg_repayment_delay`, `max_repayment_delay`, `n_delayed_months`, `n_paid_duly_months`, `n_revolving_months`, `total_bill_amount`, `total_payment_amount`, `avg_credit_utilisation`, `pay_to_bill_ratio_1`–`6`, `avg_payment_to_bill_ratio`, `bill_change_1_to_2`–`5_to_6`, `negative_bill_1`–`6`, `n_negative_bill_months`, `total_negative_bill_amount` |
| Categorical (9) | `SEX`, `EDUCATION`, `MARRIAGE`, `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6` |

- Dtypes: **43 int64 + 10 float64 + 1 str** (`group_hash`); 0 missing cells.
- Encoded files: **120 columns** = `ID` + `group_hash` + target + **117** transformed features (42 scaled numericals + 75 one-hot categorical indicators); all finite, 0 missing.
- Month mapping (`feature_lists.json`): `PAY_0`=Sep-2005, `PAY_2`=Aug, `PAY_3`=Jul, `PAY_4`=Jun, `PAY_5`=May, `PAY_6`=Apr. **No `PAY_1`.**

### 2.2 Keys and definitions

- `ID` is a **row identifier** in 1–30,000, not a persistent customer ID. It is unique within each partition.
- `group_hash` is a **SHA-256 (first 16 hex chars) fingerprint of the full feature profile**, excluding `ID` and target (`scripts/preprocess.py:149–157`). It is used **only** for grouped splitting, never as a model feature.
- Split: `StratifiedShuffleSplit` 70/15/15 at group level, `random_state=42` (`scripts/preprocess.py:266–317`). Preprocessing fitted on **train only** (`OneHotEncoder(handle_unknown="ignore", sparse_output=False)`, `StandardScaler`) and applied to all partitions. Derived features are deterministic (`scripts/preprocess.py:160–226`).
- `reports/partition_verification.json`: train 20,989 / 4,642 pos; validation 4,500 / 996; test 4,511 / 998 (22.1237%); total groups 29,944; **`group_crossing_detected=false`**; both classes present in all partitions.

### 2.3 Relationship map

```
UCI credit-card client snapshot  (one row per client; no history)
  ID            row id, 1..30000 (unique per partition)
  group_hash    feature-profile fingerprint (not a customer key)
  target        default payment next month (0/1)

  train.csv ──┐
  validation.csv ├─ same 54-col schema; ID/group_hash disjoint across partitions
  test.csv ─────┘  (test excluded from this audit)

  train_encoded.csv / validation_encoded.csv   117 encoded features + keys
  phase6_shap_sample_metadata.csv   joins validation 1:1 on ID (4,500 unique)

  models/phase4/hist_gb_unweighted.joblib  frozen model
  reports/phase5_validation_metrics.csv    validation-only model metrics

NO tables for: customers, accounts, loans, portfolios, transactions,
products, balances history, payment events, collections, collateral.
```

- **Only entity:** an anonymised credit-card client snapshot.
- **Only joins:** `ID` / `group_hash` within UCI partitions; Phase 6 validation metadata joins `validation.csv` 1:1 on `ID` (4,500 unique; ID/group sets match; target matches; probabilities 0.018124–0.808006). Evidence: `reports/phase6_shap_sample_metadata.csv` vs `data/processed/validation.csv`.
- **No cross-dataset joins** to accounts/loans/transactions/products exist because those datasets do not exist.

---

## 3. Existing business definitions and metrics

### 3.1 Documented feature definitions — VERIFIED
- `docs/FEATURE_DICTIONARY.md` (164 lines): complete definitions for all 42 numerical + 9 categorical fields, derived-feature formulas, and code meanings.
- `docs/PHASE_2_DATA_PREPARATION.md` (198 lines): split/preprocessing methodology and derived features.
- `reports/eda/EDA_REPORT.md` (15,470 B, 11 sections) and `reports/eda/eda_statistics.json` (12,315 B): descriptive statistics.
- `docs/EDA_REPORT.md` (203 lines): supporting EDA summary.

### 3.2 Existing segment-like descriptive analyses (train only, EDA) — VERIFIED, but NOT a formal segmentation system

**Default rate by `PAY_0`** (`reports/eda/EDA_REPORT.md`):

| PAY_0 | n | Default rate |
|---:|---:|---:|
| −2 | 1,941 | 12.98% |
| −1 | 3,996 | 16.72% |
| 0 | 10,312 | 12.98% |
| 1 | 2,567 | 33.54% |
| 2 | 1,840 | 69.78% |
| 3 | 225 | 74.22% |
| 4+ | 108 | ~64–75% |

**Default rate by `LIMIT_BAL` band** (train): 0–50k 31.80% (n=5,334); 50–100k 25.41%; 100–150k 21.59%; 150–200k 17.94%; 200–250k 16.75%; 250–300k 15.46%; 300–400k 13.92%; 400–500k 12.25%; 500k+ 10.60% (n=151).

**Default rate by age** (train): 18–24 26.79% (n=2,665); 25–29 20.05%; 30–34 19.72%; 35–39 21.40%; 40–44 22.18%; 45–49 24.50%; 50–59 25.57%; 60–69 27.72% (n=184); 70–79 30.00% (n=10).

**Demographics** (train): male 23.99% vs female 20.88%; education graduate 19.50%, university 23.52%, high school 25.30%, others 5.75%; marriage married 23.30%, single 21.06%, other 25.45% (small undocumented categories excluded/volatile).

**Correlations with target** (train, univariate): `n_delayed_months` +0.400, `avg_repayment_delay` +0.379, `max_repayment_delay` +0.373, `avg_credit_utilisation` +0.118, `LIMIT_BAL` −0.153, `n_revolving_months` −0.151, `total_payment_amount` −0.098, `PAY_AMT1` −0.070.

**Interpretation:** these are **univariate descriptive cuts**, not risk grades, not portfolio segments, and not a segmentation model. No segment definitions, cut-points, or business rules are documented as authoritative.

### 3.3 Existing model/policy artefacts (validation only — allowed)
- `reports/phase5_validation_metrics.csv` (3 × 33): frozen `hist_gb_unweighted` validation ROC 0.780562, PR 0.544576, best-F1 threshold 0.29, best F1 0.546898, TP 377 / FP 211 / TN 3,293 / FN 619. Balanced HistGB PR 0.548302 (best thr 0.56); RF PR 0.544173 (best thr 0.33).
- `reports/phase5_threshold_analysis.csv` (273 × 12): columns `model, threshold, roc_auc, pr_auc, precision, recall, f1, tp, fp, tn, fn, predicted_positive_rate`.
- Frozen model: `models/phase4/hist_gb_unweighted.joblib`; frozen threshold **0.29**.

**Caveat:** threshold 0.29 was selected on this validation sample; validation score-band performance is therefore **not fully unbiased**. No test artefact was used.

---

## 4. Data-quality findings

| # | Finding | Evidence | Severity |
|---|---|---|---|
| 1 | 0 missing cells in train/validation (and encoded) | `data/processed/train.csv`, `validation.csv`; `reports/eda/eda_statistics.json` | Positive |
| 2 | 0 exact duplicate rows | train/validation inspection | Positive |
| 3 | 29 duplicate feature-profile rows in train (27 groups >1 row, max 3); 8 in validation (7 groups) | `data/processed/train.csv`, `validation.csv`; `reports/partition_verification.json` | Medium — label noise |
| 4 | 7 mixed-target groups in train (16 rows); 4 in validation (9 rows); 21 mixed-target groups documented overall | partition checks; `reports/partition_verification.json` | Medium — irreducible label ambiguity |
| 5 | 0 ID overlap and 0 `group_hash` overlap between train and validation | cross-partition check (test excluded) | Positive |
| 6 | Extreme outliers: `avg_payment_to_bill_ratio` −5,904.73 to +3,703.44 (train), −13,727 to +1,909 (val); `avg_credit_utilisation` up to 5.3643; negative bill amounts | `data/processed/train.csv`, `validation.csv`; EDA report | High for distance-based clustering |
| 7 | Small/undocumented categories: EDUCATION 0/5/6 (n=8/199/36), MARRIAGE 0 (n=32), PAY_* −2/0, rare PAY codes 3–8 (some n≤8) | `data/processed/train.csv`; `docs/FEATURE_DICTIONARY.md` | Medium — unstable segment rates |
| 8 | Class imbalance 22.12% positive | train/validation target counts | Medium |
| 9 | Doc inconsistency: `PHASE_2_DATA_PREPARATION.md` §4.1 says 18 raw numerical / 24 derived; actual contract is 14 raw / 28 derived | `data/processed/feature_lists.json`; `docs/FEATURE_DICTIONARY.md` | Low (documentation) |
| 10 | Doc inconsistency: `PHASE_2_DATA_PREPARATION.md` §2 says "70 rows in 35 duplicate feature profiles"; §6.2 says 56 extra rows in 52 multi-member groups / 21 mixed targets | `reports/partition_verification.json`; audited train+val | Low–Medium (documentation) |
| 11 | Stale project status: `PROJECT_OVERVIEW.md` / `PROJECT_PROGRESS_AND_PHASES.md` still say Phases 3–6 "Future/Not started" despite completed artefacts | `docs/PROJECT_OVERVIEW.md`, `docs/PROJECT_PROGRESS_AND_PHASES.md` | Low (documentation) |
| 12 | No dates beyond relative month labels; single snapshot | `docs/FEATURE_DICTIONARY.md` | High for any trend/portfolio analysis |

**Important nuance on duplicates:** `group_hash` is a **feature-profile fingerprint**, not a customer key. Identical profiles may belong to distinct clients. Deduplication or "customer" aggregation on this basis is therefore **not justified** without an explicit assumption.

---

## 5. Missing data or capabilities

**Verified absent (no file, table, schema, or documented definition):**

- Synthetic banking operations data (customers, accounts, loans, portfolios, transactions, products, balances history, payment events, collections, collateral).
- Persistent customer ID / customer master; account or loan IDs.
- Dates or time series (only relative `PAY_*` months; single snapshot).
- Exposure fields: outstanding principal, EAD, LGD, PD, expected loss, recoveries, collateral value.
- Product, channel, region/geography, tenure, income, bureau/credit-history, relationship depth.
- SQL database/schema, data warehouse, or policy corpus (Phase 9 not created).
- Formal segment definitions, risk grades, cut-point rules, or portfolio KPI definitions.
- Any business assumptions document that authorises proxy exposure or segment-level portfolio reporting.

**Available for Phase 7 (UCI-only):**
- 25,489 labelled client rows (train + validation) with 42 numerical + 9 categorical features.
- Documented derived features and month mapping.
- Train/validation partitions with zero ID/group overlap.
- Validation predicted probabilities from Phase 6 (`reports/phase6_shap_sample_metadata.csv`) and Phase 5 validation metrics/threshold analysis.
- Descriptive EDA cuts by `PAY_0`, `LIMIT_BAL`, age, demographics.

---

## 6. Risks and assumptions

### Verified facts
- Data is the **UCI Taiwan credit-card dataset (2005, NT$)** — real public research data, not synthetic, not UAE bank data, not a modern portfolio. Evidence: `docs/FEATURE_DICTIONARY.md`, `docs/PROJECT_OVERVIEW.md`, `TRANSFER_MANIFEST.json`.
- Single cross-sectional snapshot; no customer history or dates beyond relative months.
- `LIMIT_BAL` and `BILL_AMT*` are the only exposure-like fields; there is no outstanding principal, EAD, LGD, or recovery data.
- Test partition exists (`data/processed/test.csv`) but is outside Phase 7 scope and was not opened during the audit.
- Threshold 0.29 was validation-selected.

### Assumptions that would be required (must be explicit if used)
- `ID` treated as a client identifier for descriptive grouping — **only if** we accept it as a row/client proxy; it is not a persistent customer key.
- `group_hash` treated as a duplicate-profile grouping — **not** a customer/account key.
- `LIMIT_BAL` / `BILL_AMT*` treated as **exposure proxies** — not EAD; no loss-given-default or expected-loss claims.
- Validation score-band analysis treated as descriptive — acknowledging threshold-selection bias.
- Segment labels treated as **analysis artefacts**, not authoritative bank risk grades.

### Key risks
- **Unsupported business claims:** "portfolio trends", "vintage", "roll rates", "customer lifetime", "collections", "expected loss" are not computable from this data.
- **Clustering distortion:** correlated features, extreme ratio outliers, negative bills, and small/rare categories will destabilise distance-based clustering unless robustly scaled/transformed and small segments suppressed.
- **Leakage/selection:** using validation scores after threshold selection is mildly optimistic; test remains sealed.
- **Protected attributes:** `SEX`, `AGE`, `EDUCATION`, `MARRIAGE` are sensitive; any segmentation must avoid unfair or causal claims and should be justified for descriptive use only.
- **Synthetic-data boundary:** current project documentation says no synthetic data is planned. Generating it would require explicit authorisation, a schema/provenance spec, and strict separation from UCI data.

---

## 7. Recommended Phase 7 implementation scope

### Option A — UCI-only proxy analytics (recommended if Phase 7 must proceed now)
1. **Rule-based risk segments** on train + validation using documented, interpretable fields: `PAY_0`/delinquency, `avg_repayment_delay`/`max_repayment_delay`, `avg_credit_utilisation`, `LIMIT_BAL`, payment behaviour (`PAY_AMT*`, `total_payment_amount`). Define cut-points from train, report validation descriptively.
2. **Unsupervised clustering** on robustly scaled/transformed train features (winsorise/handle ratio outliers; exclude IDs/target/group_hash). Assign validation rows, check stability (seed 42, multiple starts), suppress tiny clusters, and document feature contributions. Treat clusters as **analysis segments**, not risk grades.
3. **Score-band analysis** on the 4,500 validation rows using Phase 6 predicted probabilities (descriptive), with threshold 0.29 shown as a **review flag**, not an approve/reject decision. State the validation-selection caveat.
4. **Proxy exposure metrics** (e.g. `LIMIT_BAL`, `BILL_AMT1`, `total_bill_amount`) explicitly labelled as proxies; **no EAD/LGD/expected-loss** claims.
5. **Hard boundaries:** no test data, no model retraining/tuning, no synthetic data, no causal/fairness claims; keep all outputs read-only/descriptive until approved.

### Option B — Defer true portfolio analytics
If the intent is genuine banking operations/portfolio analytics (accounts, loans, transactions, products, exposures), **defer Phase 7** until a separately approved synthetic-operations-data phase defines schema, provenance, relationships, and keeps that data strictly separate from UCI.

### Recommended decision for approval
Adopt **Option A** with the explicit label **"UCI credit-card proxy analytics — not bank portfolio analytics"**, or choose Option B if true operations data is required. Do not silently generate synthetic data.

---

## 8. Summary: verified vs assumed

| Claim | Status | Evidence |
|---|---|---|
| No synthetic banking/portfolio datasets exist | **VERIFIED** | `docs/PROJECT_OVERVIEW.md:63–69`; searches; ZIP inspection |
| Only UCI credit-card snapshot data exists | **VERIFIED** | `data/processed/*`; `feature_lists.json` |
| 42 num + 9 cat + 3 meta; 0 missing | **VERIFIED** | `feature_lists.json`; train/validation |
| Train 20,989 / val 4,500; zero ID/group overlap | **VERIFIED** | partition checks; `partition_verification.json` |
| `ID` is a row id; `group_hash` is a fingerprint | **VERIFIED** | `preprocess.py:149–157` |
| No accounts/loans/transactions/products | **VERIFIED** | file/schema inventory |
| `LIMIT_BAL`/`BILL_AMT` are exposure proxies only | **ASSUMPTION** (if used) | no EAD/principal fields |
| Validation score bands are unbiased | **NOT TRUE** (threshold selected on validation) | `reports/phase5_validation_metrics.csv` |
| Synthetic data may be needed for true portfolio analytics | **VERIFIED constraint** | `docs/PROJECT_OVERVIEW.md:63–69` |

---

**Audit complete. Awaiting review and approval before any Phase 7 implementation.**

# Phase 2 — Data Preparation and Evaluation Preparation

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System  
**Phase:** 2 — Data Preparation and Exploratory Data Analysis  
**Status:** Complete — **awaiting approval before Phase 3**  
**Root:** `D:\credit-risk-agentic-banking`

---

## 1. Overview

This phase prepared the UCI Default of Credit Card Clients dataset for modelling.
A reproducible preprocessing pipeline was built and executed. No models were trained,
no feature selection was performed, no GridSearchCV/Optuna was run, no synthetic data
was created, and no AI agent or dashboard was built.

**Pipeline script:** `scripts/preprocess.py`  
**EDA script:** `scripts/eda_report.py`  
**Input:** `data/raw/default of credit card clients.xls` (raw, unchanged from Phase 1)  
**Output:** `data/processed/` — clean CSVs, encoded/scaled CSVs, fitted transformers,
feature lists, partition verification report

---

## 2. Approved design decisions applied

| # | Decision | Implementation |
|---|----------|----------------|
| 1 | Drop `ID` from all model features | `ID` retained as a metadata column only; excluded from `numerical_columns` and `categorical_columns` in `feature_lists.json` |
| 2 | Keep `EDUCATION` codes 0, 5, 6 as separate categories | All 7 codes (0–6) preserved, one-hot encoded separately |
| 3 | Keep `MARRIAGE` code 0 as a separate category | All 4 codes (0–3) preserved, one-hot encoded separately |
| 4 | Preserve `PAY_*` codes -2, -1, 0, positive; treat as categorical | `PAY_0, PAY_2…PAY_6` one-hot encoded; no ordinal assumption |
| 5 | Keep all 30,000 rows | No rows dropped; 70 rows in 35 duplicate feature profiles retained |
| 6 | Feature-profile hash as grouping identifier (not a feature) | SHA-256 of all feature columns excluding ID/target; stored in `group_hash` metadata column; excluded from feature lists |
| 7 | Preserve negative `BILL_AMT` values; create negative-bill indicators | Negative bills kept raw; `negative_bill_1…6` binary indicators + `n_negative_bill_months` + `total_negative_bill_amount` added |
| 8 | Preserve original target: 1 = default, 0 = non-default | Target column unchanged, binary 0/1 |

---

## 3. Reproducible preprocessing pipeline

### 3.1 Steps executed (in order)

1. **Integrity gate** — SHA-256 of source ZIP and extracted `.xls` verified against Phase 1
   hashes. Pipeline aborts on mismatch.
2. **Load** — Workbook read once via `xlrd` with header auto-detection (row 2 is the real
   header; row 1 contains generic `X1…Y` labels).
3. **Feature-profile hash** — `group_hash` computed as SHA-256 of the concatenated string
   of all feature columns excluding `ID` and target. Used **only** for grouped splitting,
   never as a model feature.
4. **Column-role identification** — Numerical vs categorical split (see §4).
5. **Derived features** — 28 documented features created (see §5). All deterministic;
   original features preserved alongside derived ones.
6. **Stratified grouped split** — 70/15/15 train/validation/test by `group_hash`, stratified
   by group-level target. No group crosses partitions; both classes in every partition.
7. **Fit transformers on TRAIN ONLY** — `OneHotEncoder` (categoricals) and
   `StandardScaler` (numericals) fitted on the training partition, then applied to all
   three partitions. Never fitted on the full dataset.
8. **Save** — Clean CSVs, encoded/scaled CSVs, fitted transformers (pickle), feature lists
   (JSON), partition verification report (JSON).

### 3.2 Command to rerun

```powershell
cd D:\credit-risk-agentic-banking
python -m pip install -r requirements.txt
python scripts\preprocess.py
```

No arguments required. The script locates files relative to the project root.

---

## 4. Column-role identification

### 4.1 Numerical columns (42)

| Category | Columns |
|---|---|
| Raw numerical | `LIMIT_BAL`, `AGE`, `BILL_AMT1…6`, `PAY_AMT1…6` (18 cols) |
| Derived numerical | `avg_repayment_delay`, `max_repayment_delay`, `n_delayed_months`,<br>`n_paid_duly_months`, `n_revolving_months`, `total_bill_amount`,<br>`total_payment_amount`, `avg_credit_utilisation`,<br>`avg_payment_to_bill_ratio`, `n_negative_bill_months`,<br>`total_negative_bill_amount`, `negative_bill_1…6`,<br>`bill_change_1_to_2 … bill_change_5_to_6` (24 cols) |

### 4.2 Categorical columns (9)

| Category | Columns |
|---|---|
| Demographics | `SEX`, `EDUCATION`, `MARRIAGE` |
| Repayment status | `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6` |

All categorical columns are one-hot encoded. `EDUCATION` codes 0/5/6 and `MARRIAGE` code 0 are
retained as separate levels (no invented mappings). `PAY_*` codes -2/-1/0/positive are retained
as separate levels.

### 4.3 Metadata columns (excluded from model features)

`ID`, `group_hash`, `default payment next month`.

---

## 5. Derived features (28)

All deterministic; safe zero-denominator handling; original features preserved.

| Feature | Formula | Assumption / notes |
|---|---|---|
| `avg_repayment_delay` | mean(`max(0, PAY_*)`) over 6 months | Only positive PAY values count as delay months |
| `max_repayment_delay` | max(`max(0, PAY_*)`) over 6 months | -2/-1/0 treated as 0 delay |
| `n_delayed_months` | count(PAY_* > 0) | Months with any delay |
| `n_paid_duly_months` | count(PAY_* == -1) | Paid duly per official docs |
| `n_revolving_months` | count(PAY_* == 0) | Revolving credit (undocumented code, preserved) |
| `total_bill_amount` | sum(BILL_AMT1…6) | Six-month bill total |
| `total_payment_amount` | sum(PAY_AMT1…6) | Six-month payment total |
| `avg_credit_utilisation` | mean(BILL_AMT_i / LIMIT_BAL) | LIMIT_BAL ≥ 10,000 (verified), denominator safe |
| `pay_to_bill_ratio_i` | PAY_AMT_i / BILL_AMT_i | If BILL_AMT_i == 0 → ratio defined as 0 |
| `avg_payment_to_bill_ratio` | mean(pay_to_bill_ratio_1…6) | Safe-zero denominators per-month |
| `bill_change_{i-1}_to_{i}` | BILL_AMT_i − BILL_AMT_{i-1} | For i = 2…6 (Sep→Aug … May→Apr) |
| `negative_bill_i` | 1 if BILL_AMT_i < 0 else 0 | Negative = credit balance / overpayment |
| `n_negative_bill_months` | sum(negative_bill_1…6) | Count of months with credit balance |
| `total_negative_bill_amount` | sum(min(BILL_AMT_i, 0)) | Aggregate negative balances |

---

## 6. Train / Validation / Test partition (70/15/15)

Strategy: **stratified grouping by feature-profile hash**.

| Partition | Rows | % of data | Default count | Default % | Unique groups |
|---|---|---|---|---|---|
| Train | 20,989 | 69.96% | 4,642 | 22.1163% | 20,960 |
| Validation | 4,500 | 15.00% | 996 | 22.1333% | 4,492 |
| Test | 4,511 | 15.04% | 998 | 22.1237% | 4,492 |

### 6.1 Partition verification (all passed)

| Check | Result |
|---|---|
| No group crosses partitions | ✅ Pass (0 overlapping `group_hash` between partitions) |
| Both target classes in every partition | ✅ Pass (train/val/test all contain 0 and 1) |
| Class distribution reasonably balanced | ✅ Pass (22.12% ± 0.02pp across partitions) |
| `ID` excluded from model features | ✅ Pass |
| Target excluded from feature lists | ✅ Pass |

### 6.2 Notes on duplicate profiles

- 29,944 unique feature-profile groups from 30,000 rows (56 extra rows).
- 52 groups have more than one member (duplicate feature profiles).
- **21 groups have mixed targets** — identical feature profiles with different default
  outcomes (inherent label noise / missing distinguishing features). For these, the
  group-level target used for stratification is the first-observed target; this is
  approximate for those 21 groups but does not affect the no-crossing guarantee.
- All 30,000 rows retained; duplicate profiles kept as separate observations.

---

## 7. Files produced

| File | Description |
|---|---|
| `data/processed/train.csv` | Clean train partition (raw + derived features, target, metadata) |
| `data/processed/validation.csv` | Clean validation partition |
| `data/processed/test.csv` | Clean test partition |
| `data/processed/train_encoded.csv` | Train: scaled numericals + one-hot categoricals, ready for modelling |
| `data/processed/validation_encoded.csv` | Validation: encoded + scaled |
| `data/processed/test_encoded.csv` | Test: encoded + scaled |
| `data/processed/transformers/onehot_encoder.pkl` | Fitted on train categoricals only |
| `data/processed/transformers/standard_scaler.pkl` | Fitted on train numericals only |
| `data/processed/feature_lists.json` | Column roles, derived columns, month mappings |
| `reports/partition_verification.json` | Partition verification results |
| `reports/eda/EDA_REPORT.md` | Exploratory data analysis report |
| `reports/eda/eda_statistics.json` | EDA statistics payload |
| `docs/PHASE_2_DATA_PREPARATION.md` | This document |
| `docs/EDA_REPORT.md` | EDA summary document |
| `docs/FEATURE_DICTIONARY.md` | Complete feature dictionary |

---

## 8. What was deliberately NOT done (per rules)

- ❌ No model training
- ❌ No GridSearchCV / Optuna / hyperparameter optimisation
- ❌ No feature selection
- ❌ No synthetic data creation
- ❌ No AI agent or dashboard
- ❌ No target encoding
- ❌ No fitting of encoders/scalers on the full dataset

---

## 9. Unresolved issues / decisions already made

All Phase 2 design decisions were pre-approved. One observation for Phase 3 awareness:

- **21 mixed-target duplicate-profile groups** — identical features, different labels. This is
  inherent label noise; no action taken in Phase 2. Phase 3 modelling should be aware that
  perfect separation is impossible for these rows.

**Ready for Phase 3 (modelling) upon approval.** The RTX 4060 laptop should be used for
training; the encoded CSVs (`*_encoded.csv`) are ready to load as X/y.

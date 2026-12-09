# Phase 3 — Read-Only Technical Audit

**Date:** 2026-12-08
**Scope:** READ-ONLY audit of the Phase 3 implementation before Phase 4.
**Rule compliance:** No files modified. No models retrained. No hyperparameters tuned. Test set not accessed.
**Files inspected:** `scripts/phase3_train.py`, `scripts/preprocess.py`,
`data/processed/transformers/{standard_scaler.pkl,onehot_encoder.pkl}`,
`data/processed/train_encoded.csv`, `data/processed/validation_encoded.csv`,
`data/processed/train.csv`, `data/processed/feature_lists.json`,
`docs/PHASE_2_DATA_PREPARATION.md`, `docs/PHASE_3_RESULTS.md`, `reports/phase3_run.log`.

---

## 0. Audit summary

| # | Audit item | Verdict |
|---|---|---|
| 1a | Preprocessing fitted on **entire train partition before** StratifiedGroupKFold | **WARNING** (confirmed leakage; unsupervised, low–moderate) |
| 1b | Pre-encoded train features reused across all 5 CV folds | **WARNING** (confirmed) |
| 1c | Cross-fold information leakage explained | **WARNING** (documented below) |
| 1d | CV results must be recalculated with fold-specific preprocessing | **WARNING** (recommended, not blocking) |
| 1e | Validation transformed exclusively with train-fitted transformers | **PASS** |
| 2a | `StratifiedGroupKFold` given `groups=group_hash` | **PASS** |
| 2b | Duplicate-profile groups never cross CV train/val folds | **PASS** |
| 2c | `group_hash` excluded from model features | **PASS** |
| 3a | `ID` and `TARGET` excluded from model features | **PASS** |
| 3b | 117 feature columns and their source verified | **PASS** |
| 3c | `PAY_*` handled as categorical | **PASS** |
| 3d | Derived repayment features (`avg_repayment_delay`, etc.) verified | **PASS** (with note on redundancy) |
| 3e | Target leakage / questionable feature engineering | **PASS** (no target leakage; minor redundancy flagged) |
| 4a | ROC-AUC, AP, Brier, precision, recall, F1 formulas correct | **PASS** |
| 4b | Probabilities used for ROC-AUC, PR-AUC, Brier | **PASS** |
| 4c | Threshold 0.5 used only for threshold-dependent metrics | **PASS** |
| 4d | Validation not used during CV fitting | **PASS** |
| 5a | Random seeds and model configurations fixed/documented | **PASS** |
| 5b | ~1.13 GB artifact size explained | **PASS** (with storage recommendation) |
| 5c | `requirements.txt` accurately represents actual environment | **FAIL** |

**Overall:** The implementation is methodologically sound for Phase 3's purpose. The one real
methodological defect is the **preprocessing-before-CV leakage** (item 1), which affects the CV
mean/std slightly but **not** the validation-based model ranking. The one environment defect is
an **inaccurate `requirements.txt`** (item 5c), which undermines reproducibility. Neither
requires a Phase 4 blocker for the final validation comparison, but both should be corrected
before any leakage-critical reporting or redistribution.

---

## 1. Preprocessing and cross-validation leakage

### 1a — Were StandardScaler and OneHotEncoder fitted on the entire training partition before StratifiedGroupKFold? — **WARNING (confirmed: YES)**

Evidence:
- `preprocess.py` `main()` line 515: `transformers = fit_transformers(parts["train"], columns)` — fit on the **whole** training partition (all 20,989 rows) in Phase 2.
- `fit_transformers()` (lines 320–349) fits `OneHotEncoder` on all train categoricals and
  `StandardScaler` on all train numericals; `transform_partition()` then writes the encoded CSVs.
- `phase3_train.py` `load_data()` (lines 61–80) reads the **already encoded** `train_encoded.csv`
  and immediately builds `Xtr = train[features].to_numpy(...)`. No per-fold preprocessing occurs.
- Read-only confirmation: `standard_scaler.pkl` has `mean_` exactly equal to the full-train mean
  of every numerical column (`max|mean − trainmean| = 0.0`); `n_features_in_ = 42`. The encoder
  was fit on the full train partition (`n_features_in_ = 9`; 75 output categories).

So yes: scaler mean/std and OHE category vocabulary were computed over all 20,989 train rows
**before** the 5-fold `StratifiedGroupKFold` split.

### 1b — Were pre-encoded training features reused across all five CV folds? — **WARNING (confirmed: YES)**

`phase3_train.py` lines 159–186: the SAME `Xtr` (already scaled/encoded) is passed to
`sgkf.split(Xtr, ytr, groups=gtr)` and then `clf.fit(Xtr[tr_idx], ...)` for every fold. There is
no fold-local transformer; the encoded matrix is reused unchanged across all folds.

### 1c — Exactly what information crossed fold boundaries? — **WARNING**

Within each CV fold, the fold's held-out ("test") rows are a subset of the 20,989 training rows
that were used to fit the transformers. Therefore:

- **StandardScaler:** each numerical feature's global train `mean_` and `scale_` (std) were
  computed using all 20,989 rows, including the ~4,198 rows held out in each fold. Those held-out
  values contributed to the centering/scaling parameters applied to the fold-training data. In
  effect, the fold model is trained on features whose scaling "knew about" the fold-validation
  rows.
- **OneHotEncoder:** the category vocabulary per categorical column (e.g., discrete `PAY_*` and
  `EDUCATION`/`MARRIAGE` levels) was learned from all 20,989 rows. A category observed only in a
  fold's held-out rows would still be present in the global encoded matrix. The encoder uses
  `handle_unknown="ignore"`, but unknown-handling only matters for data outside the fit set;
  here the fit set already includes every fold's test rows.
- **Target information:** NOT leaked. The scaler/encoder are **unsupervised** and never see the
  target. `class_weight` and model fitting use only the fold-training targets. `group_hash`
  (which excludes the target) is used only for grouping. So there is **no target leakage**, only
  preprocessing-statistic leakage.

**Severity:** LOW–MODERATE.
- This is the classic "fit preprocessing before cross-validation" issue.
- Because the transforms are unsupervised and estimated from ~17k vs ~21k rows, the influence of
  one fold's held-out rows on the global mean/std is small; expected bias in ROC-AUC/PR-AUC is
  typically negligible (order 1e-3 or less), and fold-to-fold std (≈0.01) dwarfs it.
- Crucially, the **validation metrics** (Section 4) are unaffected: validation was transformed
  with transformers fit on train only, and the final model is refit on the full train set with
  those same train-only transformers. So model **ranking and selection are not compromised**.

### 1d — Do CV results need recalculation with fold-specific pipelines? — **WARNING (recommended, not blocking)**

For a strictly leakage-free CV estimate, yes: CV should be recomputed by wrapping
`StandardScaler` + `OneHotEncoder` + classifier in an `sklearn.pipeline.Pipeline` and fitting the
whole pipeline **inside** each `StratifiedGroupKFold` training split (operating on the clean
`train.csv` with raw+derived features, `group_hash` groups). This guarantees the scaler/encoder
see only each fold's training rows.

Recommendation (do NOT apply now):
- Recompute CV ROC-AUC/PR-AUC/F1/Brier with per-fold `Pipeline` on `data/processed/train.csv`.
- Compare to the recorded CV numbers; expect small (sub-0.005) differences.
- Keep the cleaned-up CV as the reported training-only estimate; retain the existing validation
  numbers, which are already clean.
- Not a Phase 4 blocker: final candidate ranking is driven by validation PR-AUC, which is leak-free.

### 1e — Was validation transformed exclusively with training-fitted transformers? — **PASS**

- `preprocess.py` `main()` lines 514–521: transformers fit on `parts["train"]`, then
  `transform_partition()` is applied to train, validation (and test) — validation is only
  **transformed**, never fit.
- Read-only confirmation: `validation_encoded.csv` has the exact same 117 feature columns as
  `train_encoded.csv` (same order); scaler/encoder were fit on train only (`mean_` == train mean,
  verified above; `change due to fit = 0.0` vs train).
- The 2 validation rows with unseen `PAY` levels map to all-zero one-hot rows via
  `handle_unknown="ignore"` (documented in `VERIFICATION_REPORT.md` §5.2) — expected, benign.
- Severity: none. Correction: none.

---

## 2. Group-aware validation

### 2a — Was `StratifiedGroupKFold` actually given `groups=group_hash`? — **PASS**

`phase3_train.py`:
- line 77: `gtr = train[group].to_numpy()` where `group = fl["group_hash_column"]` (`"group_hash"`).
- lines 163–165: `sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`;
  `folds = list(sgkf.split(Xtr, ytr, groups=gtr))`.
- `reports/phase3_run.log` line 3: `StratifiedGroupKFold folds: 5`.

Confirmed the groups argument is the real `group_hash` column, not a placeholder.

### 2b — Do duplicate-profile groups ever cross CV train/validation folds? — **PASS**

Read-only replication of the exact split (`n_splits=5, shuffle=True, random_state=42`, groups =
`group_hash`) produced:

| Fold | Train rows | Test rows | Group overlap | Test positive rate |
|---|---:|---:|---:|---:|
| 1 | 16,791 | 4,198 | 0 | 0.2211 |
| 2 | 16,791 | 4,198 | 0 | 0.2211 |
| 3 | 16,791 | 4,198 | 0 | 0.2213 |
| 4 | 16,791 | 4,198 | 0 | 0.2213 |
| 5 | 16,792 | 4,197 | 0 | 0.2211 |

Total group overlap across all folds: **0**. `group_hash` uniquely identifies a feature profile
(truncated SHA-256, 16 hex chars); all rows sharing a profile stay together in one fold.
Train↔validation `group_hash` overlap is also **0** (partition-level groups never cross).
Severity: none.

*Note:* 7 groups within the train partition have mixed targets (identical features, different
labels) — inherent label noise. `StratifiedGroupKFold` keeps such groups whole, so no
cross-fold duplication occurs; stratification is approximate for those 7 groups but fold positive
rates are highly consistent (0.2211–0.2213). Not a defect.

### 2c — Was `group_hash` excluded from model features? — **PASS**

- `feature_lists.json`: `metadata_columns = ["ID", "group_hash", "default payment next month"]`.
- `phase3_train.py` line 70: `features = [c for c in train.columns if c not in meta]`.
- line 72: `assert target not in features and "ID" not in features and group not in features`.
- Read-only check: `group_hash` present as metadata column in the encoded CSV but **not** in the
  117-feature list; `ID in features=False`, target in features=False, `group_hash` in
  features=False.

---

## 3. Feature and target integrity

### 3a — `ID` and `TARGET` excluded from model features? — **PASS**

Confirmed by the metadata exclusion above and the explicit assertions in `phase3_train.py`
(lines 71–73). The encoded tables have 120 columns = 3 metadata (`ID`, `group_hash`,
`default payment next month`) + 117 features. With only 117 used, the three metadata columns are
provably excluded.

### 3b — The 117 feature columns and their source — **PASS**

- 120 total columns − 3 metadata = **117 features**.
- **42 scaled numerical** (`*__scaled`) + **75 one-hot categorical** = 117. Verified counts:
  one-hot categories per column = `[2, 7, 4, 11, 10, 11, 11, 9, 10]` = **75**.
- 42 numericals = 14 raw numeric (`LIMIT_BAL`, `AGE`, `BILL_AMT1–6`, `PAY_AMT1–6`) + 28 derived.
- 9 categoricals = `SEX`, `EDUCATION`, `MARRIAGE`, `PAY_0`, `PAY_2–PAY_6`.
- Train and validation have the **identical** 117 feature columns in the same order.

### 3c — Were `PAY_*` handled as categorical? — **PASS**

`preprocess.py` `CATEGORICAL_RAW` includes `PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6`; one-hot
columns exist (e.g., `PAY_0_-2, PAY_0_-1, PAY_0_0, PAY_0_1, …`), with all documented levels
(−2/−1/0/positive) kept as separate categories. Codes are preserved, not ordinally mapped.

### 3d — How `avg_repayment_delay` and other derived repayment features were calculated — **PASS (note: redundancy)**

From `preprocess.py` `create_derived_features()` (lines 160–226), all deterministic and
target-independent:
- `delay_matrix = max(PAY_*, 0)` (i.e., −2/−1/0 → 0; positive values = months delayed).
- `avg_repayment_delay = mean(delay_matrix)` over the 6 months.
- `max_repayment_delay = max(delay_matrix)`.
- `n_delayed_months = count(PAY_* > 0)`.
- `n_paid_duly_months = count(PAY_* == -1)`; `n_revolving_months = count(PAY_* == 0)`.
- `total_bill_amount = Σ BILL_AMT_i`; `total_payment_amount = Σ PAY_AMT_i`.
- `avg_credit_utilisation = mean(BILL_AMT_i / LIMIT_BAL)` (LIMIT_BAL ≥ 10,000 → safe).
- `pay_to_bill_ratio_i = PAY_AMT_i / BILL_AMT_i` (0 when BILL_AMT_i == 0), plus their mean.
- `bill_change_{i-1}_to_{i} = BILL_AMT_i − BILL_AMT_{i-1}` for i=2..6.
- negative-bill indicators + counts/sums.

These use only feature columns (never the target), so they are leakage-free. **Informational
note:** because the raw `PAY_*` categoricals are also included, the derived delay aggregates are
deterministic functions of features already present → redundancy/multicollinearity (not leakage).
This matters for LogisticRegression coefficient interpretation but not for tree models or
correctness. Severity: informational.

### 3e — Possible target leakage or questionable feature engineering — **PASS (no target leakage; minor notes)**

- **No target leakage found.** `group_hash` excludes the target; derived features never reference
  the target; transformers are unsupervised; model fitting respects fold/partition boundaries.
- Minor notes (not defects):
  - Redundancy between raw `PAY_*` categoricals and derived delay stats (above).
  - `OneHotEncoder(drop=None)` uses full dummy coding → exact collinearity within each
    categorical block. Harmless for trees, regularized for L2 LogisticRegression, but not
    ideal for unregularized linear inference. Informational.
  - `pay_to_bill_ratio_i` can be extreme when a bill is small and a payment large; scaled values
    may be outliers that affect the linear model. Informational; tree models robust.

---

## 4. Model evaluation

### 4a — Correctness of ROC-AUC, average precision, Brier, precision, recall, F1 — **PASS**

`phase3_train.py` `compute_metrics()` (lines 83–92) uses the standard sklearn implementations:
- `roc_auc_score(y_true, y_prob)` — ROC-AUC.
- `average_precision_score(y_true, y_prob)` — PR-AUC (average precision), appropriate for the
  imbalanced positive class.
- `brier_score_loss(y_true, y_prob)` — Brier.
- `precision_score/recall_score/f1_score(y_true, y_pred, zero_division=0)` at threshold 0.5.
All are called with correct argument order (y_true, y_score/pred). Values in
`phase3_model_comparison.csv/.json` match the log.

### 4b — Probabilities used for ROC-AUC, PR-AUC, Brier — **PASS**

Probabilities come from `clf.predict_proba(X)[:, 1]` (lines 181–182 for folds, 202 for
validation) and are passed directly to ROC-AUC/AP/Brier. Thresholding to hard labels is applied
only for precision/recall/F1 (line 84). Correct.

### 4c — Threshold 0.5 used only for threshold-dependent metrics — **PASS**

`THRESHOLD = 0.5` (line 58) is used solely to form `y_pred` inside `compute_metrics` for
precision/recall/F1. ROC-AUC, PR-AUC and Brier use the continuous probabilities and are
threshold-independent. Correct.

### 4d — Validation not used during CV fitting — **PASS**

CV folds are built from `Xtr, ytr, gtr` only (lines 163–165); each fold fits on `Xtr[tr_idx]`
and scores on `Xtr[te_idx]`. The validation arrays `Xva, yva` are first touched only after the
full-train refit (lines 199–204). No validation row enters any CV fit or fold statistic. Correct.

---

## 5. Reproducibility and artifacts

### 5a — Random seeds and model configurations — **PASS**

- Global `SEED = 42`; `StratifiedGroupKFold(..., shuffle=True, random_state=42)`.
- All estimators take `random_state=42` (`Dummy`, `LogisticRegression`, `RandomForest`,
  `ExtraTrees`, `HistGradientBoosting`; optional XGBoost/LightGBM/CatBoost also seed 42).
- Fixed hyperparameters documented (see Phase 3 report §2): LogReg `max_iter=5000`; forests
  `n_estimators=300, n_jobs=-1`; HistGB `max_iter=300`; only `class_weight` varies.
- Phase 2 split also uses `random_state=42` for both `StratifiedShuffleSplit` stages.
- Determinism caveat: forests use `n_jobs=-1`; results remain deterministic given fixed
  `random_state`, but exact floating-point tie-breaking can vary marginally across platforms.
  Informational only.

### 5b — Why fitted artifacts occupy ~1.13 GB — **PASS (with storage recommendation)**

Measured sizes:
| Artifact | Size |
|---|---:|
| `extra_trees_balanced_subsample.joblib` | ~406 MB |
| `extra_trees_None.joblib` | ~386 MB |
| `random_forest_balanced_subsample.joblib` | ~151 MB |
| `random_forest_None.joblib` | ~138 MB |
| `hist_gb_None.joblib` | ~248 KB |
| `hist_gb_balanced.joblib` | ~188 KB |
| `logreg_*.joblib` | ~1.8 KB each |
| `dummy_stratified.joblib` | 583 B |
| **Total** | **≈1.1 GB** |

Explanation: `ExtraTrees` and `RandomForest` each store **300 fully-grown, unpruned trees** with
no `max_depth`/`min_samples_leaf` cap, fit on 20,989×117; each tree serializes every split node
and value, giving hundreds of MB per forest. `joblib.dump` is called with **no compression**.
HistGB (leaf-based, histogram) and linear/dummy models are tiny. This is expected, not a bug —
but it exhausted disk on a machine that already had ~3.4 GB free.

Recommendation (do NOT apply now; would require retrain/serialize): use `joblib.dump(..., compress=3)`
(often 3–10× smaller), and/or cap tree complexity (`max_depth`, `min_samples_leaf`), or persist
only the selected Phase 4 models. Not a correctness issue.

### 5c — Does `requirements.txt` accurately represent the actual environment? — **FAIL**

Recorded `requirements.txt`:
```
pandas==2.3.3
numpy==2.4.3
xlrd==2.0.2
openpyxl>=3.1.0
```
Actual environment used for Phase 3:
| Package | requirements.txt | Actual (Phase 3 venv) | Match |
|---|---|---|---|
| Python | (unspecified) | 3.14.4 | n/a |
| pandas | 2.3.3 | **3.0.3** | ✗ |
| numpy | 2.4.3 | **2.3.5** | ✗ |
| scikit-learn | **absent** | **1.9.0** | ✗ (missing) |
| scipy | **absent** | **1.18.0** | ✗ (missing) |
| joblib | **absent** | **1.5.3** | ✗ (missing) |
| xlrd | 2.0.2 | not needed in Phase 3 | included unnecessarily |
| openpyxl | ≥3.1.0 | not needed in Phase 3 | included unnecessarily |

So `requirements.txt` does **not** reproduce the environment: it pins wrong pandas/numpy
versions and omits the three libraries the pipeline actually imports (`scikit-learn`, `scipy`,
`joblib`). This is a genuine reproducibility defect.

**Severity:** MODERATE (reproducibility/onboarding; does not affect the already-produced results).
**Correction (do NOT apply now):** regenerate `requirements.txt` from the actual venv, e.g.
`pandas==3.0.3`, `numpy==2.3.5`, `scikit-learn==1.9.0`, `scipy==1.18.0`, `joblib==1.5.3`
(and keep `xlrd`/`openpyxl` only if raw `.xls`/`.xlsx` work is retained). Optionally record the
Python version (3.14.4). Note: `VERIFICATION_REPORT.md` §6 already flagged this mismatch.

---

## 6. Recommendations (no changes applied)

Priority order:
1. **[WARNING, recommended] Remove CV preprocessing leakage.** Recompute training-only CV with a
   fold-local `Pipeline(StandardScaler, OneHotEncoder, clf)` over raw/derived `train.csv` grouped
   by `group_hash`. Expected small metric shifts; validation-based ranking stands. Do this before
   the CV numbers are cited as strictly leakage-free.
2. **[FAIL, required for reproducibility] Fix `requirements.txt`** to the actual versions and add
   the missing `scikit-learn`, `scipy`, `joblib`; optionally pin Python 3.14.4.
3. **[Informational] Artifact size:** compress or complexity-cap forest artifacts before
   redistribution; consider persisting only Phase 4 finalists.
4. **[Informational] Redundancy/collinearity:** be aware that raw `PAY_*` categoricals and derived
   delay stats are redundant, and full dummy coding creates within-block collinearity — relevant
   for linear-model coefficient interpretation in Phase 4.
5. **[Note] Label noise:** 7 mixed-target duplicate-profile groups exist in train (21 across the
   full dataset per Phase 2 doc); perfect separation is impossible for these rows. No action.

---

## 7. Explicit confirmations

- Test set: **never accessed** during this audit; no `*_test_encoded.csv` exists in
  `data/processed/`. No test metric was read or computed.
- No files modified; no models retrained; no hyperparameters tuned; no SHAP run.
- All numeric findings above were produced by **read-only** loading of existing CSVs, pickles and
  logs. Confusion-matrix values from the prior Phase 3 report were derived from recorded
  precision/recall and fixed class counts, not from any new model run.

**END OF AUDIT. Stopping here. No fixes applied. Phase 4 not started.**

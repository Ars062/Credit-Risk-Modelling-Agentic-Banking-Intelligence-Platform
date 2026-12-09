# Phase 3 — Methodology Correction Report (Leakage-Free CV + Reproducibility)

**Date:** 2026-12-08
**Scope:** Controlled Phase 3 correction ONLY. **Not Phase 4. No hyperparameter tuning.**
**Trigger:** Audit (`docs/PHASE_3_AUDIT.md`) confirmed preprocessing-before-CV leakage (WARNING)
and an inaccurate `requirements.txt` (FAIL).

---

## 1. Files changed and created

**Created (new):**
| Path | Purpose |
|---|---|
| `scripts/phase3_corrected_cv.py` | Fold-local leakage-free CV pipeline (reads `train.csv` only) |
| `reports/phase3_corrected_cv.csv` | Corrected CV metrics (mean/std), all 9 variants |
| `reports/phase3_corrected_cv.json` | Corrected CV metrics + per-fold detail |
| `reports/phase3_corrected_cv.log` | Full corrected-CV log incl. verification checks |
| `docs/PHASE_3_CORRECTION_REPORT.md` | This report |

**Modified (one file):**
| Path | Change |
|---|---|
| `requirements.txt` | Corrected to actual installed versions of the 5 direct deps; raw-`.xls` extras demoted to commented optional |

**Deliberately left unchanged (verified byte-identical by MD5):**
- `reports/phase3_model_comparison.csv` → `f8fbd81a3e33c5a1379c33f440ff1fd5`
- `reports/phase3_model_comparison.json` → `e9cf4adeb9683f4df3a05ebfe566fe6e`
- `reports/phase3_run.log` → `450a282de31e860b15ecc35b30e5f04c`
- `scripts/phase3_train.py`, `scripts/preprocess.py`, `data/processed/*`, `data/processed/transformers/*`, and all existing `models/phase3/*.joblib`.
- **No new model artifacts were written** (`models/phase3/` still holds exactly the original 9 files).

---

## 2. Exact fold-local preprocessing design

The corrected CV uses the existing cleaned, feature-engineered `data/processed/train.csv`
(20,989 rows × 42 numerical + 9 categorical raw/derived features). Per fold, a single
`Pipeline` encapsulates preprocessing **and** the classifier, and is cloned/fit afresh:

```
ColumnTransformer(
    ("num", StandardScaler(),            numerical_columns=42),   # fit on fold-train only
    ("cat", OneHotEncoder(handle_unknown="ignore",
                          sparse_output=False), categorical_columns=9),
    remainder="drop"
)
→ Pipeline([("prep", ColumnTransformer), ("clf", <classifier>)])
```

- Feature definitions come verbatim from `feature_lists.json`
  (`numerical_columns`, `categorical_columns`).
- Categoricals are cast to `str` before encoding (stateless cast, matching Phase 2 semantics;
  introduces no fitted parameters and therefore cannot leak).
- **`ID`, `TARGET` (`default payment next month`) and `group_hash` are excluded** from the
  feature matrix (asserted in `load_train()`); `group_hash` is used **only** as `groups=`.
- CV split (computed once, reused by all models for fairness):
  `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` over `groups=group_hash`.
- For each fold: `pipe.fit(X.iloc[tr_idx], y[tr_idx])` (scaler + encoder fit **only** on that
  fold's training rows) → `pipe.predict_proba(X.iloc[te_idx])[:, 1]` (held-out rows transformed
  by the same fold-fitted preprocessing).
- Metrics: `roc_auc_score`, `average_precision_score` (PR-AUC), `brier_score_loss` on the
  **probabilities**; `precision/recall/f1` on `y_pred = (prob >= 0.5)`.
- **Same model families, hyperparameters and class_weight variants as Phase 3** (Dummy,
  LogisticRegression `max_iter=5000`, RandomForest/ExtraTrees `n_estimators=300`, HistGB
  `max_iter=300`; `None` vs `balanced` / `balanced_subsample`). **No new models, no tuning.**
- Only `train.csv` is read; the validation and test partitions are never opened.

---

## 3. Corrected CV metrics (Training-only, 5-fold StratifiedGroupKFold, fold-local preprocessing)

Sorted by corrected CV PR-AUC. Mean ± std across the 5 grouped folds.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| `hist_gb_balanced` | 0.7794 ± 0.0112 | **0.5513 ± 0.0198** | 0.4601 | 0.6275 | **0.5308** | 0.1757 |
| `hist_gb_None` | **0.7819 ± 0.0105** | 0.5511 ± 0.0153 | 0.6662 | 0.3723 | 0.4776 | **0.1345** |
| `random_forest_None` | 0.7696 ± 0.0064 | 0.5385 ± 0.0111 | 0.6458 | 0.3751 | 0.4745 | 0.1376 |
| `random_forest_balanced_subsample` | 0.7707 ± 0.0077 | 0.5370 ± 0.0133 | 0.6553 | 0.3464 | 0.4532 | 0.1375 |
| `logreg_None` | 0.7701 ± 0.0086 | 0.5369 ± 0.0128 | 0.6854 | 0.3582 | 0.4703 | 0.1360 |
| `logreg_balanced` | 0.7701 ± 0.0080 | 0.5347 ± 0.0117 | 0.4622 | 0.6127 | 0.5269 | 0.1844 |
| `extra_trees_None` | 0.7487 ± 0.0082 | 0.5103 ± 0.0155 | 0.6059 | 0.3731 | 0.4617 | 0.1439 |
| `extra_trees_balanced_subsample` | 0.7496 ± 0.0094 | 0.5098 ± 0.0159 | 0.6113 | 0.3645 | 0.4566 | 0.1436 |
| `dummy_stratified` | 0.4975 ± 0.0095 | 0.2205 ± 0.0031 | 0.2173 | 0.2165 | 0.2169 | 0.3458 |

Full per-fold values are in `reports/phase3_corrected_cv.json` (`per_fold`) and the log.

---

## 4. Comparison against original Phase 3 CV metrics

Δ = corrected − original (mean values). Original values are the untouched
`reports/phase3_model_comparison.json`.

| Model | Δ ROC-AUC | Δ PR-AUC | Δ F1 | Δ Brier |
|---|---:|---:|---:|---:|
| `hist_gb_None` | +0.00000 | +0.00000 | +0.00000 | +0.00000 |
| `hist_gb_balanced` | +0.00000 | +0.00000 | +0.00000 | +0.00000 |
| `dummy_stratified` | +0.00000 | +0.00000 | +0.00000 | +0.00000 |
| `random_forest_None` | +0.00107 | +0.00132 | −0.00219 | −0.00025 |
| `random_forest_balanced_subsample` | +0.00025 | +0.00081 | −0.00234 | −0.00008 |
| `logreg_None` | +0.00006 | +0.00027 | −0.00054 | −0.00000 |
| `logreg_balanced` | +0.00000 | +0.00021 | −0.00004 | −0.00000 |
| `extra_trees_None` | −0.00023 | −0.00093 | −0.00111 | +0.00010 |
| `extra_trees_balanced_subsample` | −0.00023 | −0.00071 | +0.00090 | +0.00009 |

**Maximum absolute differences:** ROC-AUC 0.00107, PR-AUC 0.00132, F1 0.00234, Brier 0.00025.
All differences are far smaller than the fold-to-fold standard deviations (≈0.006–0.02),
i.e. well within noise.

**Why the differences are so small (and why some are exactly zero):**
- **HistGradientBoosting (both variants) and Dummy: Δ = 0.00000.** StandardScaler is a
  per-feature monotonic affine transform that does not change tree split ordering; and
  HistGradientBoosting uses no random feature subsampling, so the (at most one) fold-missing
  one-hot level becomes a constant all-zero column that is ignored. Results are therefore
  reproducibly identical.
- **RandomForest / ExtraTrees: tiny (≤0.0013).** Trees are also scaling-invariant, but their
  random `max_features=√p` subsampling is sensitive to the exact number of one-hot columns,
  which can differ by one column in folds where a categorical level is absent. This perturbs
  which features each split considers → sub-1e-3 shuffles in AUC/PR.
- **LogisticRegression: tiny (≤0.0003).** Linear models are the only ones genuinely sensitive to
  scaling; fitting the scaler per fold changes feature centering/scale slightly, producing
  negligible metric movement at this sample size.

**Conclusion:** The original preprocessing-before-CV leakage was real but numerically
**negligible** (~1e-3 AUC), exactly as predicted in the audit (severity LOW–MODERATE). The
correction is still the methodologically correct approach and is now in place for the record.

---

## 5. Did model rankings change?

**Top-3 ranking is unchanged** (by both PR-AUC and ROC-AUC):

| Rank (PR-AUC) | Original | Corrected |
|---|---|---|
| 1 | `hist_gb_balanced` (0.5513) | `hist_gb_balanced` (0.5513) |
| 2 | `hist_gb_None` (0.5511) | `hist_gb_None` (0.5511) |
| 3 | `random_forest_None` (0.5372) | `random_forest_None` (0.5385) |

The only movement is a **statistical tie swap at ranks 4/5**: `logreg_None` and
`random_forest_balanced_subsample` exchange places (0.5369 vs 0.5370, a 0.00013 gap). Ranks 6–9
(`logreg_balanced`, `extra_trees_None`, `extra_trees_balanced_subsample`, `dummy_stratified`)
are unchanged. **No material ranking change.** The Phase 3 model-selection conclusions hold.

---

## 6. Requirements changes

`requirements.txt` was corrected from the stale Phase-1 pins to the **actual active environment**
(project `.venv`, Python 3.14.4):

| Package | Before | After |
|---|---|---|
| pandas | 2.3.3 | **3.0.3** |
| numpy | 2.4.3 | **2.3.5** |
| scikit-learn | *(missing)* | **1.9.0** |
| scipy | *(missing)* | **1.18.0** |
| joblib | *(missing)* | **1.5.3** |
| xlrd | 2.0.2 | commented optional (raw `.xls` ingestion only; not installed/needed for Phase 3) |
| openpyxl | ≥3.1.0 | commented optional (not installed/needed for Phase 3) |
| Python | (unspecified) | recorded in a comment: 3.14.4 |

No packages were upgraded, downgraded, or reinstalled; only the declaration file changed.

---

## 7. Validation results preserved

The corrected run **did not touch the validation partition**. `scripts/phase3_corrected_cv.py`
reads only `data/processed/train.csv`; the held-out validation split is never loaded, transformed
or scored. Therefore all previously reported validation metrics (ROC-AUC, PR-AUC, precision,
recall, F1, Brier in `docs/PHASE_3_RESULTS.md` and `reports/phase3_model_comparison.*`) remain
unchanged and valid — validation was already leak-free (train-only transformers, full-train
refit). The original Phase 3 report files are byte-identical (MD5 unchanged).

---

## 8. Test set untouched

- No `data/processed/*test*_encoded.csv` exists in the transfer, and the corrected script reads
  only `train.csv`.
- No test partition was loaded, transformed, scored, or referenced.
- The test set remains absent and unused, exactly as in Phase 3.

---

## 9. Verification checklist

| Check | Result |
|---|---|
| Each fold fits its own scaler & encoder | **PASS** — pipeline cloned/fit per fold; log shows fold-1 scaler `max|fold_mean − fold_train_mean| = 1.64e-14` and differs from the global train mean by **847.03** (proves not global) |
| No fold's held-out rows influence its preprocessing | **PASS** — `fit` called only on `X.iloc[tr_idx]`; `transform` on `X.iloc[te_idx]` |
| No group crosses fold boundaries | **PASS** — overlap = 0 on all 5 folds (train 16,791 / test 4,198; fold-5 16,792 / 4,197) |
| No `ID`/`TARGET`/`group_hash` enters features | **PASS** — asserted in `load_train()`; `group_hash` used only as `groups=` |
| All five folds complete | **PASS** — `n_folds = 5` for all 9 models |
| All metrics finite | **PASS** — asserted + re-checked; no NaN/inf |
| Original Phase 3 reports unchanged | **PASS** — MD5s match pre-correction values |
| No test data accessed | **PASS** — only `train.csv` read; no `*test*` files |
| No Phase 4 tuning performed | **PASS** — identical configs; no search; no new models |

**Note on per-fold OHE vocabulary:** in some folds a rare categorical level is absent from the
fold-training rows (e.g. fold-1 `PAY_4` has 10 instead of 11 levels). This is *correct*
fold-local behavior — the encoder simply has no such level for that fold, and `handle_unknown=
"ignore"` maps any such held-out value to all-zeros. This is precisely the leakage the correction
removes.

---

## 10. Warnings / unresolved issues

1. **Negligible but non-zero RF/ExtraTrees/LogReg deltas** (~1e-3) are expected from fold-local
   preprocessing and do not affect conclusions. No action required.
2. **`xlrd`/`openpyxl` remain uninstalled** (they were never installed in the Phase 3 venv). They
   are only needed to re-ingest raw `.xls`/`.xlsx` in Phase 1/2, so they are kept as commented
   optional entries. If raw preprocessing must be rerun, install them explicitly.
3. **Original (leaky) CV numbers remain on disk** unchanged, by design, for traceability. The
   corrected numbers in `reports/phase3_corrected_cv.*` should be cited as the leakage-free
   training-only estimates going forward.
4. **Large forest artifacts (~1.13 GB)** from the original Phase 3 remain untouched (not
   regenerated); the correction wrote no models. Compression/cleanup is deferred to Phase 4.
5. No blocking issues found.

---

## 11. Final status

- Leakage-free CV implemented and executed (9 variants, 5 folds each, ~54 s on CPU).
- Corrected outputs saved separately; original Phase 3 reports preserved byte-for-byte.
- `requirements.txt` now reflects the actual environment.
- Validation results preserved; test set untouched; no Phase 4 tuning performed.

**STOP — awaiting review/approval. Phase 4 not started.**

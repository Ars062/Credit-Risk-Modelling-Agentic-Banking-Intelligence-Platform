# Phase 3 — Initial Model Comparison Results

**Date:** 2026-12-08
**Status:** Complete — initial comparison only (no tuning, no SHAP, no test set)
**Data:** Phase 2 prepared train (`20,989`) and validation (`4,500`) splits
**Features:** 117 (42 standardized numerical + 75 one-hot categorical)
**Positive class:** default (`default payment next month == 1`), base rate ≈ 22.1%

---

## 1. Method (per PHASE_3_EXECUTION_GUIDE.md)

- **Validation strategy:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `group_hash`. This prevents duplicate credit-profile groups from leaking across folds.
- **Never used as features:** `ID`, `group_hash`, target `default payment next month`.
- **No tuning:** fixed hyperparameters only; sole comparison axis beyond algorithm choice is `class_weight` on/off.
- **No test set:** test rows are not present in the transfer and were not used.
- **Final check:** each model refit on the full training set and scored once on the held-out validation split.
- **Threshold:** 0.5 for precision/recall/F1. Metrics: ROC-AUC, PR-AUC (average precision), precision, recall, F1, Brier score, fit/predict time.
- **Environment:** project `.venv` (Python 3.14.4), scikit-learn 1.9.0, numpy 2.3.5, pandas 3.0.3. CPU training (sklearn); GPU available but not required.

Pinned `requirements.txt` versions were **not** needed: the transfer transformers and pipeline run correctly under the installed numpy/sklearn versions.

---

## 2. Results — validation split

Sorted by validation PR-AUC (primary metric for the class-imbalanced positive class).

| Model | Class weight | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier | CV PR-AUC (mean ± std) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **hist_gb** | none | **0.7786** | **0.5482** | 0.6403 | 0.3735 | 0.4718 | **0.1361** | 0.5511 ± 0.0153 |
| hist_gb | balanced | 0.7795 | 0.5418 | 0.4545 | 0.6526 | **0.5359** | 0.1810 | 0.5513 ± 0.0198 |
| random_forest | balanced_subsample | 0.7665 | 0.5286 | 0.6444 | 0.3494 | 0.4531 | 0.1385 | 0.5362 ± 0.0133 |
| random_forest | none | 0.7645 | 0.5267 | 0.6341 | 0.3775 | 0.4733 | 0.1393 | 0.5372 ± 0.0109 |
| logreg | none | 0.7628 | 0.5234 | 0.6430 | 0.3544 | 0.4570 | 0.1386 | 0.5366 ± 0.0127 |
| logreg | balanced | 0.7637 | 0.5187 | 0.4552 | 0.6275 | 0.5276 | 0.1898 | 0.5345 ± 0.0117 |
| extra_trees | balanced_subsample | 0.7489 | 0.5129 | 0.6115 | 0.3745 | 0.4645 | 0.1440 | 0.5105 ± 0.0159 |
| extra_trees | none | 0.7480 | 0.5113 | 0.6028 | 0.3825 | 0.4681 | 0.1445 | 0.5113 ± 0.0127 |
| dummy | stratified | 0.5018 | 0.2220 | 0.2241 | 0.2219 | 0.2230 | 0.3422 | 0.2205 ± 0.0031 |

CV columns are mean ± std across the 5 grouped folds; the point metrics are on the full-train → validation fit.

Full metrics (including per-fold timing) are in `reports/phase3_model_comparison.csv` and `.json`.

---

## 3. Interpretation

- **Best discrimination / ranking:** **HistGradientBoosting (unweighted)** — highest validation PR-AUC (0.548) and ROC-AUC (0.779), and the best-calibrated probabilities (lowest Brier, 0.136). All non-dummy models clearly beat the stratified baseline.
- **Best recall / F1 trade-off:** **HistGradientBoosting (balanced)** raises recall from 0.37 → 0.65 and F1 from 0.47 → 0.54, at the cost of precision (0.64 → 0.45) and calibration (Brier 0.18). The same pattern holds for balanced LogisticRegression.
- **Stable rankings:** CV PR-AUC ordering matches validation ordering (HistGB top, then RF/LogReg, ExtraTrees, Dummy), so the result is not a single-split artifact. Fold-to-fold std is small (≈0.01–0.02).
- **Timing:** all models train in seconds on CPU; HistGB is fastest (~0.3 s full fit). Runtime is not a constraint at this data size.
- **Optional boosters:** XGBoost, LightGBM and CatBoost are not installed, so they were skipped. The guide marks them optional; the sklearn candidate set is complete and competitive. They can be added in Phase 4 if desired.
- **ExtraTrees** underperforms the other ensembles on this prepared feature set despite larger artifacts.

### Recommendation for Phase 4
Carry forward **HistGradientBoosting** (both unweighted and balanced variants) as the primary candidate, with **RandomForest** and **LogisticRegression** as comparison baselines. Decide the operating threshold for the balanced variant in Phase 4 based on the precision/recall trade-off, not a fixed 0.5.

---

## 4. Artifacts produced

| Path | Contents |
|---|---|
| `reports/phase3_model_comparison.csv` | Full metrics table (all variants) |
| `reports/phase3_model_comparison.json` | Same metrics, JSON |
| `reports/phase3_roc_curves.png` | Validation ROC curves (best variant per family) |
| `reports/phase3_pr_curves.png` | Validation precision-recall curves |
| `reports/phase3_metric_bars.png` | PR-AUC / ROC-AUC comparison bars |
| `reports/phase3_run.log` | Full training log |
| `models/phase3/<model>.joblib` | Fitted full-train model per variant (~1.13 GB total) |
| `scripts/phase3_train.py` | Reproducible Phase 3 pipeline |

---

## 5. Compliance checklist

- [x] `ID`, `group_hash`, target excluded from model features (asserted in script)
- [x] `StratifiedGroupKFold` on `group_hash` for all CV
- [x] Transformers were reused as fitted on train only (no refit on validation/full)
- [x] No hyperparameter tuning performed
- [x] No SHAP / explainability work
- [x] No access to or evaluation on the test set (absent from transfer)
- [x] Transferred datasets and existing docs left unmodified (this is a new file)
- [x] Separate project `.venv`; system Python untouched

---

## 6. Next steps

1. Review these results and approve the Phase 4 candidate set.
2. (Optional) Install XGBoost / LightGBM / CatBoost in the project venv and add them to the comparison.
3. Phase 4: focused tuning/calibration and threshold selection for the chosen model(s).
4. Defer all test-set evaluation to Phase 5 on the CPU laptop holding the held-out test set.

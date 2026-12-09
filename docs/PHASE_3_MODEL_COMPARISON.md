# Phase 3 — Completion & Model Comparison Report

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System
**Phase:** 3 — Initial Model Comparison (completion report)
**Date:** 2026-12-08
**Status:** COMPLETE — initial comparison only. No tuning, no SHAP, no test-set use.

> **Source-of-truth note (path reconciliation).** The report was requested against
> `reports/model_comparison.{csv,md,json}`, `docs/PHASE_3_MODEL_COMPARISON.md`,
> `reports/validation_metrics/`, `reports/figures/`, `models/phase3/`.
> The artifacts actually present on disk are:
> - `reports/phase3_model_comparison.csv` and `reports/phase3_model_comparison.json` (no `.md` comparison file existed)
> - `docs/PHASE_3_RESULTS.md` (existing results doc) — this file is the new consolidated report
> - `reports/phase3_run.log` (full training log)
> - `reports/phase3_roc_curves.png`, `reports/phase3_pr_curves.png`, `reports/phase3_metric_bars.png` (figures live in `reports/`, **not** `reports/figures/`)
> - `reports/validation_metrics/` does **not** exist; all per-model metrics are in the CSV/JSON above
> - `models/phase3/` exists with 9 fitted `.joblib` files
>
> Every value below is taken from those recorded files. Nothing was retrained or modified.
> Values not recorded on disk (confusion-matrix artifacts; GPU benchmark) are labelled as such;
> confusion matrices are **exactly derived** from recorded precision/recall and the known
> validation class counts, and are marked "(derived)".

---

## 1. Data, environment and method

| Item | Recorded value |
|---|---|
| Train split | 20,989 rows |
| Validation split | 4,500 rows (996 positive / 3,504 negative; default rate 22.13%) |
| Features used | **117** (42 standardized numerical + 75 one-hot categorical) |
| Positive class | `default payment next month == 1`; base rate ≈ 22.1% |
| CV strategy | `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `group_hash` |
| Decision threshold | **0.5** (for precision/recall/F1/confusion) |
| Metrics | ROC-AUC, PR-AUC (average precision), precision, recall, F1, Brier, fit/predict time |
| Environment | project `.venv`, Python 3.14.4, scikit-learn 1.9.0, numpy 2.3.5, pandas 3.0.3 |
| Compute | **CPU only** (scikit-learn); GPU present but unused |
| Tuning / SHAP / test set | none / none / none |

Each model is (a) cross-validated over the 5 grouped folds to produce CV mean ± std, then
(b) refit on the full training set and scored once on the held-out validation split.

---

## 2. Models evaluated and configurations

Fixed hyperparameters (no tuning). The only comparison axis beyond algorithm is `class_weight`.

| Model key | Family | class_weight | Hyperparameters |
|---|---|---|---|
| `dummy_stratified` | Dummy | None | `strategy="stratified"`, `random_state=42` |
| `logreg_None` | LogisticRegression | None | `max_iter=5000`, `random_state=42` |
| `logreg_balanced` | LogisticRegression | balanced | `max_iter=5000`, `class_weight="balanced"`, `random_state=42` |
| `random_forest_None` | RandomForest | None | `n_estimators=300`, `n_jobs=-1`, `random_state=42` |
| `random_forest_balanced_subsample` | RandomForest | balanced_subsample | `n_estimators=300`, `class_weight="balanced_subsample"`, `n_jobs=-1`, `random_state=42` |
| `extra_trees_None` | ExtraTrees | None | `n_estimators=300`, `n_jobs=-1`, `random_state=42` |
| `extra_trees_balanced_subsample` | ExtraTrees | balanced_subsample | `n_estimators=300`, `class_weight="balanced_subsample"`, `n_jobs=-1`, `random_state=42` |
| `hist_gb_None` | HistGradientBoosting | None | `max_iter=300`, `random_state=42` |
| `hist_gb_balanced` | HistGradientBoosting | balanced | `max_iter=300`, `class_weight="balanced"`, `random_state=42` |

**Skipped models (defined in script but not run):** `xgboost_*`, `lightgbm_*`, `catboost_*`
— libraries **not installed** in the venv (see §9). All use `n_features=117`.

---

## 3. Training-only StratifiedGroupKFold CV results (5 grouped folds, mean ± std)

Sorted by CV PR-AUC mean. Full per-fold detail is in `reports/phase3_run.log`.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| `hist_gb_None` | 0.7819 ± 0.0105 | **0.5511 ± 0.0153** | 0.6662 ± 0.0119 | 0.3723 ± 0.0083 | 0.4776 ± 0.0090 | **0.1345 ± 0.0024** |
| `hist_gb_balanced` | 0.7794 ± 0.0112 | **0.5513 ± 0.0198** | 0.4601 ± 0.0099 | 0.6275 ± 0.0153 | 0.5308 ± 0.0102 | 0.1757 ± 0.0018 |
| `random_forest_None` | 0.7686 ± 0.0061 | 0.5372 ± 0.0109 | 0.6470 ± 0.0134 | 0.3774 ± 0.0099 | 0.4767 ± 0.0110 | 0.1378 ± 0.0014 |
| `random_forest_balanced_subsample` | 0.7705 ± 0.0077 | 0.5362 ± 0.0133 | 0.6552 ± 0.0154 | 0.3492 ± 0.0043 | 0.4556 ± 0.0069 | 0.1376 ± 0.0019 |
| `logreg_None` | 0.7700 ± 0.0086 | 0.5366 ± 0.0127 | 0.6852 ± 0.0101 | 0.3589 ± 0.0137 | 0.4709 ± 0.0118 | 0.1360 ± 0.0020 |
| `logreg_balanced` | 0.7701 ± 0.0080 | 0.5345 ± 0.0117 | 0.4621 ± 0.0060 | 0.6129 ± 0.0135 | 0.5269 ± 0.0085 | 0.1844 ± 0.0015 |
| `extra_trees_None` | 0.7489 ± 0.0072 | 0.5113 ± 0.0127 | 0.6067 ± 0.0126 | 0.3742 ± 0.0039 | 0.4628 ± 0.0053 | 0.1438 ± 0.0018 |
| `extra_trees_balanced_subsample` | 0.7498 ± 0.0106 | 0.5105 ± 0.0159 | 0.6112 ± 0.0149 | 0.3634 ± 0.0060 | 0.4557 ± 0.0052 | 0.1435 ± 0.0023 |
| `dummy_stratified` | 0.4975 ± 0.0095 | 0.2205 ± 0.0031 | 0.2173 ± 0.0149 | 0.2165 ± 0.0149 | 0.2169 ± 0.0149 | 0.3458 ± 0.0066 |

---

## 4. Validation metrics (full-train refit → held-out validation, threshold 0.5)

Sorted by validation PR-AUC (primary metric for the imbalanced positive class).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| `hist_gb_None` | 0.7786 | **0.5482** | 0.6403 | 0.3735 | 0.4718 | **0.1361** |
| `hist_gb_balanced` | **0.7795** | 0.5418 | 0.4545 | 0.6526 | **0.5359** | 0.1810 |
| `random_forest_balanced_subsample` | 0.7665 | 0.5286 | 0.6444 | 0.3494 | 0.4531 | 0.1385 |
| `random_forest_None` | 0.7645 | 0.5267 | 0.6341 | 0.3775 | 0.4733 | 0.1393 |
| `logreg_None` | 0.7628 | 0.5234 | 0.6430 | 0.3544 | 0.4570 | 0.1386 |
| `logreg_balanced` | 0.7637 | 0.5187 | 0.4552 | 0.6275 | 0.5276 | 0.1898 |
| `extra_trees_balanced_subsample` | 0.7489 | 0.5129 | 0.6115 | 0.3745 | 0.4645 | 0.1440 |
| `extra_trees_None` | 0.7480 | 0.5113 | 0.6028 | 0.3825 | 0.4681 | 0.1445 |
| `dummy_stratified` | 0.5018 | 0.2220 | 0.2241 | 0.2219 | 0.2230 | 0.3422 |

---

## 5. Training and inference times

Two timing contexts are recorded: CV per-fold fit mean ± std, and the single full-train refit
(`val_train_time_s`) / validation inference (`val_pred_time_s`). All in seconds.

| Model | CV train (s) | CV predict (s) | Full-train fit (s) | Val inference (s) |
|---|---:|---:|---:|---:|
| `hist_gb_None` | 0.213 ± 0.026 | 0.0045 ± 0.0007 | **0.276** | **0.0017** |
| `hist_gb_balanced` | 2.016 ± 0.026 | 0.0037 ± 0.0003 | 2.146 | 0.0013 |
| `random_forest_None` | 0.968 ± 0.017 | 0.0497 ± 0.0044 | 1.168 | 0.0449 |
| `random_forest_balanced_subsample` | 1.026 ± 0.012 | 0.0471 ± 0.0004 | 1.248 | 0.0444 |
| `logreg_None` | 1.942 ± 0.318 | 0.0064 ± 0.0016 | 1.801 | 0.0048 |
| `logreg_balanced` | 2.592 ± 0.235 | 0.0072 ± 0.0016 | 2.218 | 0.0025 |
| `extra_trees_None` | 0.654 ± 0.003 | 0.0574 ± 0.0005 | 0.810 | 0.0551 |
| `extra_trees_balanced_subsample` | 0.673 ± 0.011 | 0.0576 ± 0.0004 | 0.834 | 0.0558 |
| `dummy_stratified` | 0.0082 ± 0.0025 | 0.0022 ± 0.0003 | 0.00056 | 0.00018 |

Notes: `HistGradientBoosting` unweighted is the fastest full fit (~0.28 s); its balanced variant
is ~8× slower per fold (2.0 s). Tree ensembles are sub-second to ~1–2 s; all models train in
seconds at this data size, so runtime is not a constraint.

---

## 6. Class-weighted vs unweighted comparison

Weighting raises recall/F1 and lowers precision and probability calibration (higher Brier),
with almost no change to ranking (ROC-AUC/PR-AUC). Per family:

| Family | Metric | Unweighted | Weighted | Δ (weighted − unweighted) |
|---|---|---:|---:|---:|
| HistGB (val) | ROC-AUC | 0.7786 (None) | 0.7795 (balanced) | +0.0009 |
| HistGB (val) | PR-AUC | **0.5482** | 0.5418 | **−0.0064** |
| HistGB (val) | Recall | 0.3735 | **0.6526** | **+0.2791** |
| HistGB (val) | F1 | 0.4718 | **0.5359** | **+0.0641** |
| HistGB (val) | Brier | **0.1361** | 0.1810 | +0.0449 (worse) |
| RandomForest (val) | PR-AUC | 0.5267 (None) | 0.5286 (balanced_subsample) | +0.0019 |
| RandomForest (val) | Recall | 0.3775 | 0.3494 | −0.0281 |
| RandomForest (val) | F1 | 0.4733 | 0.4531 | −0.0202 |
| RandomForest (val) | Brier | 0.1393 | 0.1385 | −0.0008 |
| LogisticRegression (val) | PR-AUC | **0.5234** (None) | 0.5187 (balanced) | −0.0047 |
| LogisticRegression (val) | Recall | 0.3544 | **0.6275** | **+0.2731** |
| LogisticRegression (val) | F1 | 0.4570 | **0.5276** | **+0.0706** |
| LogisticRegression (val) | Brier | **0.1386** | 0.1898 | +0.0512 (worse) |
| ExtraTrees (val) | PR-AUC | 0.5113 (None) | 0.5129 (balanced_subsample) | +0.0016 |
| ExtraTrees (val) | Recall | 0.3825 | 0.3745 | −0.0080 |
| ExtraTrees (val) | F1 | 0.4681 | 0.4645 | −0.0036 |
| ExtraTrees (val) | Brier | 0.1445 | 0.1440 | −0.0005 |

**Interpretation:** `class_weight="balanced"` materially trades precision for recall on the
linear and boosting models (recall roughly doubles at threshold 0.5) and degrades calibration;
`balanced_subsample` on the forests has little effect. Weighting is a threshold/operating-point
choice, not a ranking improvement.

---

## 7. Confusion matrices and validation threshold

**Threshold used:** `0.5` (`THRESHOLD = 0.5` in `scripts/phase3_train.py`, applied as
`y_pred = y_prob >= 0.5`).

**Confusion matrices were not persisted as artifacts.** The following are **exactly derived**
(no invention) from the recorded validation precision/recall and the known validation class
counts (996 positives, 3,504 negatives). Positive = default. Each row's TP/POS reproduces the
recorded recall and TP/(TP+FP) reproduces the recorded precision to 4 dp.

| Model | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| `hist_gb_None` | 372 | 209 | 624 | 3,295 |
| `hist_gb_balanced` | 650 | 780 | 346 | 2,724 |
| `random_forest_balanced_subsample` | 348 | 192 | 648 | 3,312 |
| `random_forest_None` | 376 | 217 | 620 | 3,287 |
| `logreg_None` | 353 | 196 | 643 | 3,308 |
| `logreg_balanced` | 625 | 748 | 371 | 2,756 |
| `extra_trees_balanced_subsample` | 373 | 237 | 623 | 3,267 |
| `extra_trees_None` | 381 | 251 | 615 | 3,253 |
| `dummy_stratified` | 221 | 765 | 775 | 2,739 |

---

## 8. Best-performing and most stable models

**Best-performing model: `hist_gb_None` (HistGradientBoosting, unweighted).**
Highest validation PR-AUC (0.5482, the primary metric), highest PR-AUC CV mean among the
competitive set with low std, near-top ROC-AUC (0.7786; `hist_gb_balanced` is marginally higher
at 0.7795), best-calibrated probabilities (lowest Brier 0.1361), and the fastest full fit
(0.28 s). It wins on ranking quality *and* calibration at the same time.

**Most stable model: `random_forest_None` (RandomForest, unweighted).**
Lowest fold-to-fold variance of the competitive models: CV ROC-AUC std 0.0061 and PR-AUC std
0.0109 (combined 0.0170), versus HistGB's 0.0105 / 0.0153 (combined 0.0258). It also has small
validation gaps from CV, indicating results are not a single-split artifact.
(Excluding the dummy baseline, whose "stability" is trivially around chance.)

Stability ranking (sum of CV ROC-AUC std + PR-AUC std, lower = more stable), competitive models:
`random_forest_None` 0.0170 < `logreg_balanced` 0.0197 < `extra_trees_None` 0.0200 <
`random_forest_balanced_subsample` 0.0210 < `logreg_None` 0.0213 < `hist_gb_None` 0.0258 <
`extra_trees_balanced_subsample` 0.0265 < `hist_gb_balanced` 0.0310.

---

## 9. GPU vs CPU performance

**Not benchmarked.** All Phase 3 models are scikit-learn and **ran on CPU only**; scikit-learn
does not train on GPU. The RTX 4060 Laptop GPU (8,188 MiB, driver 595.99.02 / CUDA 13.2) was
verified available during transfer (`VERIFICATION_REPORT.md` §3: `torch.cuda.is_available()` =
True), but **no GPU run and no CPU-vs-GPU timing comparison was performed**. GPU acceleration
would only apply to the optional XGBoost/LightGBM/CatBoost libraries, which are not installed.
There is therefore no recorded GPU-vs-CPU metric to report.

---

## 10. Errors, skipped models, compatibility problems and warnings

- **Skipped (not installed):** XGBoost, LightGBM, CatBoost — logged as
  `[info] xgboost/lightgbm/catboost not installed - skipping` (`phase3_run.log` lines 4–6).
  Only the 9 sklearn/dummy variants were trained. These are optional per the execution guide.
- **Warnings:** suppressed in the script (`warnings.filterwarnings("ignore")`), so no warning
  text was captured in the run log. No errors/exceptions occurred; all 9 models completed.
- **Environment / compatibility (from `VERIFICATION_REPORT.md`):**
  - `xlrd` and `openpyxl` missing — only needed for raw `.xls`; not used in Phase 3 (CSV-only). No impact.
  - `requirements.txt` is incomplete (omits `scikit-learn`, `scipy`, `joblib`) — documentation
    mismatch; doesn't block the run because packages were already installed in the venv.
  - `TRANSFER_MANIFEST.json` self-hash mismatch — expected self-reference, not corruption.
  - Pre-existing disk-space blocker (~3.4 GB free on `/`) — environment note; the CPU run completed.
  - Two validation rows contain PAY levels unseen in train (`PAY_2 == 8`, `PAY_5 == 8`) →
    all-zero one-hot rows via `handle_unknown="ignore"`. Expected/benign.
- **No test-set presence:** the test set is absent from the transfer; the script only loads
  `train_encoded.csv` and `validation_encoded.csv`.

---

## 11. Compliance confirmations

- [x] **Test set was never used.** The test set is absent from the transfer (VERIFICATION_REPORT
      §5 "Test set present → absent; PASS"). `scripts/phase3_train.py` loads only
      `train_encoded.csv` / `validation_encoded.csv`; no test data or metric is referenced anywhere.
      (`partition_verification.json` documents a test partition of 4,511 rows created in Phase 2,
      but those rows were not transferred and were not touched in Phase 3.)
- [x] **`ID`, `TARGET` (`default payment next month`) and `group_hash` excluded from features.**
      `feature_lists.json` `metadata_columns = ["ID", "group_hash", "default payment next month"]`;
      the script asserts none are in `features`. 117 features used, not 120 → confirms the 3
      metadata columns are excluded.
- [x] **`StratifiedGroupKFold` kept duplicate-profile groups together.** CV used
      `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with `groups=group_hash`.
      `partition_verification.json`: `group_crossing_detected = false` and 0 group overlap
      train↔validation (train 20,960 groups over 20,989 rows, i.e. duplicate-profile rows share
      a group and stay together).
- [x] **No hyperparameter tuning.** Fixed hyperparameters only (see §2); the sole axis is
      `class_weight`.
- [x] **No SHAP analysis.** No SHAP import or explainability step exists in the pipeline.
- [x] No existing datasets/models were modified during this reporting task (read-only).

---

## 12. Top three candidate models recommended for Phase 4

Ranked by validation PR-AUC (primary), with stability, calibration and operating-point evidence.

1. **`hist_gb_None` — HistGradientBoosting (unweighted).** *Primary candidate.*
   Best validation PR-AUC (0.5482) and competitive CV PR-AUC (0.5511 ± 0.0153); near-top
   ROC-AUC (0.7786); best calibration (lowest Brier 0.1361); fastest full fit (0.28 s) and
   inference (1.7 ms). Strong ranking + calibration with the lowest compute cost.

2. **`hist_gb_balanced` — HistGradientBoosting (balanced).** *Recall/F1-oriented candidate.*
   Marginally highest validation ROC-AUC (0.7795) and essentially tied CV PR-AUC
   (0.5513 ± 0.0198 — highest mean in table); dramatically higher recall (0.6526) and best F1
   (0.5359) at threshold 0.5. Trade-off: lower precision (0.4545) and worse calibration
   (Brier 0.1810), and ~2 s fit. Keep as the high-recall option; Phase 4 should tune its
   operating threshold rather than use fixed 0.5.

3. **`random_forest_balanced_subsample` — RandomForest (balanced_subsample).** *Stable,
   well-calibrated comparison/ensemble candidate.*
   Highest validation PR-AUC among the non-HistGB models (0.5286), ROC-AUC 0.7665, Brier
   0.1385, full fit ~1.25 s. Its sibling `random_forest_None` is the **most stable** model
   (lowest CV variance), so the RF family gives a robust, independent baseline and a natural
   ensemble partner to HistGB in Phase 4.

*Honorable mention:* `logreg_balanced` (recall 0.6275 / F1 0.5276 at 0.5, with CV stability
0.0197) — useful as an interpretable, high-recall linear baseline and a sanity check, though its
PR-AUC (0.5187) is below the three candidates above.

---

## 13. Artifacts on disk (recorded)

| Path | Contents |
|---|---|
| `reports/phase3_model_comparison.csv` | Full metrics table (all 9 variants) |
| `reports/phase3_model_comparison.json` | Same metrics, JSON |
| `reports/phase3_run.log` | Full training log (per-fold ROC/PR, skips, top table) |
| `reports/phase3_roc_curves.png` | Validation ROC curves (best variant per family) |
| `reports/phase3_pr_curves.png` | Validation PR curves |
| `reports/phase3_metric_bars.png` | PR-AUC / ROC-AUC comparison bars |
| `models/phase3/*.joblib` | 9 fitted full-train models (≈1.13 GB total; ExtraTrees ≈0.40/0.43 GB, RF ≈0.14/0.16 GB, HistGB ≈0.19/0.25 MB, LogReg ≈1.8 KB, Dummy 583 B) |
| `scripts/phase3_train.py` | Reproducible Phase 3 pipeline |
| `reports/partition_verification.json` | Group/class partition verification |

**End of Phase 3 completion report. Stopping here; Phase 4 not started.**

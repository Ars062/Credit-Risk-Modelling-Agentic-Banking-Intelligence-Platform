# Phase 5.2 — Final Held-Out Test Evaluation (One-Time)

**Date:** 2026-12-09
**Status:** COMPLETE — single, authorised scoring of the held-out test partition.
**Primary metric:** Average Precision (PR-AUC)
**Frozen model:** `models/phase4/hist_gb_unweighted.joblib`
**Frozen threshold:** `0.29`
**Mode:** load-only pipeline; `predict_proba` only; **no fit / refit / tuning / recalibration / threshold search / model selection.**

> This is a **portfolio demonstration** on a historical public research dataset. It is **not** a
> validated banking credit decision system (see §11).

---

## 1. Test partition verification summary

All pre-evaluation checks passed before the model was loaded (the model hash was computed *before*
`joblib.load`). Verified items:

| Check | Result |
|---|---|
| Transfer verification report present and says PASS | PASS |
| `test.csv` SHA-256 == `8de8df3e…3e8ed3` | PASS |
| `test.csv` size == 1,105,879 bytes | PASS |
| Model SHA-256 == frozen `1ad74711…ccd1f6` (computed pre-load) | PASS |
| Model MD5 == frozen `4c856f3a…07fab7`, size 124,126 B | PASS |
| `train.csv` MD5 == `3afc4ca2…b9bcc0` (unchanged) | PASS |
| `validation.csv` MD5 == `9554646…db24d` (unchanged) | PASS |
| `feature_lists.json` MD5 == `83529c…0a17fa` (unchanged) | PASS |
| Test shape == 4,511 × 54 | PASS |
| Test TARGET=1 == 998; TARGET=0 == 3,513; values ∈ {0,1} | PASS |
| Test unique `group_hash` == 4,492; unique `ID` == 4,511 | PASS |
| Test missing cells == 0 | PASS |
| Column order identical across train / validation / test | PASS |
| Contract columns present (ID, target, group_hash); 42 num + 9 cat + 3 meta | PASS |
| Zero `group_hash` overlap: test∩train = 0, test∩validation = 0 | PASS |

**Recorded environment:** Python 3.14.4; numpy 2.3.5; pandas 3.0.3; scikit-learn 1.9.0;
scipy 1.18.0; joblib 1.5.3; matplotlib 3.11.0; Linux 7.0.0-44-generic (x86_64).
**Random seed:** 42 (NumPy `default_rng`; 1,000 group-bootstrap replicates).
**Evaluation script SHA-256:** `32a66ba44fef2e3016a8d2b1555feaa1345a6b5fc8244a67c16a5a7ba6f89083`.

---

## 2. Frozen model identity and artifact hash

| Item | Value |
|---|---|
| Model | HistGradientBoosting (unweighted), Phase 4 tuned |
| Path | `models/phase4/hist_gb_unweighted.joblib` |
| Pipeline | `Pipeline(prep → clf)` |
| Preprocessing | `ColumnTransformer(("num", StandardScaler, 42 numericals), ("cat", OneHotEncoder(handle_unknown="ignore", dense), 9 categoricals))` — **already fitted**, reused as-is |
| Classifier | `HistGradientBoostingClassifier(min_samples_leaf=30, max_leaf_nodes=15, max_iter=350, max_depth=12, learning_rate=0.05, l2_regularization=0.1, random_state=42)` |
| `classes_` | `[0, 1]` (probability column 1 = P(default)) |
| Artifact size | 124,126 bytes |
| **SHA-256** | **`1ad74711d7caf192521ed2c48fef1cc6b42c0d17a79ef8c546deb27a71ccd1f6`** |
| MD5 | `4c856f3a339398b66219f2afc007fab7` |
| Frozen threshold | **0.29** |

No parameter was changed. The raw test features were passed through the pipeline's own fitted
preprocessor; no `fit`, `fit_transform`, or transformer modification was called. Categorical
columns were cast to `str` (stateless, matching the training-time convention) before scoring.

---

## 3. Test metrics (n = 4,511; 998 positives / 3,513 negatives)

Probabilities were used for ROC-AUC, Average Precision and Brier. Threshold **0.29 only** was used
for the binary metrics. No threshold sweep was performed for reporting.

| Metric | Value | 95% CI (group bootstrap) |
|---|---:|---|
| **Average Precision (PR-AUC)** — primary | **0.5856** | [0.5507, 0.6179] |
| ROC-AUC | 0.7950 | [0.7776, 0.8111] |
| Brier score | 0.1309 | [0.1246, 0.1369] |
| ECE (10 equal-width bins) | 0.0141 | — |
| Precision @0.29 | 0.5539 | — |
| Recall @0.29 | 0.5611 | — |
| F1 @0.29 | 0.5575 | — |
| Accuracy @0.29 | 0.8029 | — |

**Confusion matrix @0.29**

| | Pred 0 | Pred 1 |
|---|---:|---:|
| **Actual 0** | TN = 3,062 | FP = 451 |
| **Actual 1** | FN = 438 | TP = 560 |

**Classification report**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| non-default (0) | 0.87 | 0.87 | 0.87 | 3,513 |
| default (1) | 0.55 | 0.56 | 0.56 | 998 |
| macro avg | 0.71 | 0.72 | 0.72 | 4,511 |
| weighted avg | 0.80 | 0.80 | 0.80 | 4,511 |

The primary PR-AUC (0.5856) is well above the test prevalence (998/4511 ≈ 0.2213), and the
operating point at 0.29 balances precision and recall (~0.55 / 0.56) for manual review.

---

## 4. Group-aware bootstrap confidence intervals

**Method:** resample the 4,492 unique `group_hash` values with replacement; include **all rows**
belonging to each sampled group (a group drawn *k* times contributes its rows *k* times). This is a
group/cluster bootstrap, **not** a row-level bootstrap. 1,000 replicates, NumPy `default_rng(seed=42)`,
percentile intervals (2.5th, 97.5th). AP/ROC are skipped for the (rare) replicate whose resampled
groups contain only one class; Brier is always computable.

| Metric | Point estimate | 95% CI | Bootstrap mean ± std | Valid / invalid replicates |
|---|---:|---|---:|---:|
| Average Precision | 0.5856 | [0.5507, 0.6179] | 0.5859 ± 0.0173 | 1,000 / 0 |
| ROC-AUC | 0.7950 | [0.7776, 0.8111] | 0.7950 ± 0.0085 | 1,000 / 0 |
| Brier score | 0.1309 | [0.1246, 0.1369] | 0.1307 ± 0.0032 | 1,000 / 0 |

In this run **no replicate was invalid** for any metric (every resampled group set contained both
classes); this is recorded for transparency.

---

## 5. Calibration interpretation and limitations

ECE is **0.0141** using 10 equal-width bins on [0, 1] (the same documented method as Phase 5), i.e.
the model is **well calibrated overall** (average |observed − predicted| ≈ 1.4 percentage points).
The reliability table, however, shows where the deviations sit:

| Bin | Range | n | Mean predicted | Observed fraction | Gap |
|---|---|---:|---:|---:|---:|
| 0 | [0.0, 0.1) | 1,330 | 0.0666 | 0.0632 | 0.0034 |
| 1 | [0.1, 0.2) | 1,606 | 0.1440 | 0.1445 | 0.0005 |
| 2 | [0.2, 0.3) | 594 | 0.2446 | 0.2172 | 0.0274 |
| 3 | [0.3, 0.4) | 280 | 0.3421 | 0.3893 | 0.0472 |
| 4 | [0.4, 0.5) | 121 | 0.4432 | 0.4545 | 0.0114 |
| 5 | [0.5, 0.6) | 147 | 0.5466 | 0.4898 | 0.0568 |
| 6 | [0.6, 0.7) | 233 | 0.6550 | 0.6481 | 0.0070 |
| 7 | [0.7, 0.8) | 197 | 0.7418 | 0.8274 | 0.0856 |
| 8 | [0.8, 0.9) | 3 | 0.8030 | 1.0000 | 0.1970 |
| 9 | [0.9, 1.0] | 0 | — | — | — |

**Interpretation:** the bulk of predictions (bins 0–1, ~65% of rows) are almost perfectly calibrated.
Largest deviations are in **sparse** high-risk bins: bin 7 (n=197) underpredicts (0.74 vs 0.83) and
bin 5 (n=147) overpredicts (0.55 vs 0.49). The model's maximum predicted probability is 0.804, so
bin 8 has only 3 rows and bin 9 is empty.

**Calibration caveats:** ECE with fixed equal-width bins is not a proper scoring rule, is sensitive
to binning/empty bins and is computed on a single sample; Brier (0.1309) conflates calibration and
resolution. Sparse upper bins make per-bin gaps unstable. A proper calibration study (e.g. held-out
reliability with more data, or a proper scoring-rule decomposition) would be needed before any
probability is used operationally.

---

## 6. Comparison with validation results — **DESCRIPTIVE ONLY**

These are the same frozen model / threshold on the validation partition (Phase 5) vs the held-out
test partition. **This is not a model-selection comparison** — no selection, tuning, or threshold
change was made or is permitted based on these numbers. Validation CIs in Phase 5 were computed with
a **row-level** bootstrap (1000, seed 42); test CIs here are **group-aware**, so the two intervals
are not strictly comparable.

| Metric | Validation (Phase 5) | Test (Phase 5.2) | Δ (test − val) |
|---|---:|---:|---:|
| Average Precision | 0.5446 | 0.5856 | +0.0410 |
| ROC-AUC | 0.7806 | 0.7950 | +0.0144 |
| Brier | 0.1358 | 0.1309 | −0.0049 (better) |
| ECE (10 bins) | 0.0103 | 0.0141 | +0.0038 |
| Precision @0.29 | 0.5407 | 0.5539 | +0.0132 |
| Recall @0.29 | 0.5532 | 0.5611 | +0.0079 |
| F1 @0.29 | 0.5469 | 0.5575 | +0.0106 |

Test performance is **comparable to or slightly better than** validation on ranking (PR-AUC/ROC),
Brier and the 0.29 operating point; ECE is marginally higher. The test PR-AUC (0.5856) lies inside
the validation PR-AUC interval and vice-versa is not directly comparable due to the different
bootstrap schemes. The small positive deltas are consistent with sampling variability on a single
held-out split and **must not** be interpreted as evidence that the model was selected/improved on
test — the test set was scored exactly once, after the model and threshold were frozen.

---

## 7. Frozen evaluation protocol (as executed)

1. Re-ran all pre-evaluation integrity checks; **stopped if any failed** (none did).
2. Loaded the saved pipeline with `joblib.load` — **no fit/refit**.
3. Built `X = test[42 numerical + 9 categorical]`, cast categoricals to `str` (stateless).
4. Scored the entire test partition **once** with `pipe.predict_proba(X)[:, 1]`.
5. Applied the frozen threshold `p ≥ 0.29` for binary metrics only.
6. Computed AP (primary), ROC-AUC, Brier, ECE (10 equal-width bins), precision, recall, F1,
   accuracy, confusion matrix (TP/FP/TN/FN) and classification report.
7. Group-aware bootstrap 95% CIs (1,000 replicates, seed 42).
8. Persisted per-row predictions and all reports/plots; re-derived metrics from the persisted file
   (exact match) and re-hashed the model and source partitions (unchanged).

**Not done (by rule):** threshold sweep / F1 optimisation / alternate-threshold selection; model or
feature selection; recalibration; fitting any transformer; changing any parameter; any second model.

---

## 8. Persisted evidence

| File | Contents |
|---|---|
| `scripts/phase5_2_final_test_evaluation.py` | Evaluation script (SHA-256 `32a66ba4…f89083`) |
| `reports/phase5_2_test_metrics.json` | Full metrics, confusion, calibration bins, CIs, env, audit |
| `reports/phase5_2_test_metrics.csv` | Tidy metrics table (with CIs for AP/ROC/Brier) |
| `reports/phase5_2_group_bootstrap_ci.json` | Bootstrap method, intervals, invalid-replicate counts |
| `reports/phase5_2_test_predictions.csv` | Per-row: ID, group_hash, TARGET, P(default), class@0.29 (4,511 rows) |
| `reports/phase5_2_run.log` | Full run log |
| `reports/phase5_2_confusion_matrix.png` | Confusion matrix @0.29 |
| `reports/phase5_2_roc_curve.png` | ROC curve |
| `reports/phase5_2_precision_recall_curve.png` | Precision–recall curve |
| `reports/phase5_2_calibration_curve.png` | Reliability diagram (10 equal-width bins) |

The predictions file is **held-out evaluation evidence only** and must not be used for training,
tuning, calibration, thresholding, or feature/model selection.

---

## 9. Runtime and environment

| Item | Value |
|---|---|
| Run start (UTC) | 2026-12-08T23:24:47Z |
| All artifacts written | same run, within ~1 minute |
| Scoring | single `predict_proba` over 4,511 rows |
| Bootstrap | 1,000 group replicates × 4,511 rows (deterministic, seed 42) |
| Warnings during scoring | 0 |
| Probability range | [0.018272, 0.804307] |
| Python / platform | 3.14.4 / Linux-7.0.0-44-generic-x86_64 |
| Packages | numpy 2.3.5, pandas 3.0.3, scikit-learn 1.9.0, scipy 1.18.0, joblib 1.5.3, matplotlib 3.11.0 |
| Compute | CPU only (scikit-learn HistGB); GPU not used |

---

## 10. Post-evaluation audit

| Check | Result |
|---|---|
| Model SHA-256 unchanged after evaluation | PASS |
| `test.csv` SHA-256 unchanged after evaluation | PASS |
| `train.csv` MD5 unchanged | PASS |
| `validation.csv` MD5 unchanged | PASS |
| `feature_lists.json` MD5 unchanged | PASS |
| Metrics reproducible from persisted predictions (AP/ROC/Brier/CM, Δ = 0.0) | PASS |
| Persisted `predicted_class` == `(p ≥ 0.29)` for all rows | PASS |
| No training / tuning / recalibration / threshold search performed | PASS (load + predict only) |
| Predictions correspond to frozen model + threshold 0.29 | PASS |
| Phase 3 / Phase 4 artifacts and transformers not modified | PASS |

---

## 11. Limitations and explicit scope statement

**Dataset limitations.** This uses the historical **Taiwanese credit-card default** dataset (UCI
"default of credit card clients", Taiwan, 2005). It is old, single-country, and reflects a specific
consumer-credit population and macro environment; it contains limited features (no income,
employment, or full bureau data). Relationships may not transfer to other populations, products,
time periods, or regulatory contexts. Class imbalance is ~22% positives.

**Statistical limitations.** Results come from a **single held-out split**, so metrics carry sampling
uncertainty. The 95% intervals are percentile group-bootstrap intervals (not bias-corrected/BCa);
the group bootstrap assumes exchangeable clusters. ECE depends on binning and is not a proper
scoring rule; sparse high-risk bins (and an empty top bin) limit calibration conclusions. The frozen
threshold 0.29 was originally chosen from the validation threshold analysis (F1-oriented) and is
carried forward unchanged — a limitation, not a test-set decision.

**Scope statement.** This work is a **portfolio / research demonstration**. It is **not** a
validated banking credit decision system and must not be used for real lending decisions. It has not
undergone regulatory validation, fairness/bias assessment, adverse-action reasoning, model-risk
management, monitoring, or production hardening.

---

## 12. Conclusion

On the held-out test partition (4,511 rows; 998 defaults; zero group leakage), the frozen Phase 4
HistGB-unweighted model at the frozen threshold 0.29 achieves:

- **PR-AUC 0.5856** (primary), 95% group-bootstrap CI **[0.5507, 0.6179]**
- ROC-AUC 0.7950 [0.7776, 0.8111]; Brier 0.1309 [0.1246, 0.1369]; ECE 0.0141
- @0.29: Precision 0.5539, Recall 0.5611, F1 0.5575; TP 560 / FP 451 / FN 438 / TN 3,062

All pre-evaluation checks and the post-evaluation audit passed; the model, threshold, source
partitions and transformers are unchanged; no training, tuning, recalibration, threshold search, or
model selection was performed. The test partition was used exactly once.

**STOP — Phase 5.2 complete. Awaiting explicit approval before Phase 6.**

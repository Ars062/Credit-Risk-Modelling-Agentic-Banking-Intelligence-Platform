# Phase 4 — Controlled Hyperparameter Optimisation: Results

**Date:** 2026-12-08
**Phase:** 4 — Controlled hyperparameter optimisation (continuation; no rebuild, split unchanged)
**Status:** COMPLETE — tuned on `train.csv` only; validation/test untouched; no SHAP; no final threshold; not Phase 5.
**Primary metric:** average precision (PR-AUC). Threshold 0.5 used only for precision/recall/F1.

---

## 1. Files changed and created

**Created:**
| Path | Purpose |
|---|---|
| `scripts/phase4_hyperparameter_tuning.py` | Leakage-free, group-aware controlled search |
| `reports/phase4_search_results.csv` | All 80 configs × 5 folds, metrics + params |
| `reports/phase4_search_results.json` | Environment, spaces, best params, per-fold metrics |
| `reports/phase4_best_models.json` | Best params + CV metrics + compressed artifact paths |
| `reports/phase4_run.log` | Full run log (env, folds, per-candidate results, warnings, summary) |
| `reports/phase4_cv_comparison.png` | Per-fold PR-AUC baseline vs tuned (3 candidates) |
| `reports/phase4_metric_comparison.png` | Baseline vs tuned bars (AP, ROC, F1, Brier) |
| `models/phase4/{hist_gb_unweighted,hist_gb_balanced,random_forest_unweighted}.joblib` | Compressed best estimators only |
| `docs/PHASE_4_RESULTS.md` | This report |

**Modified:** none. `requirements.txt` was already corrected in the Phase 3 correction and left unchanged here; it matches the active environment.

**Verified unchanged (MD5-checked after the run):** `reports/phase3_model_comparison.csv/.json`, `reports/phase3_run.log`, `reports/phase3_corrected_cv.csv/.json`, `data/processed/train.csv`. All returned `OK`. Test files remain absent.

---

## 2. Hardware and environment (recorded)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB, driver 595.99.02 |
| CUDA (via torch) | torch 2.12.1+cu130, CUDA 13.0, `cuda_available=True` |
| CPU | AMD Ryzen 7 8845HS (8 cores / 16 threads) |
| RAM | 14 GiB total (~8.8 GiB available at start) |
| Disk | 468 GB, ~12 GB free (98% used) |
| OS / Python | Linux 7.0.0-44-generic / Python 3.14.4 |
| Packages | scikit-learn 1.9.0, numpy 2.3.5, pandas 3.0.3, scipy 1.18.0, joblib 1.5.3, matplotlib 3.11.0 |

**GPU usage:** NONE for modelling. `HistGradientBoostingClassifier` and `RandomForestClassifier`
are scikit-learn CPU estimators; the RTX 4060 was **not** used to accelerate them and no GPU
acceleration is claimed. No packages were installed, upgraded, or modified; the existing project
`.venv` was used.

---

## 3. Data protection and feature integrity

- Only `data/processed/train.csv` was read (20,989 rows; 20,960 groups; positive rate 0.2212).
- **Validation and test partitions were never loaded, transformed, tuned on, or scored.**
- Feature matrix = 42 numerical + 9 categorical from `feature_lists.json` (51 raw/derived → 117
  after one-hot). **`ID`, `default payment next month`, `group_hash` are never features** (asserted
  in `load_train()`); `group_hash` is used only as the CV grouping key.
- Categoricals cast to `str` (stateless), consistent with Phase 3.

---

## 4. CV methodology and fold-local preprocessing

- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, `groups=group_hash`.
- The five splits were **precomputed once and reused identically** by all 3 candidates and all
  80 configurations.
- Per fold, a single `Pipeline` is cloned and fitted:
  `ColumnTransformer(("num", StandardScaler(), 42 numericals), ("cat", OneHotEncoder(handle_unknown="ignore"), 9 categoricals)) → classifier`.
  Preprocessing is fit **only** on that fold's training rows; held-out rows are only transformed.
- Fold check (logged): all 5 folds group overlap = **0**; test positive rates 0.2211–0.2213;
  fold sizes 16,791/4,198 (fold 5: 16,792/4,197).
- Fold-local proof (fold 1): fitted scaler `mean_` equals the fold-training mean to
  `1.64e-14`, and differs from the **global** train mean by `847.03` → preprocessing is genuinely
  fold-local, not global.
- Metrics use probabilities for ROC-AUC / average-precision / Brier; precision/recall/F1 use
  `prob >= 0.5`. **No final operating threshold was selected.**
- **No warnings were hidden globally**; warnings were captured per candidate and logged (0 raised).

---

## 5. Search spaces and budget (respects the phase limits)

Controlled `RandomizedSearchCV` (seed 42, `n_jobs=1`, sequential, `error_score=nan`,
`refit="average_precision"`). Exactly the requested spaces:

**HistGradientBoosting (both variants):** `learning_rate {0.03,0.05,0.08,0.1}`,
`max_iter {150,250,350,500}`, `max_leaf_nodes {15,31,63}`, `max_depth {None,5,8,12}`,
`min_samples_leaf {10,20,30,50}`, `l2_regularization {0.0,0.1,1.0,5.0}`.

**RandomForest (unweighted):** `n_estimators {200,300,500}`, `max_depth {None,10,20,30}`,
`min_samples_split {2,5,10,20}`, `min_samples_leaf {1,2,5,10}`,
`max_features {sqrt,log2,0.5}`, `bootstrap {True}`.

| Candidate | Configs sampled | Folds | Total fits | Failed | Search wall time |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting (unweighted) | 30 | 5 | 150 | 0 | 61.3 s |
| HistGradientBoosting (balanced) | 30 | 5 | 150 | 0 | 320.7 s |
| RandomForest (unweighted) | 20 | 5 | 100 | 0 | 195.1 s |
| **Total** | **80** | 5 | **400 (+3 refits)** | **0** | **580.7 s (~9.7 min)** |

No configuration failed; no experiment was silently discarded. No extra algorithms were introduced.

---

## 6. Best parameters per candidate

**A. HistGradientBoosting (unweighted):**
`learning_rate=0.05, max_iter=350, max_leaf_nodes=15, max_depth=12, min_samples_leaf=30, l2_regularization=0.1`

**B. HistGradientBoosting (balanced):**
`learning_rate=0.1, max_iter=150, max_leaf_nodes=63, max_depth=5, min_samples_leaf=20, l2_regularization=1.0`

**C. RandomForest (unweighted):**
`n_estimators=500, max_depth=10, min_samples_split=5, min_samples_leaf=10, max_features=0.5, bootstrap=True`

---

## 7. Fold-level and mean ± std CV metrics (tuned)

| Candidate | Metric | Mean ± Std | Per-fold (1–5) |
|---|---|---:|---|
| Hist unweighted | PR-AUC | **0.55881 ± 0.01516** | 0.56601, 0.55326, 0.58177, 0.55737, 0.53562 |
| | ROC-AUC | 0.78447 ± 0.01150 | 0.78025, 0.79204, 0.80263, 0.77716, 0.77025 |
| | Precision | 0.66748 ± 0.00909 | — |
| | Recall | 0.36988 ± 0.01411 | — |
| | F1 | 0.47588 ± 0.01318 | — |
| | Brier | 0.13395 ± 0.00237 | — |
| Hist balanced | PR-AUC | **0.55668 ± 0.01980** | 0.56284, 0.54776, 0.59012, 0.55262, 0.53007 |
| | ROC-AUC | 0.78303 ± 0.01158 | 0.77847, 0.78981, 0.80193, 0.77593, 0.76901 |
| | Precision | 0.46026 ± 0.01391 | — |
| | Recall | 0.63550 ± 0.01234 | — |
| | F1 | 0.53379 ± 0.01243 | — |
| | Brier | 0.17723 ± 0.00224 | — |
| RandomForest unweighted | PR-AUC | **0.56108 ± 0.01684** | 0.56932, 0.54845, 0.58924, 0.55677, 0.54162 |
| | ROC-AUC | 0.78469 ± 0.00938 | 0.77814, 0.78901, 0.80129, 0.77784, 0.77718 |
| | Precision | 0.66877 ± 0.00652 | — |
| | Recall | 0.37247 ± 0.00897 | — |
| | F1 | 0.47844 ± 0.00898 | — |
| | Brier | 0.13381 ± 0.00223 | — |

Full per-fold values for every metric of every configuration are in `reports/phase4_search_results.{csv,json}`.

---

## 8. Baseline versus tuned (authoritative baseline = `reports/phase3_corrected_cv.csv`)

Deltas = tuned − corrected Phase 3 baseline (CV means). No comparison uses the old leaked CV.

| Candidate | Metric | Baseline | Tuned | Δ |
|---|---|---:|---:|---:|
| Hist unweighted | PR-AUC | 0.55108 | 0.55881 | **+0.00773** |
| | ROC-AUC | 0.78186 | 0.78447 | +0.00260 |
| | F1 | 0.47759 | 0.47588 | −0.00170 |
| | Brier | 0.13453 | 0.13395 | −0.00057 (better) |
| Hist balanced | PR-AUC | 0.55134 | 0.55668 | **+0.00535** |
| | ROC-AUC | 0.77942 | 0.78303 | +0.00361 |
| | F1 | 0.53084 | 0.53379 | +0.00295 |
| | Brier | 0.17573 | 0.17723 | +0.00149 (slightly worse) |
| RF unweighted | PR-AUC | 0.53848 | 0.56108 | **+0.02260** |
| | ROC-AUC | 0.76964 | 0.78469 | +0.01505 |
| | F1 | 0.47451 | 0.47844 | +0.00392 |
| | Brier | 0.13757 | 0.13381 | −0.00375 (better) |

**Consistency across folds (PR-AUC, tuned vs baseline):**
- Hist unweighted: higher in **5/5** folds (e.g. fold5 0.53562 vs 0.52925).
- Hist balanced: higher in **4/5** folds (fold2 0.54776 vs 0.54887 marginally lower).
- RandomForest unweighted: higher in **5/5** folds (e.g. fold1 0.56932 vs 0.54431; fold5 0.54162 vs 0.52181).

The largest and most consistent gain is **RandomForest unweighted (+0.0226 PR-AUC, +0.0151 ROC-AUC,
better Brier)**. HistGradientBoosting gains are smaller (+0.005–0.008 PR-AUC), which is within/
near the fold-to-fold standard deviation — a real but modest improvement.

---

## 9. Did model rankings change?

**Yes, by CV PR-AUC after tuning:**

| Rank | Tuned PR-AUC |
|---|---|
| 1 | `random_forest_unweighted` — 0.56108 |
| 2 | `hist_gb_unweighted` — 0.55881 |
| 3 | `hist_gb_balanced` — 0.55668 |

In the corrected Phase 3 baseline, HistGB was marginally on top (0.5511/0.5513) with RF at 0.5385.
After tuning, **RandomForest (unweighted) becomes the top CV model**, overtaking HistGB, mainly
because the tuned RF (max_depth=10, min_samples_leaf=10, max_features=0.5) is much better
regularised than the Phase 3 default forest. The three are close (spread ≈0.004 PR-AUC) and the
difference between #1 and #2 (0.0023) is well within fold variance, so this should be treated as
a **near-tie at the top**, not a decisive win.

**Trade-off note (per instructions, higher PR-AUC ≠ automatically best banking model):**
- `random_forest_unweighted` and `hist_gb_unweighted` maximise ranking quality (PR-AUC/ROC) and
  give the best-calibrated probabilities (Brier ≈0.134) but **low recall (~0.37)** at threshold
  0.5 (high precision ~0.67).
- `hist_gb_balanced` sacrifices precision (0.46) and calibration (Brier 0.177) for much higher
  **recall 0.636** and the best F1 0.534 — the candidate to prefer if catching defaults matters
  more than false positives. Its threshold should be chosen in a later phase, not here.

---

## 10. Runtime and storage

| Item | Value |
|---|---|
| Total wall time (search + refits) | 580.7 s (~9.7 min) |
| Per-candidate search | Hist unweighted 61.3 s; Hist balanced 320.7 s; RF 195.1 s |
| Configs × folds | 80 × 5 = 400 fits + 3 refits; 0 failures |
| Models saved | 3 (best only, compressed `compress=3`) |
| `models/phase4/` size | **7.4 MB** total (Hist 124 KB / 122 KB; RF 7.48 MB compressed) |
| `models/phase3/` | untouched (1.1 GB) — not deleted |
| Peak parallelism | sequential (`n_jobs=1` search; forests use internal `n_jobs=-1`) — avoided memory exhaustion |

Only best estimators were persisted; no per-config or per-fold artifacts were written. The tuned
RF artifact is tiny (7.48 MB) because regularisation (`max_depth=10`, `min_samples_leaf=10`)
prevents the multi-hundred-MB fully-grown trees seen in Phase 3.

---

## 11. Requirements

Unchanged this phase. `requirements.txt` (corrected during the Phase 3 audit correction) already
declares the actual environment and was not modified again:
`pandas==3.0.3`, `numpy==2.3.5`, `scikit-learn==1.9.0`, `scipy==1.18.0`, `joblib==1.5.3`
(Python 3.14.4 recorded in-file). No packages were installed, upgraded, or downgraded.

---

## 12. Validation and test protection

- **Validation preserved:** the validation partition was never opened; no preprocessing was fit on
  it and no metric was computed on it in this phase. All prior validation metrics from Phase 3
  remain valid and untouched.
- **Test untouched:** no `*test*` file was read or produced; the model never saw the test partition.

---

## 13. Verification verdicts

| Check | Verdict | Evidence |
|---|---|---|
| Only authorised files created/modified | **PASS** | New scripts/reports/models/phase4 + this doc; no other files changed |
| Phase 3 reports & data unchanged | **PASS** | MD5 `-c` returned OK for all 6 files |
| Test data never accessed | **PASS** | No test files exist/read; script sources only `train.csv` |
| CV preprocessing is fold-local | **PASS** | fold-1 scaler mean = fold-train mean (1.6e-14), differs from global by 847.03 |
| Group overlap zero in all folds | **PASS** | logged 0 for folds 1–5 |
| No ID/TARGET/group_hash in features | **PASS** | asserted in `load_train()` |
| All five folds complete | **PASS** | 30/30/20 configs × 5 folds, 0 failures |
| All reported metrics finite | **PASS** | JSON re-check: all fold metrics finite |
| Best models load successfully | **PASS** | all 3 loaded; `predict_proba` finite on sample rows |
| Saved artifacts compressed | **PASS** | `joblib.dump(..., compress=3)`; 7.4 MB total |
| Search budgets respected | **PASS** | 30 / 30 / 20 = 80 configs (limit 80) |
| No extra models/algorithms | **PASS** | only the 3 authorised candidates |
| No SHAP / dashboard / RAG / API / synthetic data | **PASS** | none present |
| No final threshold selected | **PASS** | threshold 0.5 used only for P/R/F1 |
| Warnings not hidden globally | **PASS** | captured & logged per candidate (0 raised) |

---

## 14. Limitations, warnings, unresolved issues

1. **Randomized, not exhaustive search.** 80 bounded random samples; the reported best is the best
   *sampled* config, not a guaranteed global optimum. Fully reproducible given seed 42 + recorded
   package versions, but a different seed could find marginally different configs.
2. **HistGB gains are modest** (+0.005–0.008 PR-AUC), close to fold-to-fold noise; do not overstate
   them. The RF gain (+0.0226 PR-AUC, 5/5 folds) is the clearer improvement.
3. **Top models are a near-tie** (RF 0.5611 vs Hist-unweighted 0.5588); selection should combine CV
   with the eventual validation check and business trade-offs, not PR-AUC alone.
4. **Calibration vs recall tension:** balanced HistGB improves recall/F1 but worsens Brier; the
   unweighted models are better calibrated at threshold 0.5.
5. **No validation-based selection performed here** (by design — validation is reserved as an
   unbiased comparison and must not be used for tuning). Final candidate choice / operating
   threshold is deferred to the next approved phase.
6. Disk is tight (~12 GB free); Phase 3's 1.1 GB of forest artifacts remain and were not deleted
   (deletion requires explicit approval).
7. CPU-only execution; the RTX 4060 was verified present but is not applicable to these estimators.

---

## 15. Status

Phase 4 executed and verified. Three authorised candidates tuned with leakage-free, group-aware CV;
best estimators saved compressed; all protections and exclusions honoured. **No test evaluation,
no SHAP, no final threshold, no Phase 5 work was performed.**

**STOP — awaiting review/approval before Phase 5.**

# Phase 5 — Validation Evaluation (pre-test gate): Results

**Date:** 2026-12-08
**Scope:** Evaluate the three Phase 4 tuned pipelines on the held-out **validation** partition.
**Test set:** intentionally absent from the transfer and **never read or scored** in this phase.
**Tuning:** none in this phase. Threshold analysis is a post-hoc decision-rule study, not model fitting.
**Model fitting:** none — the saved Phase 4 pipelines were applied as-is.

> Note on naming: the project phase list labels Phase 5 "final model evaluation (test)". Because the
> test partition is deliberately excluded from this workspace, this deliverable is the **validation
> evaluation / pre-test gate**. The one-time test evaluation remains a separate, later step with the
> local test file.

---

## 1. Files created (no prior files modified)

| Path | Purpose |
|---|---|
| `scripts/phase5_validation_evaluation.py` | Loads saved pipelines, scores raw validation, computes metrics/calibration/thresholds/CIs |
| `reports/phase5_validation_metrics.csv` | Per-model validation metrics + CIs + Phase 3 deltas + CV gaps |
| `reports/phase5_validation_metrics.json` | Full structured results (confusion, calibration bins, thresholds, CIs) |
| `reports/phase5_threshold_analysis.csv` | 273 rows (3 models × 91 thresholds 0.05–0.95) |
| `reports/phase5_run.log` | Full run log |
| `reports/phase5_roc_curves.png` | Validation ROC (3 models) |
| `reports/phase5_pr_curves.png` | Validation PR curves (3 models) |
| `reports/phase5_calibration.png` | Reliability curves + ECE |
| `reports/phase5_confusion_matrices.png` | Confusion matrices @0.50 |
| `reports/phase5_threshold_analysis.png` | F1/recall/precision vs threshold |
| `docs/PHASE_5_RESULTS.md` | This report |

**Verified byte-identical before/after (MD5):** `data/processed/{train,validation}.csv`,
`feature_lists.json`, all `reports/phase3_*`, `reports/phase4_*`, and all `models/phase4/*.joblib`.
`requirements.txt` unchanged; no packages installed.

---

## 2. Data and protection checks

| Check | Result |
|---|---|
| Validation rows | 4,500 (996 positive / 3,504 negative; rate 0.2213) |
| Validation groups | 4,492 unique (`group_hash`) |
| Train↔validation group overlap | **0** |
| Features | 51 raw (42 numerical + 9 categorical → 117 after one-hot) |
| ID / target / group_hash used as features | No (asserted) |
| Test partition present | **No** (asserted absent; never referenced) |
| Preprocessing | Each saved pipeline applied its own **train-fitted** `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")` to raw `validation.csv` |
| Validation used for tuning | **No** |

`validation_encoded.csv` (Phase 2 transformers) was deliberately **not** used; the raw file was fed
through each pipeline so the exact Phase 4 preprocessing is reproduced.

---

## 3. Validation metrics at threshold 0.50

Ranking metrics are threshold-free; precision/recall/F1/confusion use probability ≥ 0.50.

| Model | ROC-AUC | PR-AUC (AP) | Precision | Recall | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| HistGB (balanced) | 0.7798 | **0.5483** | 0.4493 | **0.6496** | **0.5312** | 0.1800 | 0.1988 |
| HistGB (unweighted) | **0.7806** | 0.5446 | 0.6412 | 0.3785 | 0.4760 | **0.1358** | **0.0103** |
| RandomForest (unweighted) | 0.7768 | 0.5442 | **0.6505** | 0.3645 | 0.4672 | 0.1361 | 0.0107 |

Confusion matrices @0.50 (TP / FP / TN / FN):

| Model | TP | FP | TN | FN |
|---|---:|---:|---:|---:|
| HistGB (balanced) | 647 | 793 | 2,711 | 349 |
| HistGB (unweighted) | 377 | 211 | 3,293 | 619 |
| RandomForest (unweighted) | 363 | 195 | 3,309 | 633 |

**Bootstrap 95% CIs** (1,000 row-bootstrap resamples, seed 42):

| Model | PR-AUC 95% CI | ROC-AUC 95% CI |
|---|---|---|
| HistGB (balanced) | [0.5154, 0.5808] | [0.7621, 0.7958] |
| HistGB (unweighted) | [0.5127, 0.5762] | [0.7637, 0.7967] |
| RandomForest (unweighted) | [0.5108, 0.5768] | [0.7590, 0.7930] |

**All three confidence intervals overlap almost completely** → on validation the models are
**statistically indistinguishable** on PR-AUC and ROC-AUC. The nominal ordering
(balanced Hist 0.5483 > unweighted Hist 0.5446 > RF 0.5442, spread 0.0041) is **within noise** and
must not be over-interpreted.

---

## 4. Tuned vs Phase 3 default-hyperparameter validation metrics

Phase 3 validation metrics (clean; model trained on full train, scored on validation) are the
reference for each family. Δ = tuned − Phase 3.

| Model | PR-AUC (P3 → tuned) | ΔPR | ROC (P3 → tuned) | ΔROC | F1 (P3 → tuned) | ΔF1 | Brier (P3 → tuned) | ΔBrier |
|---|---|---:|---|---:|---|---:|---|---:|
| HistGB unweighted | 0.5482 → 0.5446 | −0.0036 | 0.7786 → 0.7806 | +0.0020 | 0.4718 → 0.4760 | +0.0042 | 0.1361 → 0.1358 | −0.0003 |
| HistGB balanced | 0.5418 → 0.5483 | **+0.0065** | 0.7795 → 0.7798 | +0.0003 | 0.5359 → 0.5312 | −0.0047 | 0.1810 → 0.1800 | −0.0010 |
| RandomForest unweighted | 0.5267 → 0.5442 | **+0.0175** | 0.7645 → 0.7768 | **+0.0123** | 0.4733 → 0.4672 | −0.0061 | 0.1393 → 0.1361 | −0.0032 |

- **HistGB unweighted:** essentially flat vs Phase 3 default — the Phase 4 CV gain did **not**
  transfer to validation (ΔPR slightly negative, ROC +0.002).
- **HistGB balanced:** small positive AP gain (+0.0065), ROC flat, F1 marginally down, Brier slightly
  better.
- **RandomForest unweighted:** the clearest real improvement — **+0.0175 PR-AUC and +0.0123 ROC** vs
  the Phase 3 default forest, with better Brier. Its F1@0.50 is slightly lower only because the tuned
  forest is more conservative (higher precision 0.6505 vs 0.6341, lower recall 0.3645 vs 0.3775);
  at a tuned threshold its F1 recovers (see §6).

---

## 5. Tuned validation vs Phase 4 CV (generalisation gap)

| Model | CV PR-AUC | Val PR-AUC | Gap (val−CV) | CV Brier | Val Brier | Gap |
|---|---:|---:|---:|---:|---:|---:|
| HistGB unweighted | 0.5588 | 0.5446 | −0.0142 | 0.1340 | 0.1358 | +0.0018 |
| HistGB balanced | 0.5567 | 0.5483 | −0.0084 | 0.1772 | 0.1800 | +0.0028 |
| RandomForest unweighted | 0.5611 | 0.5442 | −0.0169 | 0.1338 | 0.1361 | +0.0023 |

Validation PR-AUC is 0.008–0.017 below the CV means — the expected, modest optimism of CV; there is
**no sign of severe overfitting**. The RandomForest's larger CV lead (−0.0169 gap) is the one that
shrinks most on held-out data, reinforcing that the top three are effectively tied in practice.

---

## 6. Threshold analysis (validation) — discussion, not a locked decision

The default 0.50 threshold is poorly aligned for the unweighted models (recall only ~0.36–0.38).
Sweeping thresholds (0.05–0.95, step 0.01; full table in `phase5_threshold_analysis.csv`) gives:

**F1-optimal threshold per model:**

| Model | Best-F1 threshold | Precision | Recall | F1 | TP / FP |
|---|---:|---:|---:|---:|---:|
| HistGB unweighted | 0.29 | 0.5407 | 0.5532 | 0.5469 | 551 / 468 |
| HistGB balanced | 0.56 | 0.5108 | 0.5944 | **0.5494** | 592 / 567 |
| RandomForest unweighted | 0.33 | 0.5677 | 0.5221 | 0.5439 | 520 / 396 |

**Recall-target thresholds** (highest threshold meeting the recall floor → best precision at that floor):

| Model | R≥0.60 (thr; P; R; F1) | R≥0.65 | R≥0.70 |
|---|---|---|---|
| HistGB unweighted | 0.26; 0.497; 0.602; 0.545 | 0.22; 0.444; 0.666; 0.533 | 0.19; 0.404; 0.705; 0.514 |
| HistGB balanced | 0.55; 0.501; 0.601; 0.547 | 0.49; 0.438; 0.659; 0.526 | 0.44; 0.404; 0.708; 0.514 |
| RandomForest unweighted | 0.25; 0.477; 0.612; 0.536 | 0.22; 0.443; 0.660; 0.530 | 0.19; 0.407; 0.707; 0.517 |

**Interpretation / provisional recommendation (pending test confirmation):**
- Policy is a cost trade-off: FN = missed default (credit loss), FP = rejected good customer (lost
  revenue). The data cannot pick this trade-off; the business must.
- **Balanced operating point:** HistGB balanced @ ~0.55–0.56 gives F1 ≈0.547–0.549 with recall
  ≈0.59–0.60 and precision ≈0.50 — the strongest single-threshold F1.
- **Well-calibrated operating point:** RandomForest @ ~0.33 (or HistGB-unweighted @ ~0.29) gives
  F1 ≈0.544–0.547 with far better-calibrated probabilities (ECE ~0.01) — preferable if scores are
  consumed as a **probability of default**.
- **High-recall / conservative review** (e.g. send more to manual review): thresholds ~0.19–0.26
  lift recall to 0.60–0.70 at precision ~0.40–0.50.
- **Do not lock a production threshold here.** Any chosen value should be re-confirmed on the
  untouched test partition in the final evaluation, because these thresholds were selected on the
  same validation set used to report the metrics.

---

## 7. Calibration finding (important for banking use)

- **Unweighted** models are well calibrated: Brier ≈0.136, ECE ≈0.010 (Hist) / 0.011 (RF).
- **Balanced** HistGB is **poorly calibrated**: Brier 0.180, **ECE 0.199** — `class_weight="balanced"`
  inflates predicted probabilities. Its ranking (PR-AUC/ROC) is fine and its thresholded decisions are
  usable, but its raw output should **not** be read as a probability of default without post-hoc
  calibration (e.g. Platt/isotonic fitted on separate data).
- Consequence: for a "PD / expected-loss" use case prefer the unweighted models or explicitly
  calibrate the balanced one; for a pure ranking/decisioning use case the balanced model is fine.

---

## 8. Model-selection conclusion (honest, test-deferred)

1. **On validation the three tuned models are statistically tied** (overlapping 95% CIs on PR-AUC
   and ROC-AUC). Validation alone cannot justify a single winner.
2. **Largest verified improvement over Phase 3 defaults:** RandomForest unweighted
   (+0.0175 PR-AUC, +0.0123 ROC vs its Phase 3 counterpart).
3. **Best nominal validation PR-AUC/F1:** HistGB balanced (0.5483 / 0.5312 @0.50), but with poor
   calibration.
4. **Best-calibrated, competitive ranking:** HistGB unweighted and RandomForest unweighted.
5. **Recommendation:** carry the **top two** (HistGB balanced and one well-calibrated model — RF
   unweighted or HistGB unweighted) into the one-time test evaluation, and choose the final model +
   threshold there with the business cost ratio. Do not declare a final production model from
   validation alone.

---

## 9. Limitations / warnings

1. **Near-tie:** differences (≤0.004 PR-AUC) are inside bootstrap noise; 996 validation positives
   limit estimate precision. Do not overstate rankings.
2. **RF CV gain only partly transfers** (val−CV gap −0.0169), consistent with mild CV optimism.
3. **Balanced model miscalibration** (ECE 0.199) — probability interpretation caution.
4. **Thresholds chosen on validation** are optimistic for any future data; confirm on test.
5. **Bootstrap** resamples rows; validation groups are almost all singletons (4,492 groups / 4,500
   rows), so the effect of ignoring 8 duplicated groups is negligible.
6. **Comparison caveat:** Phase 3 reference used default hyperparameters and the Phase 2 encoded
   preprocessing (functionally equivalent, train-only); Phase 4/5 use the pipeline's train-fitted
   transformer. Differences are minor but not byte-identical preprocessing paths.
7. **Test evaluation not performed** — test file absent by design; this is the pre-test gate.

---

## 10. Verification verdicts

| Check | Verdict | Evidence |
|---|---|---|
| Only authorised files created/modified | **PASS** | New `scripts/phase5_*`, `reports/phase5_*`, this doc; nothing else changed |
| Prior data/reports/models unchanged | **PASS** | MD5 `-c` OK for train/validation/feature_lists, all phase3/phase4 reports, all phase4 models |
| Test set never accessed | **PASS** | `test.csv` asserted absent; never referenced |
| Validation not used for tuning | **PASS** | Models loaded as-is; no `.fit()` in this phase |
| Saved pipelines load and score | **PASS** | All 3 loaded; `predict_proba` finite, length 4,500 |
| Train/validation groups disjoint | **PASS** | overlap = 0 |
| Metrics finite / complete | **PASS** | CSV/JSON finite; 3 models, 273 threshold rows |
| No preprocessing/split/feature change | **PASS** | Raw validation through each pipeline's own transformer |
| No SHAP / dashboard / RAG / API / synthetic data | **PASS** | none performed |

---

## 11. Status

Phase 5 (validation evaluation) complete and verified. The three tuned models were scored once on
the held-out validation partition with proper train-fitted preprocessing; they are statistically
tied on ranking quality, with clear trade-offs in calibration and recall. **Test data was not used.**
The final model-and-threshold decision and the one-time test evaluation remain for the next approved
step.

**STOP — awaiting review/approval before the final (test) evaluation.**

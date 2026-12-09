# Phase 5.1 — Read-Only Model-Selection Audit

**Date:** 2026-12-08
**Type:** READ-ONLY methodological audit of the completed Phase 5 validation evaluation.
**Scope:** Correct the model-selection methodology **before** the one-time test evaluation.
**Guarantees honoured here:** no model trained/refit; no artifact modified; `test.csv` not accessed,
located, loaded or evaluated; train/validation partitions untouched; no hyperparameters or
thresholds tuned; no existing Phase 3/4/5 result modified. This audit **creates only this file**.

---

## 1. Artifacts inspected

| Artifact | What was read |
|---|---|
| `scripts/phase5_validation_evaluation.py` | Loading/scoring path, bootstrap, ECE, threshold sweep, persistence |
| `reports/phase5_validation_metrics.{csv,json}` | Metrics, calibration bins, bootstrap summaries, thresholds |
| `reports/phase5_threshold_analysis.csv` | 3 models × 91 thresholds |
| `reports/phase5_run.log` | Execution record |
| `reports/phase4_best_models.json`, `reports/phase4_search_results.json` | Tuned params + group-aware CV metrics |
| `reports/phase3_model_comparison.csv`, `reports/phase3_corrected_cv.json` | Default-model validation + corrected CV context |
| `docs/PHASE_5_RESULTS.md` | Prior conclusions/recommendation under review |
| `docs/PROJECT_PROGRESS_AND_PHASES.md` | Phase definitions / test-set rule |
| `data/processed/{validation,train}.csv`, `feature_lists.json` | Schema + group-disjointness (read-only) |

**Persistence check (critical for Task 4):** a repository scan found **no saved per-row predictions**
(no `*pred*`, `*prob*`, `.npy`, `.npz` artifacts; `phase5_validation_evaluation.py` writes only
aggregates/plots; the probabilities lived in memory as `val_prob` and were discarded). The JSON
stores only percentile summaries and standard deviations, not per-replicate bootstrap values.

---

## 2. PASS / WARNING / FAIL findings

| # | Finding | Verdict | Evidence |
|---|---|---|---|
| 1 | Evaluation used validation only; test never used | **PASS** | Phase 5 log: test absent and never read; no test reference executed |
| 2 | Models loaded as-is; no refit / no tuning | **PASS** | Saved Phase 4 pipelines scored; no `.fit()` in Phase 5 |
| 3 | Preprocessing train-fitted; groups disjoint | **PASS** | Pipeline's own transformer; train↔val group overlap = 0 |
| 4 | This audit modified nothing | **PASS** | Read-only inspection; only this document created |
| 5 | Calibration *direction* is supported | **PASS** | Balanced HistGB far worse (ECE 0.199, Brier 0.180) than unweighted (ECE ~0.010, Brier ~0.136); consistent across bins and both scores |
| 6 | **"Carry two models into test and pick the winner there"** | **FAIL** | Phase 5 report §8.5. Selecting the winner on test destroys the independence and unbiasedness of the final estimate (§3) |
| 7 | "Statistically indistinguishable / tied" inferred from **overlapping individual 95% CIs** | **WARNING** | Overlap of marginal CIs is not a test of difference or of equivalence (§5). The near-tie conclusion is plausible but the stated justification is invalid |
| 8 | Bootstrap was **row-level**, not group-level, and only summaries saved | **WARNING** | `bootstrap_ci()` resamples rows; groups are 4,492/4,500 singleton so impact is small, but a rigorous design resamples `group_hash` clusters |
| 9 | Paired difference CIs cannot be reconstructed | **WARNING** (limitation) | Per-row predictions and per-replicate bootstrap values not persisted (§5). Requires an authorised run to enable |
| 10 | Operating thresholds chosen by maximising F1 **on the same validation sample** | **WARNING** | Resubstitution optimum → optimistic; must be frozen before test (§6) |
| 11 | ECE interpreted from a single sample / one binning scheme | **WARNING** | Equal-width 10-bin ECE; sparse/empty high-probability bins; no uncertainty interval (§7) |
| 12 | No pre-registered selection rule / tie-break | **WARNING** | Model-selection reasoning was partly post hoc across CV and validation (§4, §8) |
| 13 | Multiple-candidate comparison without a multiplicity plan | **WARNING** | Three candidates would need a pre-specified primary contrast or correction (§4) |

**Bottom line:** the *data-protection and reproducibility mechanics* are solid (PASS). The
*model-selection methodology* has one **FAIL** (select-on-test) and several **WARNING**s (CI
interpretation, unpersisted predictions, unfrozen thresholds, single-sample ECE, no pre-registration).

---

## 3. Why "select the winner on the test set" compromises the final estimate

The test set can yield an **unbiased** estimate of generalisation only if the entire decision —
model, calibration, and threshold — is **fixed before** the test is touched. "Carry two models into
test and choose the winner there" violates this:

1. **Selection bias / winner's curse.** The reported score of the chosen model becomes
   `max(metric_A, metric_B)` on a finite sample. The maximum of two noisy estimates is biased
   upward, so the reported test score overstates the chosen model's true performance. The size of
   the bias grows as the models become more similar — which is exactly the current situation.
2. **The test set stops being an independent estimate.** After it has been used to choose, the test
   metric describes a *selection procedure conditional on the test data*, not a pre-specified model.
   There is no untouched data left to verify the claim.
3. **Inflated error / multiplicity.** Comparing 2–3 candidates on the same test and picking the best
   inflates the family-wise chance of an apparent improvement by chance. With ~998 test positives,
   the sampling noise on PR-AUC is on the order of ±0.03, i.e. **larger than the between-model
   differences seen in CV/validation (~0.004–0.023)**. A test-based "winner" would be substantially
   driven by noise.
4. **Loss of confirmatory status.** A one-time test is a confirmatory experiment. Peeking/selecting
   converts it into exploratory model development, for which a *fresh* holdout would be required to
   make an honest claim.

**Correct principle:** one pre-registered primary model (or a fixed, pre-specified ensemble) is
frozen, then evaluated **once** on test. Alternatives may be reported as clearly-labelled secondary
analyses with multiplicity control, but they must **not** be used to choose the deployed model.

---

## 4. Recommended defensible model-selection protocol

Keep the four decisions strictly separate and ordered. Every step below is **pre-registered before**
the test partition is opened.

### Stage A — Model selection (which estimator/configuration)
- **Primary engine = group-aware CV on training data only** (already done in Phase 4:
  `StratifiedGroupKFold`, `group_hash`, seed 42). CV is the appropriate place to compare/select
  because it is repeatable and never touches validation/test.
- Because CV is a **near-tie** (AP: RF 0.5611 ±0.0168, HistGB-unweighted 0.5588 ±0.0152,
  HistGB-balanced 0.5567 ±0.0198) and validation **reorders** them while remaining a tie, adopt a
  **pre-registered deterministic tie-break** (not test-based). Defensible tie-break criteria, fixed
  in advance, e.g.: parsimony/simplicity → calibration quality → lower fold variance → inference
  cost → policy recall. Declare the order of criteria *now*.
- **Select exactly one primary** (or a fixed average of models specified in advance). Freeze it.
  If more than one is reported on test, pre-specify multiplicity handling and label all but the
  primary as secondary/exploratory.
- Optionally strengthen stability with repeated group-aware CV or nested CV *on train* — but this is
  an authorised modelling step, not part of this read-only audit.

### Stage B — Probability calibration (only if scores are used as PD)
- If probabilities must be interpretable as default probabilities, fit the calibrator (Platt/
  isotonic) on **training data only**, using out-of-fold predictions inside train (nested,
  group-aware) or a dedicated slice of train. **Never** fit calibration on validation and never on
  test.
- Freeze and version the calibrator. If no calibration is used, say so explicitly and do not read
  raw balanced-model scores as PDs (see §7).

### Stage C — Operating-threshold selection
- Define the threshold from a **pre-registered rule tied to the business cost ratio**
  (`cost_FN` vs `cost_FP`) or a policy constraint (e.g. "max precision subject to recall ≥ r").
- Derive it from **training OOF predictions** or a dedicated policy split. If validation is used,
  explicitly reclassify validation as *development* data and **freeze the exact numeric threshold
  before test**; do not adjust it after seeing test results.

### Stage D — Final one-time test evaluation
- After A–C are frozen (model artifact hash, calibrator, threshold, code/library versions), evaluate
  **once** on test with the frozen pipeline.
- Report pre-registered primary metric (PR-AUC/AP) plus pre-specified secondary metrics
  (ROC-AUC, Brier, ECE, precision/recall/F1/confusion at the **frozen** threshold) and a
  group-aware bootstrap CI **for the single frozen model**.
- No post-hoc switches. Any change prompted by test ⇒ treat as a new study with a fresh holdout.

---

## 5. Confidence-interval interpretation and paired-bootstrap feasibility

### 5.1 Overlapping individual 95% CIs ≠ equivalence (nor proven difference)

The Phase 5 report states the models are "statistically indistinguishable/tied" because their
**individual** 95% CIs overlap. That inference is not valid:

- Overlap of two marginal CIs is **not** a hypothesis test. Two CIs can overlap substantially while
  the **difference** is statistically significant (and, conversely, non-overlap is sufficient but not
  necessary for significance). The reason is correlation: the two models are scored on the **same
  rows**, so the variance of the difference is
  `Var(Δ) = Var(A) + Var(B) − 2·Cov(A,B)`, which is **not** `Var(A)+Var(B)`; strong positive
  covariance shrinks `Var(Δ)` and can make a small difference clearly non-zero even when each CI is
  wide and overlapping.
- Therefore overlap can only be described as "not obviously different"; it does **not** establish
  equivalence, and it does not rule out a real (possibly small) difference.
- Correct tool: a **paired** test/CI on the difference (paired bootstrap on identical resamples, or a
  permutation test; DeLong is appropriate for ROC-AUC but not directly for AP).
- Practical note: the Phase 5 numerical spread (validation AP 0.5442–0.5483) is *consistent with* a
  near-tie, so the substantive conclusion ("no decisive winner") is plausible — but it must be
  justified by a difference CI, not by marginal-CI overlap.

### 5.2 Can paired bootstrap Δ(PR-AUC, ROC-AUC) be computed from existing artifacts?

**No.** Limitations, precisely:

- **Per-row predictions were not persisted.** The Phase 5 script computed `prob` in memory and wrote
  only aggregates. A paired bootstrap needs, for each bootstrap replicate, a metric computed from
  the aligned per-row predictions of *both* models.
- **Per-replicate bootstrap values were not persisted either** — only the 2.5/97.5 percentiles and a
  standard deviation per model. The distribution of the difference cannot be reconstructed from
  those summaries (AP/ROC are non-linear functionals of the full vector of predictions).
- **Resampling was not paired across models in storage.** In code, each model called
  `bootstrap_ci(..., seed=42)` with the same `n`, so the index draws were in fact identical
  (a paired design in principle), but because only summaries were kept, this cannot be exploited
  retrospectively.
- **Resampling was row-level, not group-level.** With 4,492 groups / 4,500 rows (7 duplicate groups,
  max size 3) the effect is small, but a rigorous audit-grade interval should resample `group_hash`
  clusters jointly across the models being compared.

**To enable it (requires explicit authorisation; no refit needed):** a read-only run that loads the
already-frozen pipelines and persists, aligned by index/`group_hash`, the per-row validation
probabilities (or saves per-replicate Δ metrics), then computes a **paired group-aware bootstrap** of
`ΔPR-AUC` and `ΔROC-AUC` (and optionally a paired permutation p-value). This audits the *existing*
fitted models; it does not train, tune, or touch test. It is **not permitted under the current
read-only mandate** and was **not** done here.

---

## 6. Threshold analysis — provisional and must be frozen

- The "best-F1" thresholds (HistGB-unweighted 0.29, HistGB-balanced 0.56, RF 0.33) and the
  recall-target thresholds were obtained by **maximising on the same validation sample** used to
  report their precision/recall/F1. Those reported values are therefore **resubstitution
  (in-sample) optima** and are optimistically biased; they are not unbiased estimates for future
  data.
- The Phase 5 report already cautions "do not lock a production threshold here" (good), but the
  methodology must go further: the **exact numeric threshold and its derivation rule must be frozen
  before test**, then the test metrics at that frozen value are the honest confirmation. Choosing or
  re-optimising the threshold **on** test would re-introduce the §3 contaminations.
- Recommendation: derive the threshold from OOF/train or a dedicated policy split (Stage C). If
  validation is used, record it as development data and freeze the value (e.g. "0.55 for
  HistGB-balanced" or "0.33 for RF") together with the cost ratio and target that justify it.

---

## 7. Calibration conclusion and ECE review

### 7.1 Method actually used
`calibration_bins()` uses **10 equal-width bins** on [0,1] (`np.linspace(0,1,11)`), assigns each
prediction by `np.digitize`, and computes the standard **expected calibration error**
`ECE = Σ_b (n_b / n) · | frac_positive_b − mean_pred_b |`. This is a valid, common ECE variant.

### 7.2 Does the evidence support the stated conclusion? — Yes in direction
- **HistGB balanced:** every bin's observed default rate is far **below** the predicted mean (e.g.
  bin3 0.149 vs 0.347; bin4 0.175 vs 0.446; bin8 0.640 vs 0.857). This is a strong, consistent,
  monotone over-prediction — genuine miscalibration from `class_weight="balanced"`, **not** a
  sparse-bin artifact. ECE 0.1988 / Brier 0.1800 are corroborated bin-by-bin.
- **HistGB unweighted / RF unweighted:** observed and predicted rates track closely across populated
  bins; ECE ≈0.010/0.011 and Brier ≈0.136. The "well calibrated" claim is supported.

### 7.3 Limits that must be stated alongside ECE
1. **Single-sample point estimate, no uncertainty interval.** ECE here has no CI; the 996 positives
   make bin rates noisy. A bootstrap CI for ECE (group-aware) should accompany any formal claim.
2. **Bin-scheme dependence.** Equal-width bins differ from equal-frequency/quantile bins and from
   changing the bin count; ECE values are not invariant. Report the scheme and consider a
   binning-sensitivity check (e.g. 5/10/20 bins or equal-mass) before relying on a threshold like
   "0.01 vs 0.20".
3. **Sparse / empty high-risk bins.** For HistGB-unweighted: bin8 has **n=2**, bin9 **n=0** (the model
   rarely emits p≳0.85), and RF bin9 has **n=6**. So calibration in the high-probability region is
   **effectively untested**, even though it matters most for credit decisions. ECE under-weights these
   tiny bins, flattering or hiding high-risk miscalibration.
4. **ECE is not a proper scoring rule.** It can be insensitive to some miscalibrations and is
   dominated by dense regions; Brier is proper but mixes **calibration, resolution and uncertainty**
   (Murphy decomposition), so agreement between ECE and Brier is reassuring but neither is a complete
   calibration proof.
5. **Calibration must be fitted on independent data.** Any recalibration (e.g. to fix the balanced
   model) must be fit on training/OOF data, never on the evaluation split. Evaluating after fitting
   the calibrator on the same split would be optimistically biased.

**Net:** the *qualitative* conclusion is sound — the balanced model's probabilities should not be
used as PDs without recalibration, while the unweighted models are well behaved in the populated
range. The *quantitative* ECE should be reported with its binning scheme, its sparse-bin caveat, and
ideally an uncertainty interval.

---

## 8. Does the current evidence support one primary candidate?

**No — not as a statistical claim of superiority.** The evidence is a genuine near-tie:

- **CV (train-only):** AP RF 0.5611 > HistGB-unweighted 0.5588 > HistGB-balanced 0.5567, all with
  fold std ≈0.015–0.020 (differences ≈0.004–0.007, inside one fold-std).
- **Validation:** AP HistGB-balanced 0.5483 > HistGB-unweighted 0.5446 > RF 0.5442 (spread 0.0041),
  i.e. the ordering **flips**, and all marginal CIs overlap ≈[0.51, 0.58].
- **No paired difference CI exists** (§5), so no model can be declared better.

A **defensible primary can still be pre-registered** on non-inferential ("tie-break") grounds, fixed
before test. Recommended default ordering of criteria and resulting choice:

| Pre-registered criterion (in order) | Rationale | Implied default |
|---|---|---|
| 1. Competitive discrimination (CV + validation both near-tied) | all three qualify | all |
| 2. Probability usability (calibration) | banking PD/loss use needs trustworthy scores | HistGB-unweighted or RF |
| 3. Parsimony / no class-weight distortion / simplicity & speed | fewer moving parts, lower variance | **HistGB-unweighted (recommended default)** |
| 4. Policy recall (only if recall-first strategy) | needs high recall; requires recalibration | HistGB-balanced (after calibration) |

- **Recommended default primary: HistGradientBoosting (unweighted)** — competitive ranking (CV AP
  0.5588, validation AP 0.5446), best-behaved probabilities (ECE 0.010, Brier 0.136), no class-weight
  distortion, smallest/simplest artifact (124 KB), stable timing. This is a **pre-registration
  decision, not evidence of superior discrimination.**
- **RandomForest (unweighted)** is the defensible alternative **only if** CV PR-AUC is declared the
  sole primary selection criterion; note its CV lead did not replicate on validation (largest
  val−CV gap, −0.0169) and its validation AP is nominally lowest.
- **HistGB (balanced)** is reserved for a recall-first policy and **after** probability calibration;
  its F1@0.5 is highest but its probabilities (ECE 0.199) are unusable as PDs as-is.

Whichever is chosen, record the choice and the tie-break rule **now**, and do not switch after test.

---

## 9. Exact conditions that must be satisfied before the test evaluation

1. **One frozen primary model** (or one fixed pre-specified ensemble). Record best params, artifact
   path, and **artifact hash**. No "choose the winner on test".
2. **Frozen calibration**: method + the data used to fit it (train/OOF only) + saved calibrator
   hash; or an explicit "raw probabilities, no PD claim" statement.
3. **Frozen operating threshold**: exact numeric value **and** derivation rule (cost ratio / recall
   target / F1) and the data used; locked before test. Test only *confirms*, never *selects*.
4. **Pre-registered analysis plan**: primary metric = PR-AUC/AP; secondary = ROC-AUC, Brier, ECE,
   precision/recall/F1/confusion at the frozen threshold; group-aware bootstrap CI for the single
   frozen model; multiplicity handling if any extra candidates are reported; no metric-switching.
5. **Environment/code freeze**: Python 3.14.4, scikit-learn 1.9.0, numpy 2.3.5, pandas 3.0.3,
   scipy 1.18.0, joblib 1.5.3; script hash; seed 42; preprocessing identical (train-fitted pipeline).
6. **Integrity preconditions**: test used exactly once; per `partition_verification.json` expect
   4,511 rows (998 pos / 3,513 neg, 22.12%); verify **zero** group overlap with train and validation;
   transform only through the frozen train-fitted pipeline; log the single access.
7. **Validation role declared**: once model/calibration/threshold are frozen, validation is no longer
   used to alter any decision.
8. **No post-unblinding changes**: any change after seeing test ⇒ new study with a fresh, untouched
   holdout.
9. **(Optional, recommended)** Persist aligned per-row test probabilities and seeds for
   reproducibility; if secondary candidates are reported, pre-specify multiplicity control. This does
   not permit selecting the model on test.
10. **(If wanted)** Authorise a separate, non-tuning run to persist validation predictions so that
    paired group-aware Δ(PR-AUC/ROC-AUC) CIs can be computed for the audit record — not required for
    the final frozen single-model test, but it would replace the invalid marginal-CI argument.

---

## 10. Verdict

| Question | Answer |
|---|---|
| Data protection / reproducibility mechanics | **PASS** |
| Select-winner-on-test recommendation | **FAIL** — must be abandoned |
| CI-based "tie" justification | **WARNING** — use paired difference CI, not marginal overlap |
| Paired bootstrap Δ from existing artifacts | **NOT POSSIBLE** — predictions/per-replicate values not persisted |
| Thresholds | **WARNING** — validation-derived, provisional, must be frozen before test |
| Calibration conclusion | **PASS in direction**, with ECE binning/sample caveats |
| One statistically superior primary model | **No** — near-tie; pre-register a primary on fixed tie-break criteria (recommended default: HistGB unweighted) |

**Action:** adopt the Stage A–D protocol, freeze one primary model + calibration + threshold +
analysis plan (conditions §9), then run the single test evaluation. This audit is complete and
**stops here pending approval**. No model, artifact, partition, threshold, or existing report was
modified.

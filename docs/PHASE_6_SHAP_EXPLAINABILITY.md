# Phase 6 — SHAP Explainability: Results

**Date:** 2026-12-09
**Phase:** 6 — SHAP explainability of the frozen Phase 4 model
**Status:** COMPLETE — STOPPED before Phase 7, awaiting approval.
**Frozen model:** `models/phase4/hist_gb_unweighted.joblib`
**Model SHA-256:** `1ad74711d7caf192521ed2c48fef1cc6b42c0d17a79ef8c546deb27a71ccd1f6`
**Model MD5:** `4c856f3a339398b66219f2afc007fab7` · **124,126 bytes**
**Frozen threshold:** `0.29` (recorded for context only; **not used, changed, or evaluated in this phase**)
**Primary question:** Why does the frozen model assign the default probability it does to a validation applicant?

---

## 1. Scope and what was explained

The frozen pipeline is:

```
Pipeline(
  prep = ColumnTransformer(
      ("num", StandardScaler(), 42 numerical features),
      ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                            verbose_feature_names_out=False), 9 categorical features)
  ),
  clf = HistGradientBoostingClassifier(
      min_samples_leaf=30, max_leaf_nodes=15, max_iter=350, max_depth=12,
      learning_rate=0.05, l2_regularization=0.1, random_state=42)
)
```

`classes_ = [0, 1]`, `n_features_in_ = 117` (42 numerical + 75 one-hot columns).
All explanations are for the **positive class, TARGET = 1 (default)**, i.e. the model output
`decision_function` / raw margin for class 1. The probability is `P(default) = sigmoid(margin)`.

**No retraining, refitting, recalibration, feature selection, threshold change, or
hyperparameter change occurred.** `scripts/phase6_shap_analysis.py` contains no `.fit` call;
it loads the artifact and calls `predict_proba` / `decision_function` only.

---

## 2. Method-compatibility audit (required before choosing the algorithm)

### 2.1 Installed explainability libraries

| Package | Version | Notes |
|---|---|---|
| `shap` | **0.54.1** | installed for this phase |
| `slicer` | **0.0.8** | SHAP dependency, installed with it |

`shap` was **not** present in the environment before this phase. It was installed as an
additive dependency; no existing package was upgraded or removed. No `numba` was required
(the wheel is `cp312-abi3` and works on Python 3.14.4).

### 2.2 Compatibility tests actually run

A 100-row sample of the training reference set was passed as candidate background, and 60
validation rows were explained. Four candidate configurations were tested; no result was assumed.

| Method / output | Result | Evidence |
|---|---|---|
| `tree_path_dependent` / raw | **OK** | shape (60,117); base −1.538155; `max|base+ΣSHAP − margin| = 2.22e-15`; 0.018 s; 0 warnings |
| `tree_path_dependent` / probability | **NOT SUPPORTED** | `ValueError: Only model_output="raw" is supported for feature_perturbation="tree_path_dependent"` |
| `interventional` / raw | **REJECTED** | `ExplainerError` additivity check failed: ΣSHAP = −1.957103 vs model −1.688977 on one sample |
| `interventional` / probability | Runs, but **not chosen** | shape (60,117); base 0.233267; `max|ΣSHAP − probability| = 0.0374` → non-additive probability space |

The interventional/raw failure was **not** silenced with `check_additivity=False`; that route was
rejected because exactness is required for a trustworthy explanation.

### 2.3 Selected method and output scale

**Selected: `TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw")`.**

- This is **exact TreeSHAP** for the class-1 raw margin (log-odds) of this tree ensemble.
- Full validation: 4,500 × 117 in **0.55 s**, peak RSS **347.9 MB**, `max|base+ΣSHAP − margin| =
  3.997e-15` (float64).
- Probability link verified: `sigmoid(base + ΣSHAP)` equals the pipeline's `predict_proba` to
  `1.11e-16` (float64). On the saved float32 arrays the residual is `1.3e-07`.
- Raw margin range over validation: **[−3.992, +1.437]**; probability range **[0.018124, 0.808006]**.

**Output scale (important):** every SHAP value in this report is in **raw log-odds (margin)
units for class 1**, relative to the TreeSHAP **base value / expected raw model output**
**−1.538155**. This base value is produced by the fitted tree structure under
`feature_perturbation="tree_path_dependent"`; it is **not** the training-set prior or prevalence
log-odds. For reference, the training prevalence is 4,642/20,989 = 0.22116, whose log-odds is
≈ −1.25890, which differs from −1.538155. Positive SHAP increases the default log-odds;
negative SHAP decreases it.

- A SHAP value of `+1.0` means **+1.0 log-odds**, i.e. the odds multiply by `e ≈ 2.718`; it is
  **not** “+1 percentage point of probability”.
- Probability is a **non-linear** function of the total margin. Individual SHAP values **cannot**
  be added as percentage points; only the full sum can be mapped through `sigmoid`.
- The probability-space interventional explainer was rejected precisely because its values do not
  add up to the probability (residual 0.037), so it would invite incorrect arithmetic.

### 2.4 Why not ordinary feature importance

No impurity importance, permutation importance, or “gain” was substituted or labelled as SHAP.
Global importance below is the **mean absolute SHAP value** from the exact TreeSHAP run.

---

## 3. Data used and data protection

| Role | Data | Size | Selection |
|---|---|---|---|
| Reference / ranking-consistency sample | `train.csv` only | **1,000 rows** | random without replacement, `numpy.random.default_rng(42)` |
| Explanation sample | `validation.csv` | **4,500 rows** (full validation) | all rows, in file order |
| Compatibility test | first 100 reference rows; 60 validation rows | 100 / 60 | prefix of the reference sample |

- **Training partition** supplied the background/reference sample only; no hyperparameter,
  threshold, or model decision was made from it.
- **Validation partition** supplied the representative examples and all reported SHAP values.
- **Test partition was not used**: no test data, test labels, test predictions,
  `reports/phase5_2_test_predictions.csv`, or test metrics were read. The script logs
  `holdout partition not read`.
- No feature was selected, dropped, or re-engineered for SHAP. The 117 transformed columns are
  exactly the frozen pipeline's inputs.
- No model fitting/retraining; only `predict_proba` and `decision_function` were called.

**Reference-sample caveat:** the chosen `tree_path_dependent` TreeSHAP is **background-free**;
the 1,000-row reference sample does **not** change the validation SHAP values. It was used for
(a) the 100-row candidate background in the *rejected* interventional compatibility test and
(b) an independent SHAP run on training reference rows, used only to compare **train-row versus
validation-row SHAP rankings** (Section 9). That comparison is a ranking-consistency check, not a
test of sensitivity to a background sample.

---

## 4. A. Global feature importance (mean absolute SHAP, raw log-odds)

Source: `reports/phase6_shap_global_importance.csv` (117 transformed features) and
`reports/phase6_shap_global_importance_by_original_feature.csv` (51 original features).

### 4.1 Top 20 transformed features

| Rank | Transformed feature | Original feature | Category | Type | mean&#124;SHAP&#124; | mean SHAP | Share |
|---:|---|---|---:|---|---:|---:|---:|
| 1 | `avg_repayment_delay` | `avg_repayment_delay` | — | numerical | **0.3481** | +0.0100 | 17.98% |
| 2 | `max_repayment_delay` | `max_repayment_delay` | — | numerical | **0.2966** | +0.0527 | 15.32% |
| 3 | `PAY_0_2` | `PAY_0` | 2 | one-hot | 0.1408 | −0.0347 | 7.27% |
| 4 | `avg_credit_utilisation` | `avg_credit_utilisation` | — | numerical | 0.1387 | +0.0029 | 7.17% |
| 5 | `LIMIT_BAL` | `LIMIT_BAL` | — | numerical | 0.1007 | +0.0088 | 5.20% |
| 6 | `PAY_AMT1` | `PAY_AMT1` | — | numerical | 0.0810 | +0.0027 | 4.18% |
| 7 | `total_payment_amount` | `total_payment_amount` | — | numerical | 0.0749 | +0.0001 | 3.87% |
| 8 | `bill_change_1_to_2` | `bill_change_1_to_2` | — | numerical | 0.0687 | +0.0059 | 3.55% |
| 9 | `PAY_AMT2` | `PAY_AMT2` | — | numerical | 0.0447 | −0.0005 | 2.31% |
| 10 | `total_bill_amount` | `total_bill_amount` | — | numerical | 0.0424 | −0.0037 | 2.19% |
| 11 | `BILL_AMT1` | `BILL_AMT1` | — | numerical | 0.0409 | +0.0007 | 2.11% |
| 12 | `PAY_0_0` | `PAY_0` | 0 | one-hot | 0.0397 | −0.0096 | 2.05% |
| 13 | `BILL_AMT2` | `BILL_AMT2` | — | numerical | 0.0385 | −0.0011 | 1.99% |
| 14 | `pay_to_bill_ratio_1` | `pay_to_bill_ratio_1` | — | numerical | 0.0371 | +0.0024 | 1.92% |
| 15 | `MARRIAGE_1` | `MARRIAGE` | 1 | one-hot | 0.0359 | −0.0003 | 1.86% |
| 16 | `BILL_AMT5` | `BILL_AMT5` | — | numerical | 0.0336 | −0.0032 | 1.74% |
| 17 | `avg_payment_to_bill_ratio` | `avg_payment_to_bill_ratio` | — | numerical | 0.0247 | +0.0003 | 1.27% |
| 18 | `bill_change_3_to_4` | `bill_change_3_to_4` | — | numerical | 0.0246 | −0.0045 | 1.27% |
| 19 | `bill_change_5_to_6` | `bill_change_5_to_6` | — | numerical | 0.0241 | −0.0000 | 1.25% |
| 20 | `PAY_AMT4` | `PAY_AMT4` | — | numerical | 0.0218 | +0.0041 | 1.13% |

The top 20 columns account for **≈85.6%** of total mean&#124;SHAP&#124;; the top 3 for ≈40.6%;
the top 5 for ≈52.9%. The ranking is dominated by **repayment-delay aggregates**, then
**PAY_0 (September 2005 status)**, **credit utilisation**, and **credit limit**.

### 4.2 Grouped by original feature (one-hot columns combined)

One-hot columns are combined by **summing their SHAP contributions per row**, then taking the
mean absolute value. This is a **grouped transformed-feature contribution** for the original
categorical variable. It is **not** the sum of per-column mean&#124;SHAP&#124;, and it is **not**
mathematically identical to a single Shapley value computed with the original categorical feature
treated as one player: the encoder's one-hot columns are separate inputs to the model, and the
grouped sum is a post-hoc aggregation of their individual TreeSHAP values.

| Rank | Original feature | Type | mean&#124;SHAP&#124; | mean SHAP |
|---:|---|---|---:|---:|
| 1 | `avg_repayment_delay` | numerical | **0.3481** | +0.0100 |
| 2 | `max_repayment_delay` | numerical | **0.2966** | +0.0527 |
| 3 | `PAY_0` | categorical | **0.1643** | −0.0446 |
| 4 | `avg_credit_utilisation` | numerical | 0.1387 | +0.0029 |
| 5 | `LIMIT_BAL` | numerical | 0.1007 | +0.0088 |
| 6 | `PAY_AMT1` | numerical | 0.0810 | +0.0027 |
| 7 | `total_payment_amount` | numerical | 0.0749 | +0.0001 |
| 8 | `bill_change_1_to_2` | numerical | 0.0687 | +0.0059 |
| 9 | `PAY_AMT2` | numerical | 0.0447 | −0.0005 |
| 10 | `total_bill_amount` | numerical | 0.0424 | −0.0037 |

Only **PAY_0** appears in the top 10 as a categorical feature. `PAY_2`–`PAY_6`, `EDUCATION`,
`MARRIAGE`, and `SEX` contribute much less globally in this model.

### 4.3 Direction of the strongest features

- **Higher average / maximum repayment delay → higher default log-odds** (strongest positive
  effect; see Section 7).
- **PAY_0 category 2 → strong positive**; PAY_0 categories 0 and 1 are negative on average
  (Section 7.3; do not read the single `PAY_0_2` column in isolation).
- **Higher credit utilisation (above ≈0.46) → higher default log-odds**; below ≈0.46 the effect is
  mildly negative (Section 7.4).
- **Higher credit limit → lower default log-odds**, attenuating above ≈140,000 (Section 7.5).
- **Larger month-1 payment → lower default log-odds** (Section 7.6).

---

## 5. B. SHAP summary / beeswarm

**Files:** `reports/phase6_shap_summary.png` (dot beeswarm) and
`reports/phase6_shap_bar.png` (mean&#124;SHAP&#124; bar).

Reading the beeswarm:

- Each dot is **one validation applicant**; the x-axis is the **SHAP contribution to the class-1
  raw margin** (log-odds); positive = pushes toward default, negative = pushes away.
- Colour is the **feature value** (numerical original units; one-hot columns are 0/1, with 1
  shown as “high”). Colour therefore encodes “feature value”, not “risk direction”; the direction
  is read from the x-axis and must be combined with the feature's semantics.
- For **repayment-delay** features, high values (red) sit on the positive side and low values
  (blue) on the negative side: delays increase predicted default risk.
- For **avg_credit_utilisation**, high values (red, >≈0.6) sit on the positive side; low values
  on the negative side.
- For **LIMIT_BAL**, high values (red) sit on the negative side and low values (blue) on the
  positive side: in this model, lower limits are associated with higher risk.
- For **PAY_0_2**, the one-hot colour is 0/1. Do **not** interpret this single column as “the
  effect of PAY_0 = 2”; inactive one-hot columns can still carry non-zero SHAP. The **grouped
  categorical contribution** is shown in the PAY_0 dependence plot and the grouped table.

**Colour-matrix audit (post-publication):** the colour matrix passed to `shap.summary_plot` is
`build_display_frame(...)` (script lines 95–101), which explicitly concatenates
`validation[num]` (original-scale numerical values) with the transformed one-hot block from
`prep.transform` (0/1). It is **not** the standardized 117-column matrix. Column order matches
`prep.get_feature_names_out()`, so colours and SHAP values are aligned. Verified on the validation
set: all 42 numerical display columns equal the original `validation.csv` values, and every
one-hot group sums to 1 per row except the two documented unseen-category rows (0). No colour-scale
correction was required.

The bar plot ranks mean&#124;SHAP&#124;; it shows magnitude only, not sign. Use the beeswarm,
mean-SHAP column, and dependence plots for direction.

---

## 6. C. Local explanations (three validation examples)

Selected by **predicted-probability quantiles 5 / 50 / 95** on the validation predictions (nearest
row to each quantile, no duplicate). Selection used **predicted probability, not the true label**;
no cherry-picking by outcome. Waterfalls show raw log-odds, base **−1.538155**, final margin;
full 117-column values are in `phase6_local_explanations.csv` / `.json`.

> **Observed:** all three selected rows happen to have `TARGET = 0`. The high-risk example is
> therefore a **false positive** at p = 0.684 — still a valid, explainable high-risk case. This is
> a property of the quantile selection, not a claim that high-risk applicants never default.

> **Categorical note:** in the narrative tables below, a categorical name such as `PAY_0` or
> `MARRIAGE` denotes the **grouped sum of that feature's one-hot SHAP values for the row** (a
> grouped transformed-feature contribution), not a single one-hot column and not a single-player
> Shapley value. The waterfall and CSV/JSON list the individual one-hot columns, so e.g. the
> high-risk row's `PAY_0_2` column is +0.508 while the grouped `PAY_0` contribution is +0.561.
> Waterfall feature values are original-scale (one-hot 0/1); bar widths are raw log-odds.

### 6.1 Lower predicted risk — ID 5500

| | |
|---|---|
| TARGET | 0 |
| Predicted P(default) | **0.0476** |
| Raw margin | **−2.9966** (base −1.5382 + ΣSHAP −1.4585) |
| Waterfall | `reports/phase6_local_explanations/low_predicted_risk_ID5500.png` |

Main **risk-decreasing** contributions: `avg_repayment_delay` −0.296, `PAY_AMT2` −0.255,
`max_repayment_delay` −0.218, `avg_credit_utilisation` −0.154, `bill_change_1_to_2` −0.099,
`LIMIT_BAL` −0.096. Main **risk-increasing** contributions are small: `PAY_AMT1` +0.071,
`MARRIAGE` +0.045, `pay_to_bill_ratio_1` +0.043.

**Explanation:** this applicant has no repayment delay (average and maximum delay = 0) and a large
month-2 payment (≈97,470), with modest utilisation (0.236). Those factors push the default
log-odds far below the base; small positive payment/ratio effects do not offset them. The model
gives a low default probability, consistent with the observed non-default.

### 6.2 Medium predicted risk — ID 6954

| | |
|---|---|
| TARGET | 0 |
| Predicted P(default) | **0.1526** |
| Raw margin | **−1.7147** (base −1.5382 + ΣSHAP −0.1766) |
| Waterfall | `reports/phase6_local_explanations/medium_predicted_risk_ID6954.png` |

Main **risk-increasing** contributions: `avg_credit_utilisation` +0.353 (0.768), `LIMIT_BAL` +0.077
(≈70,000), `pay_to_bill_ratio_2` +0.072, `pay_to_bill_ratio_3` +0.052, `MARRIAGE` +0.047. Main
**risk-decreasing** contributions: `avg_repayment_delay` −0.266 (0), `max_repayment_delay` −0.177
(0), `PAY_0` −0.091 (grouped), `total_bill_amount` −0.043, `total_payment_amount` −0.041.

**Explanation:** high utilisation (0.768) is the dominant upward push, but the absence of
repayment delays and the bill/payment profile push back, leaving the margin slightly below the
base. The result is a low-to-medium probability (0.153), and the applicant did not default.

### 6.3 Higher predicted risk — ID 10468

| | |
|---|---|
| TARGET | 0 (false positive at this score) |
| Predicted P(default) | **0.6839** |
| Raw margin | **+0.7719** (base −1.5382 + ΣSHAP +2.3101) |
| Waterfall | `reports/phase6_local_explanations/high_predicted_risk_ID10468.png` |

Main **risk-increasing** contributions: `avg_repayment_delay` **+0.943** (2), `max_repayment_delay`
**+0.809** (2), `PAY_0` **+0.561** (grouped; category 2), `avg_credit_utilisation` +0.126 (0.947),
`bill_change_1_to_2` +0.056. Main **risk-decreasing** contributions: `PAY_AMT1` −0.126 (6,600),
`bill_change_5_to_6` −0.086, `bill_change_3_to_4` −0.052, `pay_to_bill_ratio_1` −0.029,
`MARRIAGE` −0.028.

**Explanation:** a 2-month average delay, maximum delay 2, PAY_0 = 2, and near-maximum utilisation
(0.947) push the margin strongly above base; a sizeable month-1 payment only partially offsets
them. The model reaches p = 0.684. The applicant did not default, so this is a **false positive**:
the explanation shows exactly which observed risk factors drove the overestimate. It is an
error-analysis example, not evidence for changing the threshold.

---

## 7. D. Feature dependence (top five + supplementary)

Source: `reports/phase6_shap_dependence/phase6_shap_dependence_summary.csv`; plots in the same
folder. All values are **mean SHAP in raw log-odds** within the stated bin/category. Numerical
x-axes use the original validation values (`validation[feature]`), not the standardized matrix;
categorical x-axes use the original category codes. For categoricals, the plotted SHAP value is
the **grouped** contribution (sum of that feature's one-hot SHAP columns).

### 7.1 `avg_repayment_delay` (rank 1; mean&#124;SHAP&#124; 0.348)

| Average delay bin | n | mean feature | mean SHAP |
|---|---:|---:|---:|
| (−0.001, 0.167] | 3,187 | 0.013 | **−0.221** |
| (0.167, 0.333] | 436 | 0.333 | +0.263 |
| (0.333, 1.0] | 476 | 0.725 | +0.461 |
| (1.0, 6.0] | 401 | 1.937 | **+1.036** |

Clear **monotone association**: near-zero delay is strongly protective; average delay above ~1
month adds ≈1 log-odds. This is the single strongest driver.

### 7.2 `max_repayment_delay` (rank 2; 0.297)

| Max delay bin | n | mean feature | mean SHAP |
|---|---:|---:|---:|
| (−0.001, 1.0] | 3,191 | 0.081 | **−0.172** |
| (1.0, 2.0] | 1,129 | 2.000 | +0.579 |
| (2.0, 8.0] | 180 | 3.806 | **+0.734** |

The low bin is dominated by max delay 0 (no delay); any maximum delay ≥2 is strongly positive.
The effect rises with the worst delay, complementing the average-delay feature.

### 7.3 `PAY_0` (rank 3 grouped; 0.164) — September 2005 status

| PAY_0 category | n | mean SHAP |
|---|---:|---:|
| −2 | 413 | −0.068 |
| −1 (paid duly) | 800 | −0.045 |
| 0 | 2,221 | −0.143 |
| 1 | 576 | −0.150 |
| **2** | **420** | **+0.619** |
| 3 | 51 | +0.178 |
| 4 | 8 | −0.019 |
| 5 | 3 | −0.099 |
| 6 | 4 | −0.082 |
| 8 | 4 | −0.085 |

`PAY_0 = 2` is the standout positive category; categories 0 and 1 are negative on average, and the
very high codes (4–8) are too rare (n = 3–8) to interpret reliably. The pattern is **not smooth**
across all codes (e.g. 2 is strongly positive, 1 is negative), so do not impose a simple
“higher code = higher risk” rule for this feature; the model has learned a specific pattern,
possibly interacting with the other features. The −2/0 codes are undocumented in the source
dictionary (no consumption/revolving).

### 7.4 `avg_credit_utilisation` (rank 4; 0.139)

| Utilisation bin | n | mean feature | mean SHAP |
|---|---:|---:|---:|
| (−0.101, 0.0044] | 450 | 0.001 | −0.067 |
| (0.0044, 0.0187] | 450 | 0.011 | −0.098 |
| (0.0187, 0.0565] | 450 | 0.034 | −0.104 |
| (0.0565, 0.145] | 450 | 0.095 | −0.117 |
| (0.145, 0.302] | 450 | 0.219 | **−0.144** |
| (0.302, 0.461] | 450 | 0.380 | −0.123 |
| (0.461, 0.621] | 450 | 0.543 | +0.060 |
| (0.621, 0.77] | 450 | 0.696 | +0.195 |
| (0.77, 0.901] | 450 | 0.836 | +0.209 |
| (0.901, 2.387] | 450 | 0.991 | **+0.217** |

**Non-linear / threshold-like**: below ≈0.46 the model associates utilisation with *lower* risk
(mildly), while above ≈0.62 it raises risk, strongest above 0.9. The near-zero bin is slightly
less protective than the 0.15–0.30 bin, so the relationship is not strictly monotone at the low
end. This is a model association; utilisation is correlated with limit, bills, and segment.

### 7.5 `LIMIT_BAL` (rank 5; 0.101)

| Limit bin (dataset units) | n | mean feature | mean SHAP |
|---|---:|---:|---:|
| (10k, 30k] | 608 | 23,026 | **+0.175** |
| (30k, 50k] | 578 | 49,273 | +0.161 |
| (50k, 70k] | 243 | 64,733 | +0.104 |
| (70k, 100k] | 490 | 88,265 | +0.028 |
| (100k, 140k] | 431 | 126,079 | +0.009 |
| (140k, 174k] | 350 | 157,086 | −0.076 |
| (174k, 210k] | 552 | 195,652 | −0.078 |
| (210k, 260k] | 364 | 239,066 | −0.103 |
| (260k, 360k] | 525 | 316,057 | −0.111 |
| (360k, 750k] | 359 | 460,306 | −0.103 |

**Inverse association:** lower credit limits push toward default; higher limits are protective,
with the effect flattening above ≈140k. Limit is a segment/income proxy and is not causal.

### 7.6 Supplementary: `PAY_AMT1` (rank 6; 0.081) — payment behaviour

| Payment-1 bin | n | mean feature | mean SHAP |
|---|---:|---:|---:|
| (0, 326] | 909 | 24 | +0.074 |
| (326, 1,230.7] | 441 | 827 | +0.084 |
| (1,230.7, 1,694.2] | 450 | 1,466 | +0.073 |
| (1,694.2, 2,019.0] | 450 | 1,919 | +0.070 |
| (2,019.0, 3,000.0] | 528 | 2,582 | +0.031 |
| (3,000.0, 4,200.0] | 374 | 3,599 | −0.025 |
| (4,200.0, 6,015.0] | 448 | 5,142 | −0.103 |
| (6,015.0, 10,116.4] | 450 | 8,071 | −0.117 |
| (10,116.4, 276,698] | 450 | 29,806 | **−0.145** |

**Larger month-1 payments are protective**; small payments are mildly positive. This is consistent
with payment behaviour reducing risk, and with `total_payment_amount` / `PAY_AMT2` appearing in
the global top 10.

### 7.7 Which requested themes are actually supported?

- **Repayment delays:** strongly supported (the top two features; clear monotone risk increase).
- **PAY history:** supported mainly through **PAY_0**, especially category 2; `PAY_2`–`PAY_6` did
  **not** rank in the top 20, so their individual effects are much weaker in this model. Do not
  claim all PAY months are equally important.
- **Credit utilisation:** supported, with a non-linear threshold around 0.46–0.62.
- **Payment behaviour:** supported (`PAY_AMT1`, `PAY_AMT2`, `total_payment_amount`,
  `avg_payment_to_bill_ratio`), with higher payments generally protective.

These are **model associations**, not causal effects.

---

## 8. E. Feature interpretation and mapping

### 8.1 Transformation map

The model was trained on the transformed matrix; the mapping is saved in
`phase6_shap_global_importance.csv` (`transformed_feature`, `original_feature`, `category`).
Numerical features are shown in their **original units** in the display matrices (beeswarm
colour, dependence x-axis, waterfall values). The SHAP values themselves were computed from the
frozen pipeline's transformed inputs; `build_display_frame` (script lines 95–101) substitutes the
original-scale numerical values while preserving the exact 117-column order. Per-feature
standardization is monotone, so this changes only the displayed scale, not the SHAP values or
their column alignment. One-hot names are `<COLUMN>_<CATEGORY>`:

| Original | Encoded columns | Meaning |
|---|---|---|
| `SEX` | `SEX_1`, `SEX_2` | 1 = male, 2 = female |
| `EDUCATION` | `EDUCATION_0` … `EDUCATION_6` | 1 graduate, 2 university, 3 high school, 4 others; 0/5/6 undocumented |
| `MARRIAGE` | `MARRIAGE_0` … `MARRIAGE_3` | 1 married, 2 single, 3 others; 0 undocumented |
| `PAY_0` | `PAY_0_-1`, `PAY_0_-2`, `PAY_0_0` … `PAY_0_8` | Sep 2005 repayment status |
| `PAY_2` | `PAY_2_-1`, `PAY_2_-2`, `PAY_2_0` … `PAY_2_7` | Aug 2005 |
| `PAY_3` | `PAY_3_-1`, `PAY_3_-2`, `PAY_3_0` … `PAY_3_8` | Jul 2005 |
| `PAY_4` | `PAY_4_-1`, `PAY_4_-2`, `PAY_4_0` … `PAY_4_8` | Jun 2005 |
| `PAY_5` | `PAY_5_-1`, `PAY_5_-2`, `PAY_5_0`, `PAY_5_2` … `PAY_5_7` | May 2005 |
| `PAY_6` | `PAY_6_-1`, `PAY_6_-2`, `PAY_6_0`, `PAY_6_2` … `PAY_6_8` | Apr 2005 |

`PAY_1` is absent in the source data. Repayment codes: `-1` = paid duly; `1…9` = months of delay;
`-2`/`0` = undocumented (no consumption/revolving). `PAY_5` and `PAY_6` have no category `1` in the
training encoder because it did not occur; this is correct for the frozen encoder.

### 8.2 One-hot interpretation (critical)

- With `OneHotEncoder`, the model sees **all** category columns simultaneously. A column whose
  value is 0 can still have a **non-zero SHAP value**; therefore a single `PAY_0_2` SHAP is **not**
  “the effect of PAY_0 = 2”. The useful summary is the **grouped transformed-feature contribution**:
  the sum of all PAY_0 one-hot SHAP values for that row.
- This grouped sum is **not** mathematically identical to a single Shapley value calculated with
  the original categorical feature as one player. The encoder's one-hot columns are separate model
  inputs; the sum is a post-hoc grouping of their individual TreeSHAP values.
- In the global table, the one-hot row `PAY_0_2` ranks 3rd by mean&#124;SHAP&#124;, but its mean
  SHAP is −0.035 because most rows do not have category 2. The **PAY_0 = 2 dependence value** is
  +0.619 (Section 7.3): the mean grouped PAY_0 contribution among rows with PAY_0 = 2. Always use
  the grouped original-feature table and the category dependence plot.
- **Unseen categories:** `handle_unknown="ignore"` maps unseen categories to an all-zero one-hot
  vector. Two validation rows are affected: one with an unseen `PAY_2` category and one with an
  unseen `PAY_5` category. Their categorical contribution is absorbed into the other columns and
  the base value; this is a documented limitation, not a crash or a retrain. (No test rows were
  involved.)
- The encoder uses `verbose_feature_names_out=False`, so names are the simple
  `<COLUMN>_<CATEGORY>` forms above.

### 8.3 Phase 2 feature dictionary (used for interpretation)

`PAY_0` = September 2005; `PAY_2` = August; `PAY_3` = July; `PAY_4` = June; `PAY_5` = May;
`PAY_6` = April. Derived features: `avg_repayment_delay`, `max_repayment_delay`,
`n_delayed_months`, `n_paid_duly_months`, `n_revolving_months`, `total_bill_amount`,
`total_payment_amount`, `avg_credit_utilisation`, `pay_to_bill_ratio_1…6`,
`avg_payment_to_bill_ratio`, `bill_change_1_to_2…5_to_6`, `negative_bill_1…6`,
`n_negative_bill_months`, `total_negative_bill_amount`. The SHAP results are consistent with the
dictionary's intent (delays; utilisation; payments), but see the causal caveat below.

### 8.4 No causal claims

SHAP explains **this model's output on this dataset**. It does not prove that changing a feature
would change a real applicant's default probability. Features are correlated (e.g. limit,
utilisation, bills, payments, income/segment), and TreeSHAP's path-dependent attribution can split
credit among correlated features differently from an interventional analysis. Treat every
statement above as an **association learned by the frozen model**, not a causal effect or a fair-
lending conclusion.

---

## 9. Reproducibility and performance

| Item | Value |
|---|---|
| Random seed | **42** |
| Reference sample | **1,000** train rows, random without replacement, `numpy.random.default_rng(42)` |
| Explanation sample | **4,500** validation rows (full validation) |
| Compatibility test | 100 reference rows (candidate background); 60 validation rows |
| SHAP method | `TreeExplainer`, `tree_path_dependent`, `model_output="raw"` (exact TreeSHAP) |
| Main SHAP runtime | **0.55 s** for 4,500 × 117 |
| Total script wall time | **4.30 s** (log-reported); ~5.6 s including process start/plots |
| Peak RSS | **347.9 MB** |
| Warnings | **0** (main and reference runs) |
| Script SHA-256 | `350799a6501ea92e0b24517ffed55d648814405c2e6a550452163e8299ade118` |
| Hardware | AMD Ryzen 7 8845HS, 8c/16t; 14 GiB RAM; RTX 4060 Laptop present but **unused** (CPU-only estimator); ~12 GB free disk |
| OS / Python | Linux 7.0.0-44-generic; Python 3.14.4 |
| Packages | shap 0.54.1, slicer 0.0.8, scikit-learn 1.9.0, numpy 2.3.5, pandas 3.0.3, scipy 1.18.0, joblib 1.5.3, matplotlib 3.11.0 |

**Computation budget:** TreeSHAP path-dependent is fast for this model (350 iterations, shallow
trees); the full-validation run was measured at 0.55 s after a 60-row smoke test. No large
background/interventional computation was launched. The interventional test was bounded to 60
rows and rejected on correctness before any larger run.

**Saved SHAP values:**

- `reports/phase6_shap_values.npz` — `shap_values` (4500 × 117, float32), `feature_names` (117),
  `ids` (4500), `group_hash` (4500), `base_value` = −1.538155. Row order matches
  `phase6_shap_sample_metadata.csv` (verified: IDs and group hashes align).
- `reports/phase6_shap_sample_metadata.csv` — `ID`, `group_hash`, `TARGET`,
  `predicted_probability`, `raw_margin`, `base_value` for all 4,500 validation rows.
- `reports/phase6_shap_reference_values.npz` — 1,000 × 117 reference SHAP values, feature names,
  row indices, IDs, group hashes, base value.
- `reports/phase6_shap_reference_sample.csv` — reference sample rows/identifiers.

**Float32 note:** the saved NPZ is float32 to keep size reasonable (1.1 MB). Re-summing it gives
`max|base+ΣSHAP − margin| = 5.43e-07` and `max|sigmoid(base+ΣSHAP) − predict_proba| = 1.35e-07`.
The in-run float64 computations were exact to `4.0e-15` / `1.1e-16`.

**Train-versus-validation ranking consistency:** SHAP values computed on the 1,000 **training
reference rows** (same background-free explainer) versus the full **validation** set: feature-level
Spearman ρ = **0.9997**, top-20 overlap **20/20**; original-feature Spearman ρ = **0.9982**, top-10
overlap **9/10**. This measures **agreement between train-row and validation-row SHAP rankings**;
it is **not** a test of stability to the 1,000-row background/reference sample, because the
tree-path-dependent explainer is background-free. (The artifact is still named
`phase6_shap_stability.json`; its content is this ranking-consistency comparison.)

**Run note (transparency):** the first execution had a local-example indexing bug (a loop variable
named `target` shadowed the target-column name, causing a `KeyError`). No model or data was
touched; the bug was fixed, and the reported run above is the clean rerun. The final script
SHA-256 is the value above.

**Reproducibility gap:** `shap` and `slicer` are **not** pinned in `requirements.txt` (which was
left unchanged in this phase). To reproduce, install `shap==0.54.1 slicer==0.0.8`; all other
versions match the recorded environment.

---

## 10. Deliverables and artifacts

**Required:**

| Path | Contents |
|---|---|
| `scripts/phase6_shap_analysis.py` | Reproducible analysis script (no `.fit`; reads train/validation only) |
| `reports/phase6_shap_global_importance.csv` | 117 transformed features, mean&#124;SHAP&#124;, mean SHAP, share, original mapping |
| `reports/phase6_shap_summary.png` | Beeswarm summary |
| `reports/phase6_shap_bar.png` | Mean&#124;SHAP&#124; bar (transformed features) |
| `reports/phase6_shap_dependence/` | Top-5 + supplementary dependence plots and `phase6_shap_dependence_summary.csv` |
| `reports/phase6_local_explanations/` | 3 waterfall PNGs + full CSV/JSON for the three examples |
| `reports/phase6_shap_run.log` | Full run log |
| `docs/PHASE_6_SHAP_EXPLAINABILITY.md` | This report |

**Supporting artifacts (also created):**

- `reports/phase6_shap_global_importance_by_original_feature.csv` — 51 original features,
  one-hot aggregated.
- `reports/phase6_shap_bar_by_original_feature.png` — aggregated bar chart.
- `reports/phase6_shap_method_compatibility.json` — the four compatibility tests.
- `reports/phase6_shap_values.npz`, `phase6_shap_sample_metadata.csv` — reproducible SHAP values
  with feature names and sample identifiers.
- `reports/phase6_shap_reference_values.npz`, `phase6_shap_reference_sample.csv`,
  `phase6_shap_stability.json` — training-reference SHAP run and train-versus-validation
  ranking-consistency evidence (filename retains the legacy “stability” label).

**Dependence plots:** `top5_avg_repayment_delay.png`, `top5_max_repayment_delay.png`,
`top5_PAY_0.png`, `top5_avg_credit_utilisation.png`, `top5_LIMIT_BAL.png`,
`supplementary_PAY_AMT1.png`.

**Local waterfalls:** `low_predicted_risk_ID5500.png`, `medium_predicted_risk_ID6954.png`,
`high_predicted_risk_ID10468.png`.

No existing model artifact was deleted. `models/phase4/`, `models/phase3/`, and all Phase 3/4/5
reports are untouched.

---

## 11. Integrity checks

| Check | Verdict | Evidence |
|---|---|---|
| Frozen model SHA-256 unchanged | **PASS** | `1ad74711…ccd1f6` before and after; MD5 `4c856f3a…` unchanged |
| Train data unchanged | **PASS** | MD5 `3afc4ca2…`; script before/after check |
| Validation data unchanged | **PASS** | MD5 `95546464…`; script before/after check |
| Test data unchanged | **PASS** | SHA-256 `8de8df3e…`; MD5 `562d0e1c…` before/after (external) |
| `feature_lists.json` unchanged | **PASS** | MD5 `83529c25…` |
| No model fit/retraining | **PASS** | no `.fit` in script; model loaded via `joblib.load`; params verified |
| No threshold/hyperparameter change | **PASS** | no `0.29` or `set_params` usage; frozen params printed |
| No test labels/predictions/data read | **PASS** | script reads only `train.csv` + `validation.csv`; logs “holdout partition not read” |
| Phase 5.2 test artifacts untouched | **PASS** | all `phase5_2_*`/doc mtimes are 04:51–04:55, before the Phase 6 run; `phase5_2_test_predictions.csv` MD5 `7965568b…` and `phase5_2_test_metrics.json` MD5 `c243d07a…` unchanged |
| SHAP values reproducible/saved | **PASS** | NPZ + metadata + reference NPZ; IDs/group hashes aligned; exact additivity |
| No non-SHAP substitution | **PASS** | exact TreeSHAP chosen only after compatibility tests; interventional rejected |
| Positive class explained | **PASS** | class-1 raw margin; base −1.538155; sigmoid link verified |
| Output scale documented | **PASS** | raw log-odds; no percentage-point claims; probability link documented |
| Model artifact not deleted | **PASS** | model present; hash unchanged |

**Overall integrity: PASS.**

**Post-publication audit note (2026-12-09):** this audit corrected the base-value,
ranking-consistency and categorical-grouping wording in this report and verified the
colour/display matrix used for the plots; it did not read test data, test labels, test
predictions, or Phase 5.2 prediction artifacts, and did not modify the model, data,
preprocessing, SHAP values, or plots. See `reports/phase6_shap_audit_corrections.txt`.

---

## 12. Limitations and warnings

1. **TreeSHAP is model-specific, not causal.** Path-dependent TreeSHAP is exact for this model's
   output but attributes credit through tree paths; with correlated features it can differ from an
   interventional analysis. SHAP values are not causal effects.
2. **One-hot columns are not individually interpretable.** Inactive columns can carry non-zero
   SHAP; use the grouped original-feature table and category dependence. The lone `PAY_0_2`
   mean SHAP (−0.035) is not a single-player Shapley value for PAY_0; the mean grouped PAY_0
   contribution among rows with PAY_0 = 2 is +0.619.
3. **Two validation rows have unseen categories** (one `PAY_2`, one `PAY_5`) and become all-zero
   one-hot vectors because of `handle_unknown="ignore"`. This affects those rows' decomposition;
   it is not a retrain and no test row is involved.
4. **All three local examples are TARGET = 0**, including the high-risk false positive. Selection
   was by predicted-probability quantiles, not outcome, to avoid cherry-picking. The high example
   is an error-analysis case, not evidence to change the threshold.
5. **Rare `PAY_0` categories** (codes 4–8, n = 3–8) are unstable; do not overinterpret them. The
   `PAY_0 = 2` effect is robust in this sample but may reflect a specific delinquency/segment
   pattern.
6. **Reference sample is 1,000 rows.** The chosen method is background-free, so this does not
   change the validation values, but the train-versus-validation ranking-consistency check is
   finite-sample (ρ = 0.9997; top-20 20/20). It does not measure sensitivity to a background
   sample.
7. **Probability-space SHAP is not additive** (interventional residual 0.037); all reported values
   are raw log-odds. To discuss probability, apply `sigmoid` to the **total** margin; do not sum
   percentage-point contributions.
8. **Saved float32 NPZ rounds** the exact float64 values (additivity residual 5.4e-07). Use the
   full-precision in-run values or recompute if exact arithmetic is required.
9. **`shap`/`slicer` are not pinned** in `requirements.txt`; versions are recorded here and in the
   log. This is a reproducibility gap, not a model change.
10. **Only the frozen unweighted HistGradientBoosting model was explained.** The balanced model and
    RandomForest from Phase 4 were not used; no model selection or threshold change was made.
11. **No test evidence is used or implied.** Phase 5.2's approved test results are separate and
    untouched; this phase makes no new test claim.

---

## 13. Verdicts

| Requirement | Verdict |
|---|---|
| Read-only audit; compatibility tested before algorithm choice | **PASS** |
| Reliable SHAP method feasible and used (no substitution) | **PASS** |
| Train background/reference only; validation for explanations | **PASS** |
| No test labels/predictions/data; no `phase5_2_test_predictions.csv` | **PASS** |
| Positive-class explanation; raw vs probability scale documented | **PASS** |
| A. Global mean&#124;SHAP&#124;, ranking, top 20 | **PASS** |
| B. Beeswarm summary and direction | **PASS** |
| C. Three local examples with waterfalls and explanations | **PASS** |
| D. Top-5 dependence, repayment/PAY/utilisation/payment themes | **PASS** |
| E. Encoding map, one-hot interpretation, no causal claims | **PASS** |
| Reproducibility (seed, sizes, runtime, RAM, hardware, saved values) | **PASS** (with the documented warnings) |
| Integrity checks (model/data/test artifacts, no fit, no threshold change) | **PASS** |
| No Phase 7 work | **PASS** |

**No FAIL.** The phase is complete with documented WARNINGs (method is model-specific/non-causal;
one-hot aggregation caveat; two unseen categories; all local examples non-default; float32
rounding; shap/slicer not pinned).

---

## 14. Status

Phase 6 is complete: the frozen model was explained with exact TreeSHAP in raw log-odds space,
using a train reference sample and the full validation partition, with no test access, no
retraining, and no threshold or hyperparameter changes. All required artifacts and the reproducible
SHAP values are saved.

**STOP — awaiting review/approval before Phase 7.**

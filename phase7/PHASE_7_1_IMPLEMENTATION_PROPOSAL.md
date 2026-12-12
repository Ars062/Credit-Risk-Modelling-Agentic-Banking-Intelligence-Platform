# Phase 7.1 — Revised Implementation Proposal

**Project title:** Credit Risk Segmentation & Portfolio Proxy Analytics — UCI Taiwan Credit Card Dataset

**Status:** PROPOSAL ONLY — awaiting review and explicit approval. No segmentation implementation, assignments, summaries, or data outputs have been created. This revision updates the existing proposal file in place; no additional files were created.

**Date:** 2026-12-09

**Revision:** 3 (final review clarifications applied; proposal only)

**Revision 3 note:** All four feature formulas were re-read from `scripts/preprocess.py` and cross-checked against `docs/FEATURE_DICTIONARY.md`; no code/dictionary discrepancy was found. This revision makes Stage A (segmentation) and Stage B (descriptive target analysis) explicit, adds the average-monthly-versus-total-payment-ratio comparison, and sets the exact segment-size bands (<1% CRITICAL; 1% to <5% SMALL). Final clarifications: S3 retains `avg_payment_to_bill_ratio` (unweighted average of six monthly ratios), 0.80 is stated as a descriptive heuristic, Stage A assignment files must be fully written/frozen before Stage B joins target, and the deliverable count is reconciled. No implementation or output was created.

---

## 0. Review findings and resolution map

| # | Mandatory correction | Resolution in this revision |
|---:|---|---|
| 1 | Verify every proposed feature formula against the implementation | §3 — code references and feature-dictionary cross-check |
| 2 | Resolve S3 negative monthly bills | §4.2 — explicit `n_negative_bill_months == 0`; counts unchanged; audit evidence |
| 3 | Training-only utilisation thresholds 0.70/0.75/0.80/0.85/0.886 | §4.3 — actual counts and percentages before precedence; no target used |
| 4 | Independent raw matches before precedence + final counts after precedence | §4.1 and §4.4 — full table |
| 5 | Separate Stage A segmentation from Stage B descriptive target analysis | §5 — explicit Stage A/B split; target isolation checks |
| 6 | Rename S4 | §4.1 — “Lower credit-limit segment” |
| 7 | Rename S6 | §4.1 — “Other behavioural profiles” |
| 8 | Explain average monthly payment-to-bill ratio vs total payments / total bills | §3.5 — formula comparison and train evidence |
| 9 | Segment-size warnings: <1% critical; 1% to <5% small | §4.4 — exact bands |
| 10 | Automated checks: forbidden columns, test exclusion, frozen model, Phase 1–6 immutability | §7 — C03, C07, C08, C09 |

**No target/default rate was used to choose any rule, cut-point, or segment.** Target is used only after assignment for descriptive default-rate summaries.

---

## 1. Scope and boundaries

- Use `data/processed/train.csv` to develop and define segmentation rules.
- Use `data/processed/validation.csv` only to apply the frozen rules and report descriptive results.
- Do **not** open or use `data/processed/test.csv`.
- Do **not** load, retrain, tune, or modify the frozen Phase 4 model.
- Do **not** generate synthetic data.
- Do **not** modify existing source datasets or Phase 1–6 artefacts.
- Exclude `ID`, `group_hash`, and the target from segmentation inputs.
- Exclude protected demographic attributes (`SEX`, `AGE`, `EDUCATION`, `MARRIAGE`) from segmentation criteria.

This is **not** real-bank portfolio segmentation. It is a descriptive, rule-based segmentation of the UCI Taiwan credit-card dataset. No causal, predictive, EAD, LGD, recovery, or expected-loss claims will be made.

---

## 2. Read-only inspection summary

- `data/processed/` contains `train.csv` (20,989 rows, 54 columns), `validation.csv` (4,500 rows, 54 columns), encoded variants, `feature_lists.json`, and fitted transformers.
- Candidate rule fields have **zero missing values** in train and validation.
- `phase7/` contained only the original proposal file before this revision.
- `scripts/` contains Phase 3–6 scripts and `preprocess.py`; `reports/` contains Phase 3–6 outputs; `docs/` contains Phase 2–7 documentation.
- Git working tree was clean before this revision; no Phase 1–6 artefact is modified.

Train-only distribution facts used for rule design (no target):

| Quantity | Value |
|---|---:|
| Train rows | 20,989 |
| `avg_credit_utilisation` median | 0.2827 |
| `avg_credit_utilisation` 90th percentile | 0.8864 |
| `avg_credit_utilisation` range | −0.2326 to 5.3643 |
| `max_repayment_delay` = 0 / = 1 / ≥ 2 | 13,977 / 1,177 / 5,835 |
| `LIMIT_BAL` 25th percentile | 50,000 |
| `avg_payment_to_bill_ratio` median | 0.0652 |
| `avg_payment_to_bill_ratio` range | −5,904.73 to 3,703.44 |
| Rows with `avg_payment_to_bill_ratio` < 0 | 982 |
| Rows with ratio < 0 but `n_negative_bill_months` = 0 | 0 |

---

## 3. Exact formulas for the four reviewed features

Source of formulas: `scripts/preprocess.py` and `docs/FEATURE_DICTIONARY.md` §§3.1–3.6. No formula below uses the target.

**Verification status:** all four formulas below were re-read from `scripts/preprocess.py` and cross-checked against the feature dictionary. The column lists are defined at `scripts/preprocess.py:93–95`: `PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]` (no `PAY_1`), `BILL_COLS = BILL_AMT1…6`, and `PAY_AMT_COLS = PAY_AMT1…6`. No discrepancy was found between code and dictionary.

### 3.1 `max_repayment_delay`

**Code:** `scripts/preprocess.py:167–172`

```python
pay_values = out[PAY_STATUS_COLS].to_numpy(dtype=float)
delay_matrix = np.where(pay_values > 0, pay_values, 0.0)
out["avg_repayment_delay"] = delay_matrix.mean(axis=1).round(4)
out["max_repayment_delay"] = delay_matrix.max(axis=1)
```

**Feature dictionary:** `docs/FEATURE_DICTIONARY.md` §3.1:
`max_repayment_delay = max(max(0, PAY_0…PAY_6))`.

**Exact meaning:** the largest positive repayment-delay code across the six available payment-status months (`PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`; `PAY_1` is absent from the dataset). Codes `−2`, `−1`, and `0` are treated as 0 delay; positive codes 1–8 are months delayed. It is a **worst-month** descriptor, not the current month's status.

**Limitation:** it collapses all six months into one maximum; it does not distinguish a single 2-month delay from multiple 2-month delays, and it is not a probability of default.

### 3.2 `avg_credit_utilisation`

**Code:** `scripts/preprocess.py:181–186`

```python
limit = out["LIMIT_BAL"].to_numpy(dtype=float).reshape(-1, 1)
bill_matrix = out[BILL_COLS].to_numpy(dtype=float)
utilisation_matrix = bill_matrix / limit
out["avg_credit_utilisation"] = utilisation_matrix.mean(axis=1).round(6)
```

**Feature dictionary:** `docs/FEATURE_DICTIONARY.md` §3.3:
`mean(BILL_AMT_i / LIMIT_BAL)` for i = 1…6; `LIMIT_BAL ≥ 10,000`, so the denominator is never zero.

**Exact meaning:** the unweighted mean of six monthly bill-to-limit ratios.

**Limitations:**
- Each month has equal weight regardless of bill size; it is not a current utilisation figure.
- Negative bill amounts (credit balances/overpayments) produce negative monthly ratios and can make the average negative.
- There is no clipping; the train range is −0.2326 to 5.3643, so a small number of extreme values remain.
- The 0.80 cut is a heuristic on this six-month average, not a regulatory or current-utilisation threshold.

### 3.3 `avg_payment_to_bill_ratio`

**Code:** `scripts/preprocess.py:188–202`

```python
for i in range(1, 7):
    bill = out[f"BILL_AMT{i}"].to_numpy(dtype=float)
    pay = out[f"PAY_AMT{i}"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(bill != 0, pay / bill, 0.0)
    ratio = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)
    out[f"pay_to_bill_ratio_{i}"] = ratio.round(6)

out["avg_payment_to_bill_ratio"] = (
    out[[f"pay_to_bill_ratio_{i}" for i in range(1, 7)]]
    .mean(axis=1)
    .round(6)
)
```

**Feature dictionary:** `docs/FEATURE_DICTIONARY.md` §3.4:
`pay_to_bill_ratio_i = PAY_AMT_i / BILL_AMT_i`; if `BILL_AMT_i == 0` the ratio is defined as 0; `avg_payment_to_bill_ratio = mean(pay_to_bill_ratio_1…6)`.

**Exact meaning:** the unweighted mean of six monthly payment-to-bill ratios.

**Formula limitations (explicit):**
- **Equal-month weighting:** every month counts equally, regardless of bill size. A client paying a large amount against one small bill and paying nothing against five large bills can have a higher average ratio than a client who consistently pays 10% of a large balance.
- **Zero-bill dilution:** months with `BILL_AMT_i == 0` are set to 0 and then averaged. A zero-bill month therefore pulls the average toward 0 rather than being excluded or weighted by balance.
- **Negative bills:** `BILL_AMT_i < 0` produces a negative ratio when `PAY_AMT_i > 0`; negative ratios can make the average negative. All 982 train rows with a negative average ratio have at least one negative-bill month.
- **Extreme ratios:** near-zero positive bill denominators can produce very large ratios. The train range is −5,904.73 to 3,703.44. `nan`/`inf` values are mapped to 0 by construction, but finite extreme values remain.
- **Not a dollar-weighted payment rate:** the feature is not “share of total balance repaid” and must not be described as such. The `< 0.10` cut is a descriptive heuristic, not a contractual payment rate.

### 3.4 `n_negative_bill_months`

**Code:** `scripts/preprocess.py:210–218`

```python
for i in range(1, 7):
    out[f"negative_bill_{i}"] = (out[f"BILL_AMT{i}"] < 0).astype(int)

out["n_negative_bill_months"] = (
    out[[f"negative_bill_{i}" for i in range(1, 7)]].sum(axis=1)
)
```

**Feature dictionary:** `docs/FEATURE_DICTIONARY.md` §3.6:
`negative_bill_i = 1` if `BILL_AMT_i < 0` else 0; `n_negative_bill_months = sum(negative_bill_1…6)`.

**Exact meaning:** count (0–6) of months with a negative bill amount, interpreted as a credit balance or overpayment.

**Limitation:** it counts months only, not amounts; a single large credit balance and six small ones both contribute to the count differently. It is used in this proposal only as an explicit S3 exclusion condition, not as a risk score.

### 3.5 Unweighted average monthly payment-to-bill ratio vs total payments / total bills

The S3 rule uses `avg_payment_to_bill_ratio`, the **unweighted (equal-weighted) mean of six monthly payment-to-bill ratios**, not the ratio of total payments to total bills:

```text
avg_monthly = (1/6) * sum_{i=1..6} (PAY_AMT_i / BILL_AMT_i), with BILL_AMT_i == 0 -> 0
total_ratio = sum_{i=1..6} PAY_AMT_i / sum_{i=1..6} BILL_AMT_i, if total bill != 0
```

They are different constructs:

- **Weighting:** every month has equal weight in `avg_monthly`; `total_ratio` is implicitly weighted by each month's bill size.
- **Zero-bill months:** in `avg_monthly` a zero-bill month contributes 0 to the numerator of the mean; in `total_ratio` it contributes nothing to either numerator or denominator.
- **Negative bills:** negative bills can make monthly ratios negative and distort the average; S3 excludes them via `n_negative_bill_months == 0`. The total ratio has a different denominator sensitivity.
- **Extreme values:** the mean is sensitive to extreme monthly ratios; the total ratio is a different transformation of the same values.

Train evidence (actual, not assumed):

| Population | n | Pearson | Spearman | Median avg-monthly | Median total-ratio |
|---|---:|---:|---:|---:|---:|
| total bill != 0 | 20,401 | 0.008 | 0.666 | 0.0690 | 0.0945 |
| no negative-bill months, total bill != 0 | 19,038 | 0.041 | 0.841 | 0.0762 | 0.0831 |
| S3 population (`util >= 0.80`, `nb == 0`, total bill != 0) | 3,494 | 0.309 | 0.985 | 0.0428 | 0.0425 |

The near-zero overall Pearson is driven by extreme/negative values; the rank association is moderate overall and very high inside the S3 population. Classification inside the S3 population: `avg_monthly < 0.10` selects 3,164 rows; `total_ratio < 0.10` selects 3,201; overlap 3,159; 5 selected only by average; 42 only by total.

**Decision (final for this proposal):** S3 retains `avg_payment_to_bill_ratio`, the **unweighted average of six monthly payment-to-bill ratios**. This is a **different construct** from "share of total billed amount repaid" (total payments / total bills) and must not be described as the latter. Any future proposal that intends the total-payments/total-bills meaning must redefine the rule with `total_payment_amount / total_bill_amount`, add those inputs to Stage A, and re-freeze the rules (§10.1).

---

## 4. Revised frozen rule set

Rules are evaluated **in order; first match wins**. `S6` is the exhaustive fallback, so every record receives exactly one segment. Precedence resolves overlap.

### 4.1 Rule table with counts before and after precedence

“Raw matches” = rows satisfying that rule's condition independently, before excluding rows already captured by earlier rules. These raw counts overlap and therefore do not sum to 20,989. “Final” = rows assigned after ordered precedence. Percentages are of the 20,989 train rows.

| Order | ID | Segment name | Exact rule | Raw matches (n, %) | Final (n, %) |
|---:|---|---|---|---:|---:|
| 1 | S1 | Severe delinquency | `max_repayment_delay >= 2` | 5,835 (27.80%) | 5,835 (27.80%) |
| 2 | S2 | Moderate delinquency | `max_repayment_delay == 1` | 1,177 (5.61%) | 1,177 (5.61%) |
| 3 | S3 | High utilisation, weak payment (no negative-bill months) | `avg_credit_utilisation >= 0.80` AND `avg_payment_to_bill_ratio < 0.10` AND `n_negative_bill_months == 0` | 3,164 (15.07%) | 1,603 (7.64%) |
| 4 | S4 | **Lower credit-limit segment** | `LIMIT_BAL <= 50000` | 5,334 (25.41%) | 2,225 (10.60%) |
| 5 | S5 | Low utilisation | `avg_credit_utilisation <= 0.30` | 10,722 (51.08%) | 6,937 (33.05%) |
| 6 | S6 | **Other behavioural profiles** | Fallback (all remaining) | 20,989 (100% fallback pool) | 3,212 (15.30%) |

Final counts sum to 20,989. There are **no unassigned rows**.

**Renames per review:** S4 is now “Lower credit-limit segment” (structural characteristic, not a risk grade); S6 is now “Other behavioural profiles” (mixed/benchmark fallback, not a “standard” or “good” segment).

### 4.2 S3 negative-bill resolution

The original S3 used `0 <= avg_payment_to_bill_ratio < 0.10` and claimed this excluded negative-bill artefacts. The audit result:

- Original S3 raw matches: **3,164**; of those, **0** have `n_negative_bill_months > 0`.
- All **982** train rows with `avg_payment_to_bill_ratio < 0` have `n_negative_bill_months > 0`; **0** rows have a negative ratio with `n_negative_bill_months == 0`.
- Nine high-utilisation rows have negative-bill months; all have negative average ratios.

So the original `ratio >= 0` condition **empirically** excluded negative-bill rows in this training set, but that is a data-dependent coincidence, not a mathematical guarantee. The revised S3 makes the exclusion explicit:

```text
avg_credit_utilisation >= 0.80
AND avg_payment_to_bill_ratio < 0.10
AND n_negative_bill_months == 0
```

Because `n_negative_bill_months == 0` implies no negative monthly bill and therefore no negative monthly ratio, the separate `ratio >= 0` condition is redundant and is omitted. **Train counts are unchanged:** raw 3,164 (15.07%), final 1,603 (7.64%). Automated check C05 will assert that every S3 row has `n_negative_bill_months == 0`.

S3 uses the average monthly ratio, not the total-payments/total-bills ratio; the two are different constructs (§3.5). If the intended meaning is the latter, the rule must be redefined and re-frozen.

### 4.3 Training-only utilisation threshold comparison

The table below reports **eligible train rows before any other rule or precedence**: rows with `avg_credit_utilisation >= cut`. It does **not** apply the S3 payment-ratio or negative-bill conditions, and it does **not** use the target or default rate.

| Utilisation cut | Eligible train rows (n) | % of train |
|---:|---:|---:|
| 0.700 | 5,024 | 23.94% |
| 0.750 | 4,287 | 20.42% |
| 0.800 | 3,503 | 16.69% |
| 0.850 | 2,699 | 12.86% |
| 0.886 | 2,106 | 10.03% |

**Proposed cut: 0.80 (retained).** This is a **descriptive segmentation heuristic, not a regulatory, validated, or supervisory risk threshold**, and it is not a probability cut-off. Rationale, using feature-only coverage and interpretability (no target):
- 0.80 is a round threshold close to the train 90th percentile (0.8864).
- It leaves 3,503 eligible rows (16.69%) before the S3 payment/negative-bill conditions; after all S3 conditions and precedence, S3 contains 1,603 rows (7.64%).
- 0.70/0.75 broaden the eligible pool; 0.85/0.886 narrow it. The reviewer may select a different cut; if so, the rule must be re-frozen and the train/validation counts regenerated before validation is touched.

No default rate, target, or model score was used to produce or choose this table.

### 4.4 Small-segment warnings

Warning rules (applied per partition after assignment; no automatic merging or rule changes):

- **CRITICAL:** a segment has **< 1%** of the partition.
- **SMALL (warning):** a segment has **>= 1% and < 5%** of the partition.
- **OK:** a segment has **>= 5%** of the partition.

The bands are percentage-based exactly as specified: train n=20,989; validation n=4,500. Row counts are reported alongside for context, but do not change the band. Train result: **no CRITICAL or SMALL warnings.** The smallest final segment is S2 with 1,177 rows (5.61%). Validation will be checked with the same bands; any warning will be written to `phase7_1_checks.json` and the results documentation. Validation warnings do not permit post-hoc rule changes.

### 4.5 Cut-point rationale (feature-only; target never used)

- `max_repayment_delay` 1 vs ≥2: documented PAY codes mean months delayed; 2+ is a materially worse arrears state. Train: 0 delay 13,977; exactly 1 → 1,177; ≥2 → 5,835.
- `avg_credit_utilisation >= 0.80`: see §4.3; a **descriptive segmentation heuristic, not a regulatory or validated risk threshold**, near the 90th percentile, chosen on coverage/interpretability only.
- `avg_credit_utilisation <= 0.30`: round low-utilisation threshold near the train median (0.2827).
- `avg_payment_to_bill_ratio < 0.10`: round “average monthly payment ratio below 10%” heuristic (train median 0.0652). It is the equal-weighted mean of six monthly ratios, not total payments / total bills; see §3.5. S3 explicitly requires `n_negative_bill_months == 0` to remove negative-bill artefacts.
- `LIMIT_BAL <= 50,000`: the train 25th percentile is exactly 50,000; round small-credit-line threshold. This is a structural/portfolio characteristic, not a risk grade.

No `SEX`, `AGE`, `EDUCATION`, or `MARRIAGE` is used. `ID`, `group_hash`, and target are not segmentation inputs.

---

## 5. Stage A segmentation versus Stage B descriptive target analysis

### 5.1 Stage A — rule-time inputs (the only columns passed to assignment)

| Input | Role |
|---|---|
| `max_repayment_delay` | S1/S2 delinquency condition |
| `avg_credit_utilisation` | S3 high-utilisation and S5 low-utilisation conditions |
| `avg_payment_to_bill_ratio` | S3 weak-payment condition |
| `n_negative_bill_months` | S3 negative-bill exclusion |
| `LIMIT_BAL` | S4 lower-credit-limit condition |

### 5.2 Stage A — forbidden at rule time

`default payment next month` (target), `ID`, `group_hash`, `SEX`, `AGE`, `EDUCATION`, `MARRIAGE`, and every other column. `ID` is used only for traceability/join after assignment; `group_hash` is not used at all; the target is not used at all until after assignment.

### 5.3 Stage B — post-assignment descriptive target analysis

Stage A ends only when **both** the train and validation assignment files have been fully written, flushed, and frozen (row counts and SHA-256 recorded). Only then may Stage B join the target by `ID` **solely** to compute descriptive default counts/rates per segment. The ordering is mandatory: assignment files first, target join second. Freeze evidence (the assignment-freeze marker) is the recorded row counts and SHA-256 of both assignment files in the run log and `phase7_1_checks.json`, written before Stage B starts. Reporting may also use descriptive fields (limit, utilisation, delay, payment, negative-bill indicators) for segment profiles. Target-derived columns are never passed to `assign_segments` and never influence rule conditions, cut-points, precedence, or labels.

**Mechanism:** `assign_segments(features: pd.DataFrame, rules: dict) -> pd.Series`. The function has no target argument. The script validates that `features.columns` equals the five Stage A inputs in §5.1 before calling it; target, `ID`, and `group_hash` are absent. Assignments are written first; summaries are computed in a separate Stage B step that joins target by `ID`. Checks C03 and C04 assert this separation.

---

## 6. Methodology

1. **Pre-flight verification (read-only, Stage A):** confirm train/validation schemas, row counts (20,989 / 4,500), and zero missing values in the five rule inputs; record MD5/SHA-256 of `train.csv`, `validation.csv`, `feature_lists.json`, and the frozen Phase 4 model. Confirm only train/validation are read; test is never opened. Confirm the frozen model is hashed, not loaded.
2. **Freeze rules (Stage A):** create `phase7/segment_rules.json` with version `7.1.1`, precedence, exact conditions, cut-points, names, interpretations, allowed inputs, forbidden inputs, and the negative-bill exclusion. Record its SHA-256. The script reads this file; it does not derive or alter rules on validation.
3. **Stage A assignment:** apply ordered first-match logic to train, then validation, using only the five Stage A columns. Assert exactly one label per row and no missing labels. Write assignments with `ID` (traceability only), `segment_id`, and `segment_name`. No target or `group_hash` in assignments.
4. **Stage B summaries (only after both assignment files are fully written and frozen; C04b):** join the target by `ID` only for descriptive default rates. Produce per-segment: n, %, default count/rate, mean/median `LIMIT_BAL`, mean/median utilisation, mean/median `avg_repayment_delay` and `max_repayment_delay`, mean `n_delayed_months`, % with `PAY_0 >= 1` and `PAY_0 >= 2`, mean/median payment ratio, and % with negative-bill months. Include raw-match and final counts; include small-segment warnings using the §4.4 bands. Separate train/validation tables plus a combined tidy table.
5. **Validation use (Stage B):** apply frozen rules exactly; report descriptive results only. No cut-point adjustment, no model scoring, no causal/predictive claims.
6. **Automated checks:** write `phase7/phase7_1_checks.json` with the checks in §7.
7. **Documentation:** rules and precedence, formula definitions and limitations, threshold comparison table, train/validation summary tables, assumptions, limitations, reproducibility, file manifest, and check results.

Seed 42; environment versions and all hashes are recorded in the log and checks JSON.

---

## 7. Automated checks (exact pass criteria)

| ID | Check | Pass criterion |
|---|---|---|
| C01 | Complete assignment | Every train and validation row has exactly one `segment_id`; zero null/empty labels; counts sum to 20,989 and 4,500. |
| C02 | Rule/config consistency | Segment IDs/names exactly match `segment_rules.json`; precedence order matches; no overlapping final labels; S6 is the only fallback. |
| C03 | Forbidden rule inputs | `rule_inputs_used ⊆ {max_repayment_delay, avg_credit_utilisation, avg_payment_to_bill_ratio, n_negative_bill_months, LIMIT_BAL}`; `forbidden_columns_used == []` for `ID`, `group_hash`, target, `SEX`, `AGE`, `EDUCATION`, `MARRIAGE`. |
| C04 | Target isolation | Stage A assignment receives no target column (`target_in_rule_inputs == false`); target joins only after assignment files are written (`target_used_before_assignment == false`); Stage B summaries join target by `ID` only. |
| C04b | Assignment-before-target ordering | Assert both assignment CSVs exist with expected row counts (20,989 / 4,500) and recorded SHA-256 **before** any target join; assert the Stage A feature frame contains none of `ID`, `group_hash`, target; assert Stage B is invoked only after the assignment-freeze marker is written. |
| C05 | S3 negative-bill exclusion | Every S3 row has `n_negative_bill_months == 0`; no S3 row has a negative `avg_payment_to_bill_ratio`; train raw/final counts are 3,164 / 1,603; validation counts recorded. |
| C06 | Segment counts and warnings | Raw-before-precedence and final-after-precedence counts recorded for both partitions; §4.4 bands applied (CRITICAL <1%, SMALL 1% to <5%, OK >=5%); warnings listed; no automatic merge/rule change. |
| C07 | Test isolation | `files_read` contains only `data/processed/train.csv`, `data/processed/validation.csv`, and `data/processed/feature_lists.json` (plus this config/script); `test.csv` and Phase 5.2 test artefacts are not in `files_read` and are not opened. |
| C08 | Frozen model not loaded | No `joblib.load`, `pickle.load`, or model deserialisation of the Phase 4 model; only SHA-256 hashing; model hash unchanged before/after. |
| C09 | Frozen artefacts unchanged | Before/after MD5 and SHA-256 match for `train.csv`, `validation.csv`, `feature_lists.json`, and the frozen model; no Phase 1–6 file modified. |
| C10 | No synthetic data | No synthetic dataset is generated; outputs are limited to assignment, summary, checks, log, and documentation files. |
| C11 | Output containment | All generated outputs are under `phase7/` plus the single script `scripts/phase7_1_rule_based_segmentation.py`; no existing file is modified except this proposal. |
| C12 | Reproducibility | Seed 42 recorded; config SHA-256, script SHA-256, assignment SHA-256, environment versions, and rule table recorded; deterministic rerun produces identical assignments. |
| C13 | Formula/rule provenance | Every rule references an exact feature name; feature formulas are documented with code references; no target in rule derivation. |
| C14 | Row integrity | No deduplication; `group_hash` is not treated as a customer ID; all 20,989 train and 4,500 validation rows are retained and assigned. |
| C15 | Claim discipline | Documentation uses “segment”, “descriptor”, and “proxy”; no causal, PD, EAD, LGD, recovery, expected-loss, or real-bank claims; `LIMIT_BAL`/bill amounts are never called outstanding principal. |

---

## 8. Boundaries retained

- `data/processed/test.csv` is **not opened**; no Phase 5.2 test artefact is read.
- Frozen Phase 4 model is **not loaded, retrained, tuned, or modified**; only hashed.
- No synthetic data; no modification of train/validation or Phase 1–6 artefacts.
- No deduplication; `group_hash` is not treated as a customer ID.
- `LIMIT_BAL` and bill amounts are never called EAD or outstanding principal; no expected loss, LGD, or recovery metrics.
- Protected demographic attributes are excluded from rules.
- Default rates are post-assignment descriptive outcomes, not model performance or causal effects.

---

## 9. Exact files to create after approval

| Path | Type | Purpose |
|---|---|---|
| `scripts/phase7_1_rule_based_segmentation.py` | Script | Loads frozen rules; assigns train/validation; writes summaries, checks, log |
| `phase7/segment_rules.json` | Frozen config | Version `7.1.1`, precedence, thresholds, names, interpretations, allowed/forbidden inputs |
| `phase7/train_segment_assignments.csv` | Output | `ID`, `segment_id`, `segment_name` — 20,989 rows |
| `phase7/validation_segment_assignments.csv` | Output | Same schema — 4,500 rows |
| `phase7/segment_summary_train.csv` | Output | Per-segment counts, %, default rate, limit/utilisation/delay/payment/negative-bill stats |
| `phase7/segment_summary_validation.csv` | Output | Same, validation only |
| `phase7/segment_summary_combined.csv` | Output | Tidy `partition` + segment metrics for train and validation |
| `phase7/phase7_1_checks.json` | Output | Automated checks C01–C15 (including C04b ordering test) |
| `phase7/phase7_1_run.log` | Output | Environment, hashes, rule table, raw/final counts, warnings, check results |
| `phase7/PHASE_7_1_RULE_BASED_SEGMENTATION.md` | Documentation | Rules, formulas, rationale, results, assumptions, limitations, reproducibility |

**Deliverable count: exactly 10 files** — 1 script under `scripts/` + 9 files under `phase7/` (the ten rows above). No additional files will be created. No existing file is modified except this proposal. `docs/PHASE_7_PORTFOLIO_AUDIT.md` is untouched.

---

## 10. Approval requested

### 10.1 Resolved decision — payment-ratio construct

S3 uses `avg_payment_to_bill_ratio`, the **unweighted average of six monthly payment-to-bill ratios**, not `total_payment_amount / total_bill_amount`. The two are correlated inside the S3 population (Spearman 0.985) but are different constructs and classify 3,164 versus 3,201 rows (overlap 3,159; 5 selected only by average; 42 only by total). **This proposal retains the existing unweighted average-monthly feature; this decision is final for this proposal.** A future proposal that intends “share of total billed amount repaid” must redefine the rule with the total ratio and re-freeze the rules; it is not part of this implementation.

Please approve this Revised 3 proposal: the exact Stage A rules and precedence, the explicit S3 negative-bill condition, the 0.80 descriptive utilisation cut (with the training-only comparison table in §4.3), the S4/S6 names, the Stage A/Stage B separation with assignment-before-target ordering, the small-segment warning bands, the ten-file list (1 script + 9 phase7 files), and the automated checks. After explicit approval I will create exactly the ten files above, run the script, and report the train/validation segment summaries and all check results.

**No implementation, data outputs, or commits/pushes will occur until you approve this revised proposal.**

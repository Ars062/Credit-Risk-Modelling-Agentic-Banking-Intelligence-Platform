# Phase 7.1 — Rule-Based Credit Risk Segmentation

**Status:** implemented; read-only on source data; test partition not accessed; frozen model not loaded.

**Dataset:** UCI Taiwan credit-card (historical public research data, 2005, NT$). Not synthetic, not UAE bank data.

## 1. Scope and boundaries

- Stage A uses only: `max_repayment_delay, avg_credit_utilisation, avg_payment_to_bill_ratio, n_negative_bill_months, LIMIT_BAL`.
- `ID` is traceability only; `group_hash` is never used; `TARGET` is joined only in Stage B, after both assignment files are frozen.
- No synthetic data; no test data; no frozen-model load/retrain; no Phase 1–6 modification.
- This is descriptive segmentation using segment descriptors, not a regulatory scorecard or probability of default model.

## 2. Verified formulas

| Feature | Formula (verified against `scripts/preprocess.py`) |
|---|---|
| `max_repayment_delay` | `max_i max(0, PAY_i)`, i ∈ {PAY_0, PAY_2…PAY_6}; `PAY_1` absent (lines 93-95, 167-172) |
| `avg_credit_utilisation` | `mean_i(BILL_AMT_i / LIMIT_BAL)`, six months (lines 181-186) |
| `avg_payment_to_bill_ratio` | `mean_i(PAY_AMT_i / BILL_AMT_i)`; if `BILL_AMT_i == 0` then 0; nan/inf → 0 (lines 188-202) |
| `n_negative_bill_months` | `sum_i 1[BILL_AMT_i < 0]` (lines 210-218) |
| `LIMIT_BAL` | raw UCI feature |

`avg_payment_to_bill_ratio` is the unweighted mean of six monthly ratios, **not** total payments / total bills.

## 3. Frozen rules and precedence

Rules are applied in order; first match wins; S6 is the exhaustive fallback.

| Order | ID | Segment | Rule | Raw train (n, %) | Final train (n, %) |
|---:|---|---|---|---:|---:|
| 1 | S1 | Severe delinquency | `max_repayment_delay >= 2` | 5835 (27.80%) | 5835 (27.80%) |
| 2 | S2 | Moderate delinquency | `max_repayment_delay == 1` | 1177 (5.61%) | 1177 (5.61%) |
| 3 | S3 | High utilisation, weak payment | `avg_credit_utilisation >= 0.80 AND avg_payment_to_bill_ratio < 0.10 AND n_negative_bill_months == 0` | 3164 (15.07%) | 1603 (7.64%) |
| 4 | S4 | Lower credit-limit segment | `LIMIT_BAL <= 50000` | 5334 (25.41%) | 2225 (10.60%) |
| 5 | S5 | Low utilisation | `avg_credit_utilisation <= 0.30` | 10722 (51.08%) | 6937 (33.05%) |
| 6 | S6 | Other behavioural profiles | fallback | 20989 (100% pool) | 3212 (15.30%) |

## 4. Utilisation threshold comparison (training only)

Rows with `avg_credit_utilisation >= cut`, before other rules or precedence. No target used.

| cut | eligible_n | eligible_pct |
|---|---|---|
| 0.7 | 5024.0 | 23.9363 |
| 0.75 | 4287.0 | 20.425 |
| 0.8 | 3503.0 | 16.6897 |
| 0.85 | 2699.0 | 12.8591 |
| 0.886 | 2106.0 | 10.0338 |

The retained cut is **0.80**, a descriptive segmentation heuristic — not a regulatory, validated, or supervisory threshold, and not a probability cut-off.

## 5. S3 negative-bill resolution

The revised S3 explicitly requires `n_negative_bill_months == 0`. In train, original and revised S3 raw counts are identical (3164); final count 1603. Every S3 row has zero negative-bill months and no negative average monthly ratio. This removes the negative-bill artefact rather than relying on the data-dependent `ratio >= 0` coincidence.

## 6. Stage A / Stage B separation

Stage A: assignment using only the five inputs; both assignment CSVs written, flushed, SHA-256 hashed, and a freeze marker recorded in the run log **before** Stage B. Stage B: `TARGET` joined by `ID` only after the freeze marker; descriptive summaries only. `assign_segments` has no target argument.

## 7. Results — train

| segment_id | segment_name | raw_match_n | raw_match_pct | final_n | final_pct | size_band | default_count | default_rate_pct | limit_median | avg_utilisation_mean | avg_repayment_delay_mean | avg_payment_to_bill_ratio_mean | pct_negative_bill_months |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | Severe delinquency | 5835 | 27.8003 | 5835 | 27.8003 | OK | 2717 | 46.5638 | 80000.0 | 0.515675 | 0.9718 | -0.024887 | 3.2734 |
| S2 | Moderate delinquency | 1177 | 5.6077 | 1177 | 5.6077 | OK | 288 | 24.469 | 180000.0 | 0.034659 | 0.169 | -13.861873 | 24.2991 |
| S3 | High utilisation, weak payment (no negative-bill months) | 3164 | 15.0746 | 1603 | 7.6373 | OK | 218 | 13.5995 | 90000.0 | 0.927465 | 0.0 | 0.046099 | 0.0 |
| S4 | Lower credit-limit segment | 5334 | 25.4133 | 2225 | 10.6008 | OK | 368 | 16.5393 | 50000.0 | 0.441779 | 0.0 | -0.646155 | 6.1573 |
| S5 | Low utilisation | 10722 | 51.0839 | 6937 | 33.0506 | OK | 747 | 10.7683 | 230000.0 | 0.068745 | 0.0 | -1.415914 | 9.9611 |
| S6 | Other behavioural profiles | 20989 | 100.0 | 3212 | 15.3033 | OK | 304 | 9.4645 | 160000.0 | 0.560432 | 0.0 | 0.428898 | 1.868 |

## 8. Results — validation

| segment_id | segment_name | raw_match_n | raw_match_pct | final_n | final_pct | size_band | default_count | default_rate_pct | limit_median | avg_utilisation_mean | avg_repayment_delay_mean | avg_payment_to_bill_ratio_mean | pct_negative_bill_months |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | Severe delinquency | 1309 | 29.0889 | 1309 | 29.0889 | OK | 587 | 44.8434 | 80000.0 | 0.530721 | 0.9665 | 1.497184 | 3.5905 |
| S2 | Moderate delinquency | 258 | 5.7333 | 258 | 5.7333 | OK | 67 | 25.969 | 200000.0 | 0.032964 | 0.1712 | -6.29669 | 25.1938 |
| S3 | High utilisation, weak payment (no negative-bill months) | 708 | 15.7333 | 342 | 7.6 | OK | 54 | 15.7895 | 100000.0 | 0.929243 | 0.0 | 0.04588 | 0.0 |
| S4 | Lower credit-limit segment | 1186 | 26.3556 | 497 | 11.0444 | OK | 74 | 14.8893 | 50000.0 | 0.41948 | 0.0 | 0.76428 | 4.6278 |
| S5 | Low utilisation | 2244 | 49.8667 | 1404 | 31.2 | OK | 159 | 11.3248 | 210000.0 | 0.068847 | 0.0 | -22.026346 | 8.6182 |
| S6 | Other behavioural profiles | 4500 | 100.0 | 690 | 15.3333 | OK | 55 | 7.971 | 160000.0 | 0.559185 | 0.0 | 0.464198 | 2.1739 |

## 9. Small-segment warnings

Bands: CRITICAL <1%; SMALL 1% to <5%; OK >=5%. No automatic merge or rule change.

None.

## 10. Assumptions and limitations

- Historical Taiwan credit-card snapshot (2005); single row per client profile; no time series, vintage, roll-rate, account, loan, transaction, product, or portfolio data.
- `LIMIT_BAL` and bill amounts are only credit-limit/bill proxies; not EAD, outstanding principal, LGD, recovery, or expected loss.
- `group_hash` is a feature-profile fingerprint, not a customer ID; duplicate profiles are retained.
- Small/undocumented categories and rare repayment codes can make segment estimates unstable.
- Default rates are post-assignment descriptive outcomes, not model performance, PD, or causal effects.
- Validation is descriptive only; it is not used to redesign rules.

## 11. Reproducibility

- Seed `42`; deterministic assignment checked in memory.
- Train rows: 20989; validation rows: 4500.
- Source hashes (MD5): train `3afc4ca2f92380edc3c67bc7bcb9bcc0`, validation `95546464692ed8a52ef7e0020e2db24d`, feature_lists `83529c2595ad34b08a5c5530b00a17fa`, frozen model `4c856f3a339398b66219f2afc007fab7`.
- Config SHA-256: `bb6caab8a3f61331458210631ddc5ff4e09f7abecde91bc2e4e79ad4fc17061d`.
- Train assignment SHA-256: `ba77e8d456caa4f0bf99042d07d3200e777ad4101380e2f8be193ac52d6cfab3`; validation assignment SHA-256: `07b9e5b83da459bd22fd9b62328f8699fc9c1361bb8ddcec71dd4bb6abb950ef`.
- Script SHA-256: `71f706cc8c67a1583244a6eeab85b56681c325dc9035c8de44095f17dbbaf120`.
- Frozen model was hashed, not loaded; test partition was not accessed.

## 12. Automated checks

| id | check | status |
|---|---|---|
| C01 | Complete assignment | PASS |
| C02 | Rule/config consistency | PASS |
| C03 | Forbidden rule inputs | PASS |
| C04 | Target isolation | PASS |
| C04b | Assignment-before-target ordering | PASS |
| C05 | S3 negative-bill exclusion | PASS |
| C06 | Segment counts and warnings | PASS |
| C07 | Test isolation | PASS |
| C08 | Frozen model not loaded | PASS |
| C09 | Frozen artefacts unchanged | PASS |
| C10 | No synthetic data | PASS |
| C11 | Output containment | PASS |
| C12 | Reproducibility | PASS |
| C13 | Formula/rule provenance | PASS |
| C14 | Row integrity | PASS |
| C15 | Claim discipline | PASS |

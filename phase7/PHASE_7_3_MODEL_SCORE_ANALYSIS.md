# Phase 7.3 — Validation Model-Score Analysis by Segment

**Status:** COMPLETE — descriptive analysis of existing validation scores.
**Score source:** `reports/phase6_shap_sample_metadata.csv` (Phase 6 validation probabilities).
**Model:** frozen `hist_gb_unweighted`; not loaded, retrained, tuned, or recalibrated.
**Test partition:** not accessed.

## 1. Scope and threshold

This descriptive proxy analysis uses the Phase 6 metadata, which provides predicted probabilities for the 4,500 validation rows. The scores are joined to the frozen Phase 7.1 validation segment assignments by `ID`; target and `group_hash` agreement are checked. The frozen Phase 5 review threshold `0.29` is shown only as a descriptive review flag. It is not tuned here and is not an approve/reject decision rule.

No formal existing risk bands were found in project documentation. The decile and fixed-band tables are **descriptive analysis bands**, not regulatory risk grades.

## 2. Overall validation score summary

| metric | value |
|---|---|
| n | 4500 |
| positive_n | 996 |
| negative_n | 3504 |
| prevalence_pct | 22.1333 |
| prob_min | 0.0181 |
| prob_mean | 0.2255 |
| prob_median | 0.1525 |
| prob_max | 0.8080 |
| brier | 0.1358 |
| log_loss | 0.4309 |
| flagged_n | 1019 |
| flagged_pct | 22.6444 |
| flagged_default_n | 551 |
| flagged_default_rate_pct | 54.0726 |
| unflagged_default_n | 445 |
| unflagged_default_rate_pct | 12.7837 |
| default_capture_pct | 55.3213 |

## 3. Segment score summary

| segment_id | n | share_pct | mean_prob | median_prob | flag_n | flag_rate_pct | default_n | default_rate_pct | flag_precision_pct | flag_recall_pct | brier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | 1309 | 29.0889 | 0.4546 | 0.4426 | 890 | 67.9908 | 587 | 44.8434 | 56.1798 | 85.1789 | 0.2087 |
| S2 | 258 | 5.7333 | 0.2468 | 0.2485 | 91 | 35.2713 | 67 | 25.9690 | 41.7582 | 56.7164 | 0.1734 |
| S3 | 342 | 7.6000 | 0.1378 | 0.1335 | 1 | 0.2924 | 54 | 15.7895 | 0 | 0 | 0.1318 |
| S4 | 497 | 11.0444 | 0.1610 | 0.1567 | 14 | 2.8169 | 74 | 14.8893 | 7.1429 | 1.3514 | 0.1249 |
| S5 | 1404 | 31.2000 | 0.1159 | 0.1000 | 21 | 1.4957 | 159 | 11.3248 | 52.3810 | 6.9182 | 0.0964 |
| S6 | 690 | 15.3333 | 0.0956 | 0.0855 | 2 | 0.2899 | 55 | 7.9710 | 50 | 1.8182 | 0.0733 |

## 4. Equal-frequency score deciles

| decile | n | min_prob | max_prob | mean_prob | default_count | default_rate_pct | flag_count | flag_rate_pct |
|---|---|---|---|---|---|---|---|---|
| 1 | 450 | 0.0181 | 0.0588 | 0.0469 | 14 | 3.1111 | 0 | 0 |
| 2 | 450 | 0.0588 | 0.0828 | 0.0711 | 34 | 7.5556 | 0 | 0 |
| 3 | 450 | 0.0828 | 0.1054 | 0.0937 | 37 | 8.2222 | 0 | 0 |
| 4 | 450 | 0.1054 | 0.1272 | 0.1161 | 62 | 13.7778 | 0 | 0 |
| 5 | 450 | 0.1275 | 0.1525 | 0.1393 | 64 | 14.2222 | 0 | 0 |
| 6 | 450 | 0.1525 | 0.1848 | 0.1686 | 77 | 17.1111 | 0 | 0 |
| 7 | 450 | 0.1849 | 0.2406 | 0.2101 | 78 | 17.3333 | 0 | 0 |
| 8 | 450 | 0.2411 | 0.3241 | 0.2751 | 116 | 25.7778 | 119 | 26.4444 |
| 9 | 450 | 0.3245 | 0.6022 | 0.4432 | 206 | 45.7778 | 450 | 100 |
| 10 | 450 | 0.6023 | 0.8080 | 0.6907 | 308 | 68.4444 | 450 | 100 |

## 5. Fixed descriptive score bands

| score_band | n | share_pct | mean_prob | default_count | default_rate_pct | flag_count | flag_rate_pct |
|---|---|---|---|---|---|---|---|
| 0.0-<0.1 | 1253 | 27.8444 | 0.0681 | 78 | 6.2251 | 0 | 0 |
| 0.1-<0.2 | 1605 | 35.6667 | 0.1439 | 230 | 14.3302 | 0 | 0 |
| 0.2-<0.3 | 656 | 14.5778 | 0.2459 | 147 | 22.4085 | 33 | 5.0305 |
| 0.3-<0.4 | 260 | 5.7778 | 0.3414 | 102 | 39.2308 | 260 | 100 |
| 0.4-<0.5 | 138 | 3.0667 | 0.4480 | 62 | 44.9275 | 138 | 100 |
| 0.5-<0.6 | 136 | 3.0222 | 0.5471 | 69 | 50.7353 | 136 | 100 |
| 0.6-<0.7 | 273 | 6.0667 | 0.6549 | 178 | 65.2015 | 273 | 100 |
| 0.7-<0.8 | 177 | 3.9333 | 0.7437 | 128 | 72.3164 | 177 | 100 |
| 0.8-<0.9 | 2 | 0.0444 | 0.8043 | 2 | 100 | 2 | 100 |
| 0.9-1.0 | 0 | 0 |  | 0 |  | 0 |  |

## 6. Interpretation limits

- Validation scores were produced by a model whose threshold was selected on the same validation sample; score-band default rates are mildly optimistic and descriptive only.
- No training-partition scores are available.
- No test scores or test labels were read.
- Default rates are observed outcomes, not causal effects or probability-of-default calibration guarantees.
- Segment labels are analysis descriptors, not authoritative bank risk grades.

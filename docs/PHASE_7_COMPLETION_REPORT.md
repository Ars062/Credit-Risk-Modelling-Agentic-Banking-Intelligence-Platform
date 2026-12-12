# Phase 7 Completion Report — UCI Credit-Card Proxy Portfolio Analytics

**Date:** 2026-12-09
**Status:** PASS
**Phase:** 7.1–7.4
**Data:** UCI Taiwan credit-card snapshot (2005, NT$); real public research data.
**Test partition:** not accessed. **Frozen model:** not loaded, retrained, tuned, or recalibrated.

## Executive summary

Phase 7 completed a UCI-only descriptive segmentation and portfolio-profile exercise. Six interpretable segment descriptors were defined and frozen on the training partition, applied unchanged to validation, profiled, and cross-tabulated against existing validation model scores from Phase 6. The frozen Phase 5 threshold `0.29` is reported only as a descriptive review flag; it was not tuned or used for decisions.

Key descriptive results:
- S1 (severe delinquency) is the highest-risk segment by observed default rate: 46.56% in train and 44.84% in validation. It contains 27.80% of train rows and 29.09% of validation rows.
- S2 (moderate delinquency) has 24.47% train and 25.97% validation observed default rates; it is the smallest segment at 5.61% train and 5.73% validation, above the 5% warning band.
- S3 (high utilisation, weak payment, no negative-bill months) has median utilisation above 0.90, zero negative-bill months by construction, and 13.60% train / 15.79% validation observed default rates.
- S4 (lower credit-limit segment) has a 50,000 train median credit limit and 16.54% train / 14.89% validation observed default rates.
- S5 (low utilisation) is the largest segment (33.05% train, 31.20% validation) with 10.77% train / 11.32% validation observed default rates.
- S6 (other behavioural profiles) is the lowest-default segment: 9.46% train and 7.97% validation.
- Validation score flagging at 0.29 marks 1,019 of 4,500 rows (22.64%); observed default rate is 54.07% among flagged rows and 12.78% among unflagged rows. The flag captures 55.32% of all validation observed defaults. This is descriptive, with validation-selection bias acknowledged.
- In validation, the highest equal-frequency score decile has a 68.44% observed default rate versus 3.11% in the lowest decile. No formal risk bands existed; the decile and fixed-band tables are descriptive analysis bands only.

No synthetic banking operations data were created or used. No accounts, loans, transactions, products, exposure-at-default, loss-given-default, probability-of-default estimates, recoveries, or expected-loss fields exist in this project. The output is a proxy descriptor analysis, not a bank portfolio system.

## 1. Scope and boundaries

- Stage A rule assignment uses only `max_repayment_delay`, `avg_credit_utilisation`, `avg_payment_to_bill_ratio`, `n_negative_bill_months`, and `LIMIT_BAL`.
- `ID` is traceability only; `group_hash` is never used; `TARGET` is joined only in Stage B after both assignment files are frozen.
- Rules, thresholds, and segment labels were frozen before validation application. Validation was descriptive only.
- No Phase 1–6 artefact was modified; the test partition and Phase 5.2 test artefacts were not read.
- No model fitting, tuning, recalibration, or threshold optimisation occurred in Phase 7.
- Segment labels are analysis descriptors, not authoritative bank risk grades. Amount fields are credit-card proxies, not exposure or loss measures.

## 2. Frozen rules and observed outcomes

Rules are applied in order; first match wins; S6 is the exhaustive fallback.

| order | segment_id | segment_name | rule | train_n | train_pct | train_default_pct | val_n | val_pct | val_default_pct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | S1 | Severe delinquency | max_repayment_delay >= 2 | 5835 | 27.80 | 46.56 | 1309 | 29.09 | 44.84 |
| 2 | S2 | Moderate delinquency | max_repayment_delay == 1 | 1177 | 5.61 | 24.47 | 258 | 5.73 | 25.97 |
| 3 | S3 | High utilisation, weak payment (no negative-bill months) | avg_credit_utilisation >= 0.80 AND avg_payment_to_bill_ratio < 0.10 AND n_negative_bill_months == 0 | 1603 | 7.64 | 13.60 | 342 | 7.60 | 15.79 |
| 4 | S4 | Lower credit-limit segment | LIMIT_BAL <= 50000 | 2225 | 10.60 | 16.54 | 497 | 11.04 | 14.89 |
| 5 | S5 | Low utilisation | avg_credit_utilisation <= 0.30 | 6937 | 33.05 | 10.77 | 1404 | 31.20 | 11.32 |
| 6 | S6 | Other behavioural profiles | fallback (remaining rows) | 3212 | 15.30 | 9.46 | 690 | 15.33 | 7.97 |

## 3. Phase 7.2 — segment profiling

The profile uses financial and behavioural fields. `LIMIT_BAL` and bill/payment amounts are credit-card proxies, not exposure-at-default, outstanding principal, loss-given-default, or expected loss.

| partition | segment_id | n | share_pct | default_rate_pct | limit_median | utilisation_median | max_delay_median | negative_bill_pct |
|---|---|---|---|---|---|---|---|---|
| train | S1 | 5835 | 27.80 | 46.56 | 80,000 | 0.550 | 2.00 | 3.27 |
| train | S2 | 1177 | 5.61 | 24.47 | 180,000 | 0.002 | 1.00 | 24.30 |
| train | S3 | 1603 | 7.64 | 13.60 | 90,000 | 0.908 | 0.00 | 0.00 |
| train | S4 | 2225 | 10.60 | 16.54 | 50,000 | 0.468 | 0.00 | 6.16 |
| train | S5 | 6937 | 33.05 | 10.77 | 230,000 | 0.033 | 0.00 | 9.96 |
| train | S6 | 3212 | 15.30 | 9.46 | 160,000 | 0.559 | 0.00 | 1.87 |
| validation | S1 | 1309 | 29.09 | 44.84 | 80,000 | 0.573 | 2.00 | 3.59 |
| validation | S2 | 258 | 5.73 | 25.97 | 200,000 | 0.002 | 1.00 | 25.19 |
| validation | S3 | 342 | 7.60 | 15.79 | 100,000 | 0.911 | 0.00 | 0.00 |
| validation | S4 | 497 | 11.04 | 14.89 | 50,000 | 0.419 | 0.00 | 4.63 |
| validation | S5 | 1404 | 31.20 | 11.32 | 210,000 | 0.033 | 0.00 | 8.62 |
| validation | S6 | 690 | 15.33 | 7.97 | 160,000 | 0.562 | 0.00 | 2.17 |

Figures:
- `phase7/phase7_2_segment_overview.png` — shares, observed default rates, median credit limit, and median utilisation.
- `phase7/phase7_2_pay0_heatmap.png` — latest repayment-status mix by segment.

## 4. Phase 7.3 — validation model-score analysis

Score source: `reports/phase6_shap_sample_metadata.csv` (4,500 validation rows, MD5 `3191387b50a6a7bc29b4254a3f03a44d`). Scores were joined by `ID`; target and `group_hash` agreement were verified 1:1.

| metric | value |
|---|---|
| Validation rows | 4500 |
| Observed defaults | 996 |
| Observed default rate (%) | 22.1333 |
| Mean predicted probability | 0.2255 |
| Median predicted probability | 0.1525 |
| Brier score | 0.1358 |
| Log loss | 0.4309 |
| Flagged at 0.29 (n) | 1019 |
| Flagged at 0.29 (%) | 22.6444 |
| Observed default rate among flagged (%) | 54.0726 |
| Observed default rate among unflagged (%) | 12.7837 |
| Default capture among flagged (%) | 55.3213 |

### 4.1 By segment

| segment_id | n | share_pct | mean_prob | median_prob | flag_rate_pct | default_rate_pct | flag_precision_pct | flag_recall_pct | brier |
|---|---|---|---|---|---|---|---|---|---|
| S1 | 1309 | 29.09 | 0.4546 | 0.4426 | 67.99 | 44.84 | 56.18 | 85.18 | 0.2087 |
| S2 | 258 | 5.73 | 0.2468 | 0.2485 | 35.27 | 25.97 | 41.76 | 56.72 | 0.1734 |
| S3 | 342 | 7.60 | 0.1378 | 0.1335 | 0.29 | 15.79 | 0.00 | 0.00 | 0.1318 |
| S4 | 497 | 11.04 | 0.1610 | 0.1567 | 2.82 | 14.89 | 7.14 | 1.35 | 0.1249 |
| S5 | 1404 | 31.20 | 0.1159 | 0.1000 | 1.50 | 11.32 | 52.38 | 6.92 | 0.0964 |
| S6 | 690 | 15.33 | 0.0956 | 0.0855 | 0.29 | 7.97 | 50.00 | 1.82 | 0.0733 |

### 4.2 Equal-frequency score deciles

| decile | n | min_prob | max_prob | mean_prob | default_rate_pct | flag_count | flag_rate_pct |
|---|---|---|---|---|---|---|---|
| 1 | 450 | 0.0181 | 0.0588 | 0.0469 | 3.11 | 0 | 0.00 |
| 2 | 450 | 0.0588 | 0.0828 | 0.0711 | 7.56 | 0 | 0.00 |
| 3 | 450 | 0.0828 | 0.1054 | 0.0937 | 8.22 | 0 | 0.00 |
| 4 | 450 | 0.1054 | 0.1272 | 0.1161 | 13.78 | 0 | 0.00 |
| 5 | 450 | 0.1275 | 0.1525 | 0.1393 | 14.22 | 0 | 0.00 |
| 6 | 450 | 0.1525 | 0.1848 | 0.1686 | 17.11 | 0 | 0.00 |
| 7 | 450 | 0.1849 | 0.2406 | 0.2101 | 17.33 | 0 | 0.00 |
| 8 | 450 | 0.2411 | 0.3241 | 0.2751 | 25.78 | 119 | 26.44 |
| 9 | 450 | 0.3245 | 0.6022 | 0.4432 | 45.78 | 450 | 100.00 |
| 10 | 450 | 0.6023 | 0.8080 | 0.6907 | 68.44 | 450 | 100.00 |

### 4.3 Fixed descriptive score bands

| score_band | n | share_pct | mean_prob | default_rate_pct | flag_count | flag_rate_pct |
|---|---|---|---|---|---|---|
| 0.0-<0.1 | 1253 | 27.84 | 0.0681 | 6.23 | 0 | 0.00 |
| 0.1-<0.2 | 1605 | 35.67 | 0.1439 | 14.33 | 0 | 0.00 |
| 0.2-<0.3 | 656 | 14.58 | 0.2459 | 22.41 | 33 | 5.03 |
| 0.3-<0.4 | 260 | 5.78 | 0.3414 | 39.23 | 260 | 100.00 |
| 0.4-<0.5 | 138 | 3.07 | 0.4480 | 44.93 | 138 | 100.00 |
| 0.5-<0.6 | 136 | 3.02 | 0.5471 | 50.74 | 136 | 100.00 |
| 0.6-<0.7 | 273 | 6.07 | 0.6549 | 65.20 | 273 | 100.00 |
| 0.7-<0.8 | 177 | 3.93 | 0.7437 | 72.32 | 177 | 100.00 |
| 0.8-<0.9 | 2 | 0.04 | 0.8043 | 100.00 | 2 | 100.00 |
| 0.9-1.0 | 0 | 0.00 |  |  | 0 |  |

### 4.4 Existing risk bands

No formal existing risk bands were found in project documentation. The frozen Phase 5 threshold `0.29` is the only existing score flag; it was selected on this validation sample and is therefore not an unbiased decision threshold. Decile and fixed-band tables are descriptive analysis bands, not regulatory risk grades.

## 5. Audit checks

| id | check | status |
|---|---|---|
| A01 | Phase 7.1 checks | PASS |
| A02 | Assignment integrity | PASS |
| A03 | Phase 7.2 profiling outputs | PASS |
| A04 | Score provenance and alignment | PASS |
| A05 | Frozen model not loaded or changed | PASS |
| A06 | Phase 1-6 key artefacts unchanged | PASS |
| A07 | Test isolation | PASS |
| A08 | No synthetic data | PASS |
| A09 | Threshold discipline | PASS |
| A10 | Output containment | PASS |
| A11 | Reproducibility | PASS |
| A13 | Required deliverables | PASS |
| A12 | Claim discipline | PASS |

## 6. Reproducibility and integrity hashes

- Phase 7.1 assignment SHA-256: train `ba77e8d456caa4f0bf99042d07d3200e777ad4101380e2f8be193ac52d6cfab3`, validation `07b9e5b83da459bd22fd9b62328f8699fc9c1361bb8ddcec71dd4bb6abb950ef`.
- Phase 7.1 config SHA-256: `bb6caab8a3f61331458210631ddc5ff4e09f7abecde91bc2e4e79ad4fc17061d`.
- Score metadata SHA-256: `f9f24a21251ee241b255df1c66aed956b8ca318de976779a6ee57c2cb09e9689`.
- Frozen model SHA-256: `1ad74711d7caf192521ed2c48fef1cc6b42c0d17a79ef8c546deb27a71ccd1f6`.
- Train SHA-256: `fd8151d81f5c37389fe150df1852453ab4ad57f104ffa6cca69f0854a9d5f87d`.
- Validation SHA-256: `0b91e50ee1c6647148677084bfa05b82f612839f2d4a0644b7fd2518bbe1ff63`.
- Feature contract SHA-256: `5e972e0026a676bbec0024d93d58539ef9647479f3b7c390669006e4c63f9828`.
- Test partition SHA-256 reference only: `8de8df3e15a5298acb634ac0975e7e1748495917cde1935a4857cc46b03e8ed3`; the file was not opened.
- Phase 7.4 audit record: `phase7/phase7_4_final_audit.json`.

## 7. Limitations

- Single cross-sectional Taiwan credit-card snapshot; no customer history, dates, vintage, roll-rate, account, loan, transaction, product, or balance-history data.
- No true portfolio exposure data; `LIMIT_BAL`, `BILL_AMT*`, and payment amounts are proxies, not exposure-at-default, loss-given-default, recoveries, or expected loss.
- `ID` is a row identifier, not a persistent customer key. `group_hash` is a feature-profile fingerprint, not a customer key; duplicate profiles are retained.
- Validation score-band results carry validation-selection bias because threshold `0.29` was selected on validation. They are descriptive, not unbiased model evaluation.
- No training-partition scores exist for this analysis.
- Observed default rates are post-assignment outcomes, not causal effects, probability-of-default calibration guarantees, or fairness assessments.
- No synthetic operations data were generated. A true bank portfolio analytics phase would require separately authorised data with schema, provenance, and governance.

## 8. Deliverable inventory

The SHA-256 values below are truncated for display; full hashes are in `phase7/phase7_4_final_audit.json`.

| path | bytes | sha16 |
|---|---|---|
| phase7/PHASE_7_1_IMPLEMENTATION_PROPOSAL.md | 29997 | 782d3cda20787aa5 |
| phase7/PHASE_7_1_RULE_BASED_SEGMENTATION.md | 8135 | bb6fbf0955dcd154 |
| phase7/PHASE_7_2_PORTFOLIO_PROFILING.md | 4087 | 8c97a57a90abaf28 |
| phase7/PHASE_7_3_MODEL_SCORE_ANALYSIS.md | 4375 | d926df614d05901b |
| phase7/phase7_1_checks.json | 15026 | 76553cbdce50f316 |
| phase7/phase7_1_run.log | 4092 | d67c8508d4210128 |
| phase7/phase7_2_numeric_profiles_train.csv | 10121 | 61fdf136a824d007 |
| phase7/phase7_2_numeric_profiles_validation.csv | 10417 | cafbd2a00597905a |
| phase7/phase7_2_pay0_distribution.csv | 6299 | 518144bb691bccae |
| phase7/phase7_2_pay0_heatmap.png | 266468 | 9c3206fa6a8586cd |
| phase7/phase7_2_run.log | 484 | f73bc14c32f9b69d |
| phase7/phase7_2_segment_overview.png | 298557 | 27e11af48c7282a6 |
| phase7/phase7_2_segment_profile_summary.csv | 1779 | da553bd08ad81581 |
| phase7/phase7_3_run.log | 884 | 1c108f098815357e |
| phase7/phase7_3_score_band_default_rate.png | 155592 | b63e70e8a6186eb4 |
| phase7/phase7_3_score_deciles.csv | 605 | 5ae49a943873b45d |
| phase7/phase7_3_score_distribution_by_segment.png | 130254 | 255d101b0a27fdb9 |
| phase7/phase7_3_score_fixed_bands.csv | 554 | f963a7a137eed730 |
| phase7/phase7_3_score_summary.json | 1904 | 758fe738f7e92ddc |
| phase7/phase7_3_segment_flag_crosstab.csv | 741 | f37f37f8a8f53c52 |
| phase7/phase7_3_segment_flag_default_rates.png | 115754 | 9af71d85008fb878 |
| phase7/phase7_3_segment_score_analysis.csv | 1097 | 484d7c9ef2e40751 |
| phase7/segment_rules.json | 3556 | bb6caab8a3f61331 |
| phase7/segment_summary_combined.csv | 2485 | 022fd96e6a99528e |
| phase7/segment_summary_train.csv | 1452 | 9da9cb4c46471759 |
| phase7/segment_summary_validation.csv | 1461 | ef39d54c683c080e |
| phase7/train_segment_assignments.csv | 669112 | ba77e8d456caa4f0 |
| phase7/validation_segment_assignments.csv | 143830 | 07b9e5b83da459bd |
| scripts/phase7_1_rule_based_segmentation.py | 36074 | 71f706cc8c67a158 |
| scripts/phase7_2_3_portfolio_profiling.py | 35581 | 09e0e2ceb68d3eb1 |
| scripts/phase7_4_final_audit.py | 31331 | a2997ee868206cc1 |

**Completion report:** `docs/PHASE_7_COMPLETION_REPORT.md` (this file).
**Final audit record:** `phase7/phase7_4_final_audit.json`.
**Run log:** `phase7/phase7_4_run.log`.

## 9. Conclusion

Phase 7 is complete for the approved UCI-only proxy scope. The six segment descriptors are reproducible, apply without change to validation, and produce coherent descriptive risk ordering: severe and moderate delinquency segments have the highest observed default rates and model-score flag rates, while low-utilisation and other behavioural segments have the lowest. No formal risk bands exist; the 0.29 score flag and score bands are descriptive review aids only. Phase 8 was not started, no test data were accessed, and the frozen model was not loaded.

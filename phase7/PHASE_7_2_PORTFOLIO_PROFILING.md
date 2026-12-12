# Phase 7.2 — UCI Credit-Card Proxy Portfolio Profiling

**Status:** COMPLETE — descriptive, read-only on Phase 1–6 artefacts.
**Data:** UCI Taiwan credit-card snapshot (2005, NT$). Not a bank operations portfolio; no synthetic data.
**Test partition:** not accessed. **Frozen model:** not loaded.

## 1. Purpose and boundaries

Phase 7.2 profiles the six rule-based segments defined and frozen in Phase 7.1. It uses the train and validation partitions only for descriptive statistics. It does not change segment rules, thresholds, model parameters, or preprocessing. Default rates are observed outcomes after assignment; they are not model performance, probability of default, or causal effects.

## 2. Segment profile summary

| partition | segment_id | segment_name | n | share_pct | default_count | default_rate_pct | limit_median | utilisation_median | max_delay_median | payment_ratio_median | negative_bill_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | S1 | Severe delinquency | 5835 | 27.8003 | 2717 | 46.5638 | 80000 | 0.5498 | 2 | 0.0542 | 3.2734 |
| train | S2 | Moderate delinquency | 1177 | 5.6077 | 288 | 24.4690 | 180000 | 0.0018 | 1 | 0 | 24.2991 |
| train | S3 | High utilisation, weak payment (no negative-bill months) | 1603 | 7.6373 | 218 | 13.5995 | 90000 | 0.9078 | 0 | 0.0411 | 0 |
| train | S4 | Lower credit-limit segment | 2225 | 10.6008 | 368 | 16.5393 | 50000 | 0.4677 | 0 | 0.0835 | 6.1573 |
| train | S5 | Low utilisation | 6937 | 33.0506 | 747 | 10.7683 | 230000 | 0.0327 | 0 | 0.6564 | 9.9611 |
| train | S6 | Other behavioural profiles | 3212 | 15.3033 | 304 | 9.4645 | 160000 | 0.5588 | 0 | 0.0445 | 1.8680 |
| validation | S1 | Severe delinquency | 1309 | 29.0889 | 587 | 44.8434 | 80000 | 0.5733 | 2 | 0.0524 | 3.5905 |
| validation | S2 | Moderate delinquency | 258 | 5.7333 | 67 | 25.9690 | 200000 | 0.0015 | 1 | 0 | 25.1938 |
| validation | S3 | High utilisation, weak payment (no negative-bill months) | 342 | 7.6000 | 54 | 15.7895 | 100000 | 0.9109 | 0 | 0.0411 | 0 |
| validation | S4 | Lower credit-limit segment | 497 | 11.0444 | 74 | 14.8893 | 50000 | 0.4195 | 0 | 0.1058 | 4.6278 |
| validation | S5 | Low utilisation | 1404 | 31.2000 | 159 | 11.3248 | 210000 | 0.0335 | 0 | 0.5718 | 8.6182 |
| validation | S6 | Other behavioural profiles | 690 | 15.3333 | 55 | 7.9710 | 160000 | 0.5624 | 0 | 0.0452 | 2.1739 |

- `LIMIT_BAL` and bill/payment amounts are credit-card proxies, not exposure-at-default, outstanding principal, loss-given-default, or expected loss.
- `avg_payment_to_bill_ratio` can be negative when a bill amount is negative; medians are used for robustness.
- No protected demographic attribute is used in the rules; profile tables focus on financial and behavioural fields.

## 3. Median profile by segment (train)

| segment_id | Average payment-to-bill ratio | Average utilisation | Credit limit | Maximum repayment delay | Negative-bill months |
|---|---|---|---|---|---|
| S1 | 0.0542 | 0.5498 | 80000 | 2 | 0 |
| S2 | 0 | 0.0018 | 180000 | 1 | 0 |
| S3 | 0.0411 | 0.9078 | 90000 | 0 | 0 |
| S4 | 0.0835 | 0.4677 | 50000 | 0 | 0 |
| S5 | 0.6564 | 0.0327 | 230000 | 0 | 0 |
| S6 | 0.0445 | 0.5588 | 160000 | 0 | 0 |

## 4. Latest repayment-status distribution

See `phase7_2_pay0_distribution.csv` and `phase7_2_pay0_heatmap.png`. These tables describe the observed `PAY_0` mix by segment; they do not create new risk grades.

## 5. Figures

- `phase7_2_segment_overview.png` — segment shares, observed default rates, median credit limit, and median utilisation.
- `phase7_2_pay0_heatmap.png` — `PAY_0` distribution within each segment.

## 6. Limitations

- Single cross-sectional snapshot; no time series, vintage, roll-rate, or account/transaction/product data.
- `ID` is a row identifier; `group_hash` is a feature-profile fingerprint, not a customer key.
- Duplicate feature profiles are retained; no deduplication is performed.
- Segment labels are analysis descriptors, not authoritative bank risk grades.
- Validation results are descriptive and were not used to redesign the rules.

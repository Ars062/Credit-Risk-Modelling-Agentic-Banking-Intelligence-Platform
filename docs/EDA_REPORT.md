# EDA Report — Phase 2

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System  
**Phase:** 2 — Data Preparation and Exploratory Data Analysis  
**Source:** `data/processed/train.csv` (20,989 rows, 70% stratified grouped train partition)  
**Detailed generated report:** `reports/eda/EDA_REPORT.md`  
**Statistics payload:** `reports/eda/eda_statistics.json`

---

## 1. Target distribution

| Class | Label | Count | Share |
|---|---|---|---|
| Non-default | 0 | 16,347 | 77.88% |
| Default | 1 | 4,642 | 22.12% |

- **Imbalance ratio (non-default : default): 3.52 : 1** — moderate imbalance, typical of retail
  credit portfolios. Accuracy alone will be misleading; precision/recall, F1, ROC-AUC and
  PR-AUC should be prioritised in Phase 3.

---

## 2. Numerical feature distributions

Key observations from the train partition (full table in `reports/eda/EDA_REPORT.md` §2):

- **`LIMIT_BAL`**: 10,000–1,000,000 NT$, median 140,000, mean 168,138. Right-skewed (118 upper
  outliers). No zeros or negatives.
- **`AGE`**: 21–75 years, median 34. Plausible banking range; 194 upper-fence outliers (older
  customers).
- **`BILL_AMT1…6`**: Means decline from 50,901 (Sep) to 38,718 (Apr). Negative values present
  every month (415–488 instances) — credit balances / overpayments, preserved as-is.
- **`PAY_AMT1…6`**: All ≥ 0. Many zero-payment months (3,675–4,977 per month) — dormant or
  non-paying customers.
- **Derived features**: `avg_credit_utilisation` mean 0.37; `n_delayed_months` mean 0.83;
  `max_repayment_delay` max 8 months.

All numerical features: 0 missing cells. Outliers are genuine high-value customers; no
clipping/deletion applied.

---

## 3. Categorical feature distributions

| Feature | Levels kept | Notes |
|---|---|---|
| `SEX` | 1 (male), 2 (female) | 39.7% / 60.3%; female default rate lower (20.9% vs 24.0%) |
| `EDUCATION` | 0, 1, 2, 3, 4, 5, 6 | Codes 0/5/6 undocumented (kept separate per approval); grad school lowest default (19.5%) |
| `MARRIAGE` | 0, 1, 2, 3 | Code 0 undocumented (kept separate); "others" (3) highest default (25.5%) |
| `PAY_0…PAY_6` | −2, −1, 0, 1…8 | Code 9 never observed; −2 and 0 undocumented (kept separate per approval) |

---

## 4. Default rate by repayment status (PAY_*)

Strong, monotonic relationship between delinquency and default (September 2005 example):

| PAY_0 | Customers | Default rate |
|---|---|---|
| −2 | 1,941 | 12.98% |
| −1 | 3,996 | 16.72% |
| 0 | 10,312 | 12.98% |
| 1 | 2,567 | 33.54% |
| 2 | 1,840 | 69.78% |
| 3 | 225 | 74.22% |
| 4+ | 108 | ~64–75% |

`PAY_0 = 2` (2 months delayed) already predicts ~70% default. This is the strongest raw signal
and is expected to dominate early models — legitimate (precedes outcome) but monitor for
over-reliance.

---

## 5. Default rate by credit limit (LIMIT_BAL)

Clear inverse relationship: lower credit limits → higher default rates.

| Limit band (NT$) | Customers | Default rate |
|---|---|---|
| 0–50k | 5,334 | 31.80% |
| 50k–100k | 3,404 | 25.41% |
| 100k–150k | 2,705 | 21.59% |
| 150k–200k | 2,759 | 17.94% |
| 200k–250k | 2,054 | 16.75% |
| 250k–300k | 1,507 | 15.46% |
| 300k–400k | 1,940 | 13.92% |
| 400k–500k | 1,135 | 12.25% |
| 500k+ | 151 | 10.60% |

---

## 6. Default rate by age groups

U-shaped / elevated at both young and older ends:

| Age group | Customers | Default rate |
|---|---|---|
| 18–24 | 2,665 | 26.79% |
| 25–29 | 5,003 | 20.05% |
| 30–34 | 4,062 | 19.72% |
| 35–39 | 3,496 | 21.40% |
| 40–44 | 2,471 | 22.18% |
| 45–49 | 1,694 | 24.50% |
| 50–59 | 1,404 | 25.57% |
| 60–69 | 184 | 27.72% |
| 70–79 | 10 | 30.00% |

Youngest (18–24) and oldest (60–79) groups show elevated default rates; middle groups cluster
near the overall 22.12%.

---

## 7. Bill and payment behaviour

| Metric | Sep | Aug | Jul | Jun | May | Apr |
|---|---|---|---|---|---|---|
| Mean bill (NT$) | 50,901 | 48,813 | 46,879 | 43,063 | 40,093 | 38,718 |
| Mean payment (NT$) | 5,658 | 6,090 | 5,251 | 4,877 | 4,797 | 5,188 |
| Zero-bill months | 1,403 | 1,744 | 2,014 | 2,210 | 2,458 | 2,824 |
| Zero-payment months | 3,675 | 3,795 | 4,165 | 4,464 | 4,704 | 4,977 |
| Negative-bill months | 415 | 488 | 462 | 487 | 455 | 468 |

Bills trend downward over the 6 months; payment counts of zero increase toward April (fewer
customers paying as time progresses, consistent with delinquency).

---

## 8. Correlations with target (top features)

| Feature | Correlation |
|---|---|
| `n_delayed_months` | +0.400 |
| `avg_repayment_delay` | +0.379 |
| `max_repayment_delay` | +0.373 |
| `avg_credit_utilisation` | +0.118 |
| `LIMIT_BAL` | −0.153 |
| `n_revolving_months` | −0.151 |
| `total_payment_amount` | −0.098 |
| `PAY_AMT1` | −0.070 |

Derived delay features correlate strongest with default — they summarise the repayment-status
signal. `LIMIT_BAL` and repayment behaviour show negative correlation (higher limit / more
repayment → lower default).

---

## 9. Negative bill values (credit balances / overpayments)

- Total negative bill instances (all 6 months): **2,775**
- Rows with ≥ 1 negative bill: **1,365 (6.50%)**
- Average credit utilisation: **0.37** (mean BILL/LIMIT_BAL)
- Default rate with ≥ 1 negative bill: **16.04%** (vs 22.54% with none)

Customers with credit balances (overpaid) default less often. Negative bills are preserved;
`negative_bill_1…6` indicators created for analysis.

---

## 10. Demographic group performance

| Dimension | Group | Default rate |
|---|---|---|
| Sex | 1 = male | 23.99% |
| Sex | 2 = female | 20.88% |
| Education | 1 = graduate school | 19.50% |
| Education | 2 = university | 23.52% |
| Education | 3 = high school | 25.30% |
| Education | 4 = others | 5.75% |
| Education | 0/5/6 = undocumented | 0.00% / 6.03% / 11.11% (small n) |
| Marriage | 1 = married | 23.30% |
| Marriage | 2 = single | 21.06% |
| Marriage | 3 = others | 25.45% |
| Marriage | 0 = undocumented | 9.38% (small n) |

Females and graduate-school customers default less; "others" marriage and high-school education
default more. Small-sample undocumented codes (0/5/6) show volatile rates — treat cautiously.

---

## 11. Outliers

Right-skewed monetary distributions produce many upper-fence outliers (e.g. BILL_AMT months
1,653–1,921 outliers each; PAY_AMT months 1,818–2,081 each). These are genuine high-value
customers, not data errors. **No clipping or deletion was applied.** Derived ratio features
(`avg_payment_to_bill_ratio`) show extreme outliers from near-zero bill denominators — handled
via safe-zero-denominator definition (ratio = 0 when bill = 0).

---

## 12. Key takeaways for Phase 3

1. **`PAY_*` repayment status** is the dominant signal — strongest single predictors of default.
2. **`LIMIT_BAL`** has a clear inverse relationship with default — useful feature.
3. **Derived delay features** (`n_delayed_months`, `avg_repayment_delay`, `max_repayment_delay`)
   summarise repayment risk effectively (correlations up to 0.40).
4. **Moderate class imbalance (3.52:1)** — use stratified evaluation, PR-AUC + recall.
5. **No data leakage in features** — all predictors precede the October 2005 outcome.
6. **21 mixed-target duplicate-profile groups** — inherent label noise; perfect separation
   impossible for these rows.

**Full detail:** `reports/eda/EDA_REPORT.md` (11 sections, 429 lines) and
`reports/eda/eda_statistics.json`.

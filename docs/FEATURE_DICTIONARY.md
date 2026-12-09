# Feature Dictionary — Phase 2

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System  
**Dataset:** UCI Default of Credit Card Clients (ID 350)  
**Source:** `data/raw/default of credit card clients.xls` → `data/processed/*.csv`  
**Currency:** New Taiwan Dollar (NT$)  
**Observation window:** April 2005 – September 2005 (features), October 2005 (outcome)

---

## 1. Metadata columns (excluded from model features)

| Column | Type | Role | Notes |
|---|---|---|---|
| `ID` | int64 | Metadata | Row sequence 1…30,000. **Dropped from model features** (identifier leakage risk). |
| `group_hash` | string | Metadata | SHA-256 (first 16 chars) of all feature columns excluding ID and target. Grouping identifier for stratified grouped splitting. **Never a model feature.** |
| `default payment next month` | int64 | Target | 1 = default on October 2005 payment, 0 = no default. Preserved as-is. |

---

## 2. Original features (preserved, unchanged)

### 2.1 Credit limit

| Column | Type | Unit | Range (train) | Meaning |
|---|---|---|---|---|
| `LIMIT_BAL` | Numerical | NT$ | 10,000 – 1,000,000 | Amount of granted credit (individual + family supplementary). |

### 2.2 Demographics

| Column | Type | Codes (all kept separate) | Range (train) | Meaning |
|---|---|---|---|---|
| `SEX` | Categorical | 1 = male, 2 = female | 1, 2 | Gender. |
| `EDUCATION` | Categorical | 1 = grad school, 2 = university, 3 = high school, 4 = others; **0, 5, 6 undocumented** | 0–6 | Education level. Undocumented codes kept separate (no invented mapping). |
| `MARRIAGE` | Categorical | 1 = married, 2 = single, 3 = others; **0 undocumented** | 0–3 | Marital status. Code 0 kept separate. |
| `AGE` | Numerical | years | 21 – 75 | Age in years. |

### 2.3 Repayment status (categorical, initial modelling representation)

Official scale: −1 = paid duly; 1 = 1 month delay; …; 9 = 9+ months delay.
**Undocumented codes preserved:** −2 and 0 (conventionally "no consumption" / "revolving credit"
but not defined in official docs). Code 9 never observed.

| Column | Month | Type | Observed codes (train) |
|---|---|---|---|
| `PAY_0` | September 2005 | Categorical | −2, −1, 0, 1, 2, 3, 4, 5, 6, 7, 8 |
| `PAY_2` | August 2005 | Categorical | −2, −1, 0, 1, 2, 3, 4, 5, 6, 7, 8 |
| `PAY_3` | July 2005 | Categorical | −2, −1, 0, 1, 2, 3, 4, 5, 6, 7, 8 |
| `PAY_4` | June 2005 | Categorical | −2, −1, 0, 1, 2, 3, 4, 5, 6, 7, 8 |
| `PAY_5` | May 2005 | Categorical | −2, −1, 0, 2, 3, 4, 5, 6, 7, 8 |
| `PAY_6` | April 2005 | Categorical | −2, −1, 0, 2, 3, 4, 5, 6, 7, 8 |

There is no `PAY_1` column — this is a known dataset naming quirk (indices offset by one relative
to BILL/PAY_AMT series).

### 2.4 Bill statement amounts

| Column | Month | Type | Range (train) | Notes |
|---|---|---|---|---|
| `BILL_AMT1` | September 2005 | Numerical | −165,580 – 964,511 | Negative = credit balance / overpayment (preserved). |
| `BILL_AMT2` | August 2005 | Numerical | −69,777 – 983,931 | Same. |
| `BILL_AMT3` | July 2005 | Numerical | −157,264 – 1,664,089 | Same. |
| `BILL_AMT4` | June 2005 | Numerical | −170,000 – 891,586 | Same. |
| `BILL_AMT5` | May 2005 | Numerical | −81,334 – 927,171 | Same. |
| `BILL_AMT6` | April 2005 | Numerical | −209,051 – 961,664 | Same. |

### 2.5 Previous payment amounts

| Column | Month | Type | Range (train) | Notes |
|---|---|---|---|---|
| `PAY_AMT1` | September 2005 | Numerical | 0 – 873,552 | Amount paid; non-negative. Zero = no payment. |
| `PAY_AMT2` | August 2005 | Numerical | 0 – 1,684,259 | Same. |
| `PAY_AMT3` | July 2005 | Numerical | 0 – 896,040 | Same. |
| `PAY_AMT4` | June 2005 | Numerical | 0 – 621,000 | Same. |
| `PAY_AMT5` | May 2005 | Numerical | 0 – 426,529 | Same. |
| `PAY_AMT6` | April 2005 | Numerical | 0 – 528,666 | Same. |

---

## 3. Derived features (28, deterministic)

All original features preserved alongside derived features. All denominators handled safely
(zeros → defined fallback, documented below).

### 3.1 Repayment-delay statistics

| Feature | Formula | Assumption |
|---|---|---|
| `avg_repayment_delay` | mean(max(0, PAY_0…PAY_6)) | Only positive PAY values count as delay months; −2/−1/0 = 0 delay |
| `max_repayment_delay` | max(max(0, PAY_0…PAY_6)) | Maximum months delayed in any single month |
| `n_delayed_months` | count(PAY_* > 0) | Number of months with any payment delay |
| `n_paid_duly_months` | count(PAY_* == −1) | Months paid duly per official definition |
| `n_revolving_months` | count(PAY_* == 0) | Months with revolving-credit code (undocumented, preserved) |

### 3.2 Bill / payment totals

| Feature | Formula | Assumption |
|---|---|---|
| `total_bill_amount` | sum(BILL_AMT1…6) | Six-month aggregate bill |
| `total_payment_amount` | sum(PAY_AMT1…6) | Six-month aggregate payment |

### 3.3 Credit utilisation

| Feature | Formula | Assumption |
|---|---|---|
| `avg_credit_utilisation` | mean(BILL_AMT_i / LIMIT_BAL) for i=1…6 | LIMIT_BAL ≥ 10,000 (verified), denominator never zero |

### 3.4 Payment-to-bill ratios

| Feature | Formula | Assumption |
|---|---|---|
| `pay_to_bill_ratio_i` (i=1…6) | PAY_AMT_i / BILL_AMT_i | If BILL_AMT_i == 0 → ratio defined as 0 (no bill to settle) |
| `avg_payment_to_bill_ratio` | mean(pay_to_bill_ratio_1…6) | Safe-zero denominators applied per-month |

### 3.5 Month-to-month bill changes

| Feature | Formula | Period |
|---|---|---|
| `bill_change_1_to_2` | BILL_AMT2 − BILL_AMT1 | Sep → Aug 2005 |
| `bill_change_2_to_3` | BILL_AMT3 − BILL_AMT2 | Aug → Jul 2005 |
| `bill_change_3_to_4` | BILL_AMT4 − BILL_AMT3 | Jul → Jun 2005 |
| `bill_change_4_to_5` | BILL_AMT5 − BILL_AMT4 | Jun → May 2005 |
| `bill_change_5_to_6` | BILL_AMT6 − BILL_AMT5 | May → Apr 2005 |

### 3.6 Negative-bill indicators

| Feature | Formula | Meaning |
|---|---|---|
| `negative_bill_i` (i=1…6) | 1 if BILL_AMT_i < 0 else 0 | Credit balance / overpayment that month |
| `n_negative_bill_months` | sum(negative_bill_1…6) | Count of months with a credit balance |
| `total_negative_bill_amount` | sum(min(BILL_AMT_i, 0)) | Aggregate negative balances (≤ 0) |

Negative bills are **preserved** (not clipped/deleted). They are economically meaningful:
a negative statement means the customer has a credit balance.

---

## 4. Feature lists (machine-readable)

`data/processed/feature_lists.json` contains:
- `numerical_columns` (42): raw numericals + derived numericals
- `categorical_columns` (9): `SEX`, `EDUCATION`, `MARRIAGE`, `PAY_0`, `PAY_2…PAY_6`
- `metadata_columns` (3): `ID`, `group_hash`, `default payment next month`
- `derived_columns` (28): all derived features above
- `raw_numerical_columns`, `raw_categorical_columns`
- `pay_status_columns`, `bill_columns`, `payment_columns`
- `month_labels`

**Encoding:** Categoricals → OneHotEncoder (fitted on train only). Numericals → StandardScaler
(fitted on train only). Encoded outputs: `data/processed/*_encoded.csv`.

---

## 5. Uncertainties (carried from Phase 1)

1. `EDUCATION` codes 0/5/6 and `MARRIAGE` code 0 have no official definition — kept as separate
   categories; default rates shown in EDA but based on small samples.
2. `PAY_*` codes −2 and 0 are not defined in the official documentation — preserved as separate
   categories.
3. No local codebook in the archive; definitions verified against UCI Repository page
   (retrieved 2026-12-08) and Yeh & Lien (2009).
4. Default threshold (days past due constituting "default") not stated in documentation.
5. 21 feature-profile groups have mixed targets (identical features, different default
   outcomes) — inherent label noise; retained as-is.

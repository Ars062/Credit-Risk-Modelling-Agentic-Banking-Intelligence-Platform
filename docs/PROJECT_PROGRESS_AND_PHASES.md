# PROJECT_PROGRESS_AND_PHASES.md

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System  
**Root:** `D:\credit-risk-agentic-banking`  
**Status:** Phases 1–2 complete; Phase 3 pending (next)  

---

## 1. Current status summary

| Phase | Name | Status | Deliverables present |
|---|---|---|---|
| 1 | Dataset acquisition and organisation | ✅ Completed | ZIP located & inspected; `.xls` extracted to `data/raw/`; format verified (legacy `.xls`); integrity hashes recorded; four Phase 1 docs created |
| 2 | Data preparation, cleaning, feature engineering, EDA and partition verification | ✅ Completed | `data/processed/train.csv`, `validation.csv`, `test.csv`; `*_encoded.csv`; fitted `OneHotEncoder` + `StandardScaler` (train-only); `feature_lists.json`; `partition_verification.json`; EDA report; feature dictionary; Phase 2 doc |
| 3 | Initial model comparison | ⬜ Next | Not started — transfer package prepared for GPU laptop |
| 4 | Hyperparameter tuning | ⬜ Future | Not started |
| 5 | Final model evaluation | ⬜ Future | Not started |
| 6 | SHAP explainability | ⬜ Future | Not started |
| 7 | Portfolio analytics and segmentation | ⬜ Future | Not started |
| 8 | Power BI dashboard and DAX metrics | ⬜ Future | Not started |
| 9 | Banking policy RAG | ⬜ Future | Not started |
| 10 | LangGraph agent and validated tools | ⬜ Future | Not started |
| 11 | FastAPI, PostgreSQL, security, audit logs and observability | ⬜ Future | Not started |
| 12 | Golden dataset evaluation and final application integration | ⬜ Future | Not started |

**Test set rule:** `data/processed/test.csv` and `test_encoded.csv` exist locally but are **excluded**
from the transfer package. They must remain untouched until Phase 5 final evaluation.

---

## 2. Phase detail

### Phase 1 — Dataset acquisition and organisation (COMPLETED)

**Objective:** Locate, inspect, and audit the UCI Default of Credit Card Clients ZIP archive;
extract into `data/raw/`; verify integrity; document findings.

**Key activities:**
- Located ZIP `default+of+credit+card+clients.zip` (5.54 MB) in `D:\Download\`
- Inspected archive contents before extraction (single `.xls` entry)
- Verified original ZIP untouched (SHA-256 recorded)
- Copied ZIP byte-identically into `data/raw/`; extracted `default of credit card clients.xls`
- Identified real format from magic bytes: legacy Excel `.xls` (OLE2/BIFF8), not CSV
- Loaded dataset once; inspected 30,000 rows × 25 columns; verified target definition
  against official UCI documentation (ID 350, DOI 10.24432/C55S3H)
- Reported target distribution: 22.12% default / 77.88% non-default (3.52:1 imbalance)
- Identified data-quality issues (undocumented category codes, negative bills, duplicates)
- Assessed leakage: no raw temporal leakage; `ID` must be dropped
- **No documentation file existed inside the archive** — definitions verified online

**Deliverables:** `data/raw/` (not in transfer), `docs/DATASET_AUDIT.md`,
`docs/DATA_DICTIONARY.md`, `docs/DATA_QUALITY_REPORT.md`, `docs/PROJECT_STRUCTURE.md`,
`reports/dataset_audit.json`, `reports/dataset_audit_summary.md`,
`scripts/inspect_dataset.py`

---

### Phase 2 — Data preparation, cleaning, feature engineering, EDA and partition verification (COMPLETED)

**Objective:** Build a reproducible preprocessing pipeline; create derived features; split
70/15/15 with stratified grouping; fit transformers on train only; produce EDA.

**Key activities (approved decisions applied):**
- Dropped `ID` from model features
- Kept `EDUCATION` codes 0/5/6 and `MARRIAGE` code 0 as separate categories
- Preserved `PAY_*` codes −2, −1, 0, positive as categorical
- Kept all 30,000 rows (incl. 70 rows in 35 duplicate feature profiles)
- Preserved negative `BILL_AMT` values; created negative-bill indicators
- Created 28 documented derived features (delay stats, totals, ratios, changes, indicators)
- Split 70/15/15 stratified by `group_hash`; no group crosses partitions; both classes in all partitions
- Fitted `OneHotEncoder` + `StandardScaler` on train only; transformed all partitions
- Verified: train 20,989 rows / validation 4,500 rows / test 4,511 rows; default ~22.12% each
- EDA: target distribution, numerical/categorical distributions, default rate by repayment
  status / credit limit / age, bill & payment behaviour, correlations, outliers, negative bills,
  demographic performance

**Deliverables in transfer:** `data/processed/train.csv`, `validation.csv`,
`train_encoded.csv`, `validation_encoded.csv`, `transformers/onehot_encoder.pkl`,
`transformers/standard_scaler.pkl`, `feature_lists.json`, `reports/partition_verification.json`,
`reports/eda/EDA_REPORT.md`, `reports/eda/eda_statistics.json`,
`scripts/preprocess.py`, `scripts/eda_report.py`,
`docs/PHASE_2_DATA_PREPARATION.md`, `docs/FEATURE_DICTIONARY.md`, `docs/EDA_REPORT.md`

**Excluded from transfer (intentionally):** `data/raw/`, `data/processed/test.*`,
virtual environments, caches, compiled files.

---

### Phase 3 — Initial model comparison (NEXT — on GPU laptop)

**Objective:** Train and compare a candidate set of models on the prepared train/validation
data without hyperparameter tuning, SHAP, or test-set evaluation.

**Model candidates:**
- `DummyClassifier` (stratified baseline)
- `LogisticRegression`
- `RandomForestClassifier`
- `ExtraTreesClassifier`
- `HistGradientBoostingClassifier`
- `XGBClassifier` (if compatible on GPU laptop; CPU fallback)
- Optional `LGBMClassifier` / `CatBoostClassifier` if compatible

**Method:**
- StratifiedGroupKFold using `group_hash` (no group leakage)
- `ID`, `target`, `group_hash` never enter model features
- Class-weighted vs unweighted configurations compared where appropriate
- Metrics: ROC-AUC, PR-AUC/Average Precision, precision, recall, F1, Brier score,
  training time, prediction time
- Cross-validation on training data; validation-set comparison
- Test set untouched

**Deliverables (Phase 3, to be produced on GPU laptop):** trained model artifacts,
comparison report, metrics table, plots.

**Explicitly NOT in Phase 3:** hyperparameter tuning, SHAP, test-set evaluation.

---

### Phase 4 — Hyperparameter tuning (FUTURE)

**Objective:** Tune the best-performing model(s) from Phase 3.

**Method:** GridSearchCV / Optuna (as appropriate) with StratifiedGroupKFold on train data
only; validation set used for unbiased comparison; no test-set use.

**Dependencies:** Phase 3 model comparison results.

---

### Phase 5 — Final model evaluation (FUTURE)

**Objective:** Evaluate the tuned final model on the untouched test set.

**Method:** All Phase 3 metrics plus calibration, confusion matrix, threshold analysis.
Test set used exactly once.

**Dependencies:** Phase 4 tuned model; `data/processed/test.csv` (held locally, not in transfer).

---

### Phase 6 — SHAP explainability (FUTURE)

**Objective:** Explain model predictions with SHAP values.

**Method:** SHAP summary/dependence/force plots; feature importance; per-prediction explanations.

**Dependencies:** Phase 5 final model.

---

### Phase 7 — Portfolio analytics and segmentation (FUTURE)

**Objective:** Segment the credit portfolio by risk profile; compute portfolio-level metrics.

**Method:** Clustering / rule-based segmentation on model scores and features; default-rate
analysis by segment; exposure-at-default proxies.

**Dependencies:** Phase 5 model scores.

---

### Phase 8 — Power BI dashboard and DAX metrics (FUTURE)

**Objective:** Build an interactive dashboard for credit-risk monitoring.

**Method:** Power BI report with DAX measures; risk distributions, default rates by segment,
portfolio trends.

**Dependencies:** Phase 7 analytics outputs.

---

### Phase 9 — Banking policy RAG (FUTURE)

**Objective:** Retrieve-and-ground banking policy documents for model explanations.

**Method:** RAG pipeline over policy PDFs/documents; citation-backed explanations.

**Dependencies:** Phase 6 explainability outputs; policy document corpus (not yet created).

---

### Phase 10 — LangGraph agent and validated tools (FUTURE)

**Objective:** Build an agentic interface for analysts to query risk, explanations, and policy.

**Method:** LangGraph graph with validated tools (risk lookup, SHAP explanation, policy RAG).

**Dependencies:** Phases 6 and 9.

---

### Phase 11 — FastAPI, PostgreSQL, security, audit logs and observability (FUTURE)

**Objective:** Production-grade API serving model predictions with security and observability.

**Method:** FastAPI service; PostgreSQL model registry / prediction store; authentication;
audit logs; metrics/tracing.

**Dependencies:** Phase 5 final model; Phase 10 agent (optional integration).

---

### Phase 12 — Golden dataset evaluation and final application integration (FUTURE)

**Objective:** Evaluate on a curated golden dataset and integrate into the final application.

**Method:** Golden-dataset holdout evaluation; end-to-end application integration; sign-off.

**Dependencies:** All previous phases.

---

## 3. Dependencies across phases

```
Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6
                                              ↓
                                          Phase 7 → Phase 8
                                              ↓
                                          Phase 9 → Phase 10 → Phase 11 → Phase 12
```

Phase 3 requires only the Phase 2 transfer package (this ZIP). All later phases require
the GPU laptop environment and outputs of their immediate predecessor.

---

## 4. Work remaining

- Transfer this ZIP to the RTX 4060 GPU laptop
- Set up environment per `docs/GPU_LAPTOP_SETUP.md`
- Run Phase 3 per `docs/PHASE_3_EXECUTION_GUIDE.md`
- Proceed through Phases 4–12 as approved

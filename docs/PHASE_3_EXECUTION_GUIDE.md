# PHASE_3_EXECUTION_GUIDE.md

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System  
**Phase:** 3 — Initial Machine Learning Model Training and Comparison  
**Location:** RTX 4060 GPU laptop (separate from this CPU laptop)  
**Status:** Not started — this guide defines exactly what to do and what NOT to do  

---

## 1. Exact Phase 3 objective

Train and compare an initial candidate set of classification models on the prepared
train/validation partitions produced in Phase 2. Select the best-performing model(s) for
hyperparameter tuning in Phase 4. **No hyperparameter tuning, no SHAP, no test-set
evaluation is performed in this phase.**

The output is a documented model comparison (metrics table + plots + artifacts) that
informs Phase 4 tuning decisions.

---

## 2. Input data (from this transfer package)

| File | Rows | Purpose |
|---|---|---|
| `data/processed/train.csv` | 20,989 | Training data (raw + derived features) |
| `data/processed/validation.csv` | 4,500 | Validation data (raw + derived features) |
| `data/processed/train_encoded.csv` | 20,989 | Train: scaled numerics + one-hot categoricals |
| `data/processed/validation_encoded.csv` | 4,500 | Validation: scaled numerics + one-hot categoricals |
| `data/processed/transformers/onehot_encoder.pkl` | — | Fitted on train categoricals only |
| `data/processed/transformers/standard_scaler.pkl` | — | Fitted on train numericals only |
| `data/processed/feature_lists.json` | — | Column roles, derived columns, metadata |

**Row counts to verify on arrival:** train = 20,989; validation = 4,500.

**Excluded (intentionally):** `data/raw/`, `data/processed/test.*`. The test set must
remain untouched on the CPU laptop until Phase 5.

---

## 3. Column roles (from feature_lists.json)

- **Metadata (never features):** `ID`, `group_hash`, `default payment next month`
- **Numerical features (42):** scaled with `StandardScaler` fitted on train
- **Categorical features (9):** `SEX`, `EDUCATION`, `MARRIAGE`, `PAY_0`, `PAY_2`,
  `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6` — one-hot encoded with `OneHotEncoder` fitted on train

**Hard rule:** `ID`, `default payment next month`, and `group_hash` must never enter a model
as a feature. `group_hash` is used only for grouped cross-validation.

---

## 4. Model candidates

Train each candidate on the encoded training data, evaluate with grouped cross-validation
on training data, and compare on the validation set:

1. `DummyClassifier(strategy="stratified")` — baseline
2. `LogisticRegression(max_iter=5000, class_weight in {None, "balanced"})`
3. `RandomForestClassifier(n_estimators=300, class_weight in {None, "balanced_subsample"})`
4. `ExtraTreesClassifier(n_estimators=300, class_weight in {None, "balanced_subsample"})`
5. `HistGradientBoostingClassifier(max_iter=300, class_weight in {None, "balanced"})`
6. `XGBClassifier(...)` — if compatible on the GPU laptop; CPU fallback otherwise
7. Optional `LGBMClassifier` / `CatBoostClassifier` — only if compatible with the installed
   CUDA/driver environment (verify per `docs/GPU_LAPTOP_SETUP.md`)

**Class-weight comparison:** Where a classifier supports `class_weight`, run both unweighted
and weighted variants and compare. Do not tune other hyperparameters in this phase.

---

## 5. Validation strategy: StratifiedGroupKFold by group_hash

Use `group_hash` (feature-profile hash from Phase 2) as the grouping key so that no
duplicate feature profile appears in more than one fold. Stratify by target within groups.

- **Never use standard KFold / StratifiedKFold on rows** — that would leak duplicate profiles
  across train/validation folds.
- Fit any per-fold preprocessing (if needed) inside the fold only.
- Record per-fold metrics and the mean ± std.

---

## 6. Evaluation metrics

For each model variant, report:

| Metric | Purpose |
|---|---|
| ROC-AUC | Ranking ability across thresholds |
| PR-AUC / Average Precision | Performance under class imbalance |
| Precision (default class) | Of predicted defaults, how many are real |
| Recall (default class) | Of real defaults, how many are caught |
| F1 (default class) | Harmonic mean of precision and recall |
| Brier score | Calibration of predicted probabilities |
| Training time (seconds) | Compute cost |
| Prediction time (seconds) | Inference cost |

Use the **default class = 1** for precision/recall/F1. Report both CV (train) and
validation-set numbers.

---

## 7. Execution order

1. Verify environment and data integrity (`GPU_LAPTOP_SETUP.md` verification commands;
   confirm train = 20,989 rows, validation = 4,500 rows, transformers present).
2. Load `train_encoded.csv` and `validation_encoded.csv`; separate `ID`, `group_hash`,
   target from features.
3. Run StratifiedGroupKFold cross-validation on the training partition for each model
   variant; record metrics.
4. Fit each model on the full training partition; predict probabilities on the
   validation partition; record validation metrics.
5. Compare models on validation metrics (primary: PR-AUC / ROC-AUC; secondary: recall at
   fixed precision, Brier, training/prediction time).
6. Save model artifacts (pickled fitted models), a metrics comparison table (CSV/JSON),
   and comparison plots (ROC curves, PR curves, metric bar chart).
7. Write a short Phase 3 report documenting the best model(s) and the rationale for
   carrying them into Phase 4.

---

## 8. Model artifacts to save

- Fitted model objects (pickle/joblib) for each candidate variant
- `reports/phase3_model_comparison.csv` / `.json` — metrics table
- `reports/phase3_roc_curves.png`, `reports/phase3_pr_curves.png` — plots
- `docs/PHASE_3_RESULTS.md` — narrative report (to be created)

---

## 9. GPU compatibility checks

Before training, verify (per `docs/GPU_LAPTOP_SETUP.md`):

- NVIDIA GPU detected (`nvidia-smi`)
- CUDA version compatible with installed packages
- PyTorch CUDA availability (`torch.cuda.is_available()`)
- XGBoost / LightGBM / CatBoost GPU support (check individually; do not assume)
- CPU fallback available for any package without GPU support

The CPU laptop has `torch 2.7.1+cpu` (CPU-only) and **no** XGBoost/LightGBM/CatBoost
installed. On the GPU laptop, install GPU-compatible versions only if verified compatible;
otherwise fall back to CPU scikit-learn implementations.

---

## 10. What Phase 3 must NOT do (explicit restrictions)

- ❌ No hyperparameter tuning (no GridSearchCV, no Optuna, no manual parameter sweeps
  beyond class_weight on/off)
- ❌ No SHAP explainability
- ❌ No test-set evaluation (`data/processed/test.*` must not be loaded or used)
- ❌ No synthetic data creation
- ❌ No `ID` / `target` / `group_hash` as model features
- ❌ No fitting encoders/scalers on the full dataset (use the Phase 2 train-fitted
  transformers only)

---

## 11. Entry criteria for Phase 4

Phase 4 may begin only after:
- All candidate models trained and compared on validation data
- Metrics table and plots saved
- Best model(s) identified with documented rationale
- Phase 3 report written

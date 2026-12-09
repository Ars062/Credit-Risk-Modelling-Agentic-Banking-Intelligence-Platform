# TRANSFER_README.md

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System  
**Package:** `BANKING_AI_PROJECT_PHASE3_TRANSFER.zip`  
**Purpose:** Transfer Phases 1–2 outputs to the RTX 4060 GPU laptop for Phase 3  

---

## 1. What is inside the ZIP

The ZIP contains a single top-level project directory (`credit-risk-agentic-banking/`)
with the following contents:

| Path | Contents | Purpose |
|---|---|---|
| `data/processed/train.csv` | 20,989 rows × 54 cols | Phase 2 training partition (raw + derived features) |
| `data/processed/validation.csv` | 4,500 rows × 54 cols | Phase 2 validation partition |
| `data/processed/train_encoded.csv` | 20,989 rows × 120 cols | Train: scaled numerics + one-hot categoricals |
| `data/processed/validation_encoded.csv` | 4,500 rows × 120 cols | Validation: scaled numerics + one-hot categoricals |
| `data/processed/feature_lists.json` | — | Column roles, derived columns, month mappings |
| `data/processed/transformers/onehot_encoder.pkl` | — | OneHotEncoder fitted on train categoricals only |
| `data/processed/transformers/standard_scaler.pkl` | — | StandardScaler fitted on train numericals only |
| `docs/PROJECT_OVERVIEW.md` | — | Project objective, architecture, real vs synthetic, limitations |
| `docs/PROJECT_PROGRESS_AND_PHASES.md` | — | All 12 phases, status, deliverables, dependencies |
| `docs/PHASE_3_EXECUTION_GUIDE.md` | — | Exact Phase 3 objective, models, CV strategy, metrics, restrictions |
| `docs/FEATURE_DICTIONARY.md` | — | Every original + derived feature, formulas, assumptions |
| `docs/EDA_REPORT.md` | — | Exploratory data analysis findings |
| `docs/GPU_LAPTOP_SETUP.md` | — | Environment setup, CUDA verification, package compatibility |
| `docs/TRANSFER_README.md` | — | This file |
| `docs/PHASE_2_DATA_PREPARATION.md` | — | Phase 2 design decisions and pipeline |
| `reports/partition_verification.json` | — | 70/15/15 split verification (no group crossing, both classes) |
| `reports/eda/EDA_REPORT.md` | — | Full EDA report (generated) |
| `reports/eda/eda_statistics.json` | — | EDA statistics payload |
| `scripts/preprocess.py` | — | Reproducible Phase 2 preprocessing pipeline |
| `scripts/eda_report.py` | — | EDA report generator |
| `scripts/inspect_dataset.py` | — | Phase 1 dataset inspection script |
| `requirements.txt` | — | Python dependencies (pandas, numpy, scikit-learn, xlrd, joblib, scipy, openpyxl) |
| `TRANSFER_MANIFEST.json` | — | File inventory, SHA256 checksums, exclusions, versions |

**Explicitly NOT included:**
- `data/raw/` — original ZIP and extracted `.xls` remain on the CPU laptop
- `data/processed/test.csv` / `test_encoded.csv` — test set must remain untouched for Phase 5
- Virtual environments (`.venv`, `env/`), `__pycache__/`, `*.pyc`, compiled files
- Credentials, API keys, tokens, personal information
- Temporary or duplicate files

---

## 2. Extraction instructions

```powershell
# Windows PowerShell (run on the GPU laptop)
Expand-Archive -Path BANKING_AI_PROJECT_PHASE3_TRANSFER.zip -DestinationPath D:\
cd D:\credit-risk-agentic-banking
```

```bash
# Linux/macOS
unzip BANKING_AI_PROJECT_PHASE3_TRANSFER.zip -d ~
cd ~/credit-risk-agentic-banking
```

Extraction creates `credit-risk-agentic-banking/` as a single top-level directory.

---

## 3. Initial verification commands (run immediately after extraction)

```powershell
# 1. Python version
python --version

# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify core packages
python -c "import pandas, numpy, sklearn, joblib, xlrd; print('Core imports OK')"

# 5. Verify data integrity
python -c "
import pandas as pd, os
train = pd.read_csv('data/processed/train.csv')
val = pd.read_csv('data/processed/validation.csv')
print('train rows:', len(train), '(expect 20989)')
print('validation rows:', len(val), '(expect 4500)')
print('target train:', sorted(train['default payment next month'].unique().tolist()))
print('target val:', sorted(val['default payment next month'].unique().tolist()))
print('encoders present:', os.path.exists('data/processed/transformers/onehot_encoder.pkl'),
      os.path.exists('data/processed/transformers/standard_scaler.pkl'))
print('feature_lists present:', os.path.exists('data/processed/feature_lists.json'))
"

# 6. Verify checksums against TRANSFER_MANIFEST.json
python -c "
import json, hashlib, pathlib
root = pathlib.Path('.')
manifest = json.load(open('TRANSFER_MANIFEST.json'))
ok = True
for entry in manifest['files']:
    p = root / entry['path']
    if not p.exists():
        print('MISSING:', entry['path']); ok = False; continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != entry['sha256']:
        print('CHECKSUM MISMATCH:', entry['path']); ok = False
print('All checksums verified:', ok)
"
```

---

## 4. Exact order of actions after extraction

1. **Extract** the ZIP to a clean directory on the GPU laptop.
2. **Read the documentation first** — OpenCode (or any agent) must read
   `docs/PROJECT_OVERVIEW.md`, `docs/PROJECT_PROGRESS_AND_PHASES.md`,
   `docs/PHASE_3_EXECUTION_GUIDE.md`, and `docs/GPU_LAPTOP_SETUP.md` before making
   any changes to the project.
3. **Set up the environment** per `docs/GPU_LAPTOP_SETUP.md` (virtual environment,
   dependencies, GPU/CUDA verification, optional XGBoost/LightGBM/CatBoost checks).
4. **Verify data and environment** using the commands in section 3 above. Confirm
   train = 20,989 rows, validation = 4,500 rows, transformers present, checksums match.
5. **Proceed to Phase 3** per `docs/PHASE_3_EXECUTION_GUIDE.md`.

---

## 5. Critical restrictions — read before training

- **Do not start Phase 3 training until data and environment verification are complete.**
- **Do not use the test set** (`data/processed/test.*` is not in this package and must
  remain on the CPU laptop until Phase 5).
- **No hyperparameter tuning, no SHAP, no test-set evaluation in Phase 3.**
- **`ID`, `default payment next month`, and `group_hash` must never be model features.**
- **No synthetic data, no target encoding, no fitting transformers on full data.**

---

## 6. File integrity

Every included file has a SHA-256 checksum recorded in `TRANSFER_MANIFEST.json`. Verify
checksums after extraction (command in section 3) to confirm the transfer was not
corrupted.

# GPU_LAPTOP_SETUP.md

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System  
**Target machine:** Separate RTX 4060 GPU laptop (Windows or Linux)  
**Purpose:** Set up the project environment for Phase 3+ model training  
**Source machine:** CPU laptop (Windows 11, Python 3.12.10)  

---

## 1. Overview

This guide explains how to set up the transferred project on a fresh laptop so that
Phase 3 (initial model training and comparison) can run. It covers Python version,
package compatibility, NVIDIA GPU/CUDA verification, virtual environment creation,
dependency installation, PyTorch CUDA checks, and XGBoost/LightGBM/CatBoost compatibility
checks.

**Do not force package upgrades or replace the system Python installation.** Install
packages into a fresh virtual environment only.

---

## 2. Prerequisites on the GPU laptop

- Operating system: Windows 10/11 or Linux (the project was developed on Windows 11;
  paths use backslash-style relative paths but all scripts use `pathlib`, so they are
  cross-platform)
- NVIDIA GeForce RTX 4060 GPU with latest drivers
- Approximately 5–10 GB free disk space for the project + environment
- Internet access for `pip install` (or a local package mirror)

---

## 3. Step-by-step setup

### 3.1 Extract the transfer package

```powershell
# Windows PowerShell example
Expand-Archive -Path BANKING_AI_PROJECT_PHASE3_TRANSFER.zip -DestinationPath D:\credit-risk-agentic-banking
cd D:\credit-risk-agentic-banking
```

```bash
# Linux/macOS example
unzip BANKING_AI_PROJECT_PHASE3_TRANSFER.zip -d ~/credit-risk-agentic-banking
cd ~/credit-risk-agentic-banking
```

Extraction should produce a single top-level project directory containing:
`data/processed/`, `docs/`, `scripts/`, `reports/`, `requirements.txt`.

### 3.2 Verify Python version

```powershell
python --version
```

Expected: Python 3.10–3.12 (developed on Python 3.12.10). Do **not** replace the system
Python; use a virtual environment instead.

### 3.3 Verify GPU and CUDA

```powershell
nvidia-smi
```

Confirm:
- NVIDIA driver is installed and functioning
- GPU name includes "RTX 4060" (or similar)
- CUDA version reported by `nvidia-smi` (driver CUDA version)

Also check available disk space:

```powershell
# Windows
Get-PSDrive C | Select-Object Used,Free
# or for a specific drive:
Get-PSDrive D | Select-Object Free

# Linux
df -h .
```

### 3.4 Create a virtual environment

```powershell
# Windows
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux
python3 -m venv .venv
source .venv/bin/activate
```

Upgrade pip only within the environment (optional, safe):

```powershell
python -m pip install --upgrade pip
```

### 3.5 Install dependencies

```powershell
pip install -r requirements.txt
```

`requirements.txt` contains:
```
pandas==2.3.3
numpy==2.4.3
xlrd==2.0.2
scikit-learn==1.9.0
joblib==1.5.3
scipy==1.18.0
openpyxl>=3.1.0
```

Note: `requirements.txt` does **not** include XGBoost, LightGBM, CatBoost, or PyTorch,
because those were not installed on the source CPU laptop. Install them on the GPU laptop
only after compatibility checks (section 4).

### 3.6 Verify PyTorch CUDA availability

```powershell
python -c "import torch; print('PyTorch', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count()); print('Device name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

If `torch` is not installed, install a CUDA-matched wheel from the official PyTorch index
(for example `pip install torch torchvision torchaudio --index-url
https://download.pytorch.org/whl/cu124`) — **only after confirming your CUDA version**.
Do not force an upgrade if a working CPU `torch` is already present and you do not need
GPU torch.

### 3.7 Check XGBoost, LightGBM, CatBoost compatibility (do not assume GPU support)

These packages were **not** installed on the source machine. On the GPU laptop, check each
individually:

```powershell
# Check if importable
python -c "import xgboost; print('XGBoost', xgboost.__version__)"
python -c "import lightgbm; print('LightGBM', lightgbm.__version__)"
python -c "import catboost; print('CatBoost', catboost.__version__)"
```

If missing, install CPU versions first (safe fallback):

```powershell
pip install xgboost lightgbm catboost
```

Then check for GPU support:

```powershell
# XGBoost GPU test
python -c "
from xgboost import XGBClassifier
try:
    m = XGBClassifier(tree_method='hist', device='cuda')
    print('XGBoost CUDA: supported')
except Exception as e:
    print('XGBoost CUDA: not supported —', e)
    print('XGBoost will run on CPU')
"

# LightGBM GPU test
python -c "
from lightgbm import LGBMClassifier
try:
    m = LGBMClassifier(device='gpu')
    print('LightGBM GPU: supported')
except Exception as e:
    print('LightGBM GPU: not supported —', e)
"

# CatBoost GPU test
python -c "
from catboost import CatBoostClassifier
try:
    m = CatBoostClassifier(task_type='GPU')
    print('CatBoost GPU: supported')
except Exception as e:
    print('CatBoost GPU: not supported —', e)
"
```

If GPU support is not available for a package, use its CPU implementation. Phase 3 supports
CPU fallback for every candidate model.

### 3.8 Verify scikit-learn and project imports

```powershell
python -c "
import pandas, numpy, sklearn, joblib, xlrd
print('pandas', pandas.__version__)
print('numpy', numpy.__version__)
print('scikit-learn', sklearn.__version__)
print('joblib', joblib.__version__)
print('xlrd', xlrd.__version__)
print('All core imports OK')
"
```

### 3.9 Verify project data integrity

```powershell
python -c "
import pandas as pd
train = pd.read_csv('data/processed/train.csv')
val = pd.read_csv('data/processed/validation.csv')
print('train rows:', len(train))
print('validation rows:', len(val))
print('train columns:', list(train.columns))
print('target values train:', sorted(train['default payment next month'].unique().tolist()))
print('target values val:', sorted(val['default payment next month'].unique().tolist()))
import os
print('onehot_encoder.pkl:', os.path.exists('data/processed/transformers/onehot_encoder.pkl'))
print('standard_scaler.pkl:', os.path.exists('data/processed/transformers/standard_scaler.pkl'))
print('feature_lists.json:', os.path.exists('data/processed/feature_lists.json'))
"
```

Expected: train = 20,989 rows; validation = 4,500 rows; target values [0, 1]; all three
files present.

---

## 4. Version reference (source machine, for comparison)

Recorded on the CPU laptop at package creation:

| Package | Version |
|---|---|
| Python | 3.12.10 |
| pandas | 2.3.3 |
| numpy | 2.4.3 |
| scikit-learn | 1.9.0 |
| xlrd | 2.0.2 |
| joblib | 1.5.3 |
| scipy | 1.18.0 |
| torch | 2.7.1+cpu (CPU-only) |
| xgboost | not installed |
| lightgbm | not installed |
| catboost | not installed |

Install matching or compatible versions in the GPU laptop virtual environment. Newer
minor/patch versions are acceptable; major version changes may alter behaviour.

---

## 5. Known GPU compatibility limitations

- The source CPU laptop has **no GPU** and **no XGBoost/LightGBM/CatBoost**. GPU support
  for those libraries on the RTX 4060 laptop must be verified per section 3.7 and is not
  guaranteed.
- PyTorch on the source machine is CPU-only (`+cpu`). If GPU-accelerated PyTorch is needed
  later, install a CUDA-matched wheel matching the laptop's CUDA version.
- `scikit-learn 1.9.0` does not natively train on GPU; all scikit-learn models run on CPU
  regardless of GPU presence. The RTX 4060 is primarily useful if XGBoost/LightGBM/CatBoost
  GPU support is confirmed, or for deep-learning extensions in later phases.

---

## 6. Order of actions after extraction

1. Extract the ZIP to a clean directory.
2. Open `docs/PROJECT_OVERVIEW.md`, `docs/PROJECT_PROGRESS_AND_PHASES.md`,
   `docs/PHASE_3_EXECUTION_GUIDE.md`, and this file. **Read before making changes.**
3. Create and activate a virtual environment.
4. Install `requirements.txt`.
5. Run the verification commands in sections 3.2–3.9.
6. Install optional GPU packages (XGBoost/LightGBM/CatBoost/torch CUDA) only after
   compatibility checks.
7. Proceed to Phase 3 per `docs/PHASE_3_EXECUTION_GUIDE.md`.

**Do not start model training until data and environment verification are complete.**

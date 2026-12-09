# Phase 3 Transfer — Verification & GPU Environment Report

**Project:** Banking Credit Risk Modelling and Agentic Banking Intelligence System
**Package:** `BANKING_AI_PROJECT_PHASE3_TRANSFER.zip`
**Verified on:** GPU laptop (Ubuntu 26.04.1 LTS)
**Date:** 2026-12-08
**Scope:** Verify transfer + prepare environment ONLY. **No model training, no tuning, no test-set access performed.**

---

## 0. Executive summary

| Area | Result |
|---|---|
| Transfer payload integrity (SHA-256) | **PASS** (22/22 payload files) |
| Manifest self-consistency | **PASS with note** (manifest's own hash is self-referential) |
| Dataset row counts | **PASS** (train 20,989 / validation 4,500) |
| Feature / metadata leakage rules | **PASS** |
| `group_hash` handled separately for StratifiedGroupKFold | **PASS** |
| Encoded vs unencoded row order + columns | **PASS** |
| Transformers readable, fit on train only | **PASS** |
| Script imports / declared dependencies | **PARTIAL** (`xlrd` missing; `requirements.txt` incomplete) |
| GPU / CUDA / PyTorch | **PASS** (RTX 4060 Laptop, CUDA available, matmul OK) |
| XGBoost / LightGBM / CatBoost | **NOT INSTALLED** (GPU support unverified) |
| Disk space | **FAIL / BLOCKER** (~3.4 GB free on `/`, 100% used) |

**Bottom line:** The transfer is intact and the prepared data/transformers are correct and usable. Core Phase 3 (scikit-learn) can run with the packages **already installed** — no reinstall required. Two environment actions are recommended before Phase 3: (1) free disk space, (2) create an isolated venv that inherits the existing packages. **Training was not started, per instructions.**

---

## 1. GPU laptop inspection

| Item | Value |
|---|---|
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-44-generic, x86_64) |
| Host | HP Victus Gaming Laptop 15-fb3xxx |
| System Python | **3.14.4** (`python3` only; `python` alias not present) |
| Also available | uv-managed Python **3.12.13**; existing project venv `/home/abdur/industrial_ai/.venv` (3.12.13) |
| Disk `/` | 468G total, 441G used, **3.4G free (100% used)** — **insufficient** |
| Disk `/tmp` | tmpfs 7.2G, 7.2G free (RAM-backed, non-persistent) |
| GPU | **NVIDIA GeForce RTX 4060 Laptop GPU (Max-Q/Mobile)**, 8,188 MiB |
| iGPU | AMD HawkPoint1 (present alongside NVIDIA) |
| NVIDIA driver | **595.99.02** |
| Driver CUDA version | **13.2** |
| `nvcc` / CUDA toolkit | Not installed (not required for CUDA wheels) |

---

## 2. Python packages already present (no reinstall needed)

System Python 3.14 (user site `~/.local/lib/python3.14/site-packages`):

| Package | Version | Phase 3 need |
|---|---|---|
| pandas | 3.0.3 | core |
| numpy | 2.3.5 | core |
| scikit-learn | 1.9.0 | core |
| scipy | 1.18.0 | core |
| joblib | 1.5.3 | core |
| torch | **2.12.1+cu130** | optional (GPU later) |
| xlrd | **MISSING** | only for raw `.xls` (not in transfer) |
| openpyxl | **MISSING** | not needed for CSV workflow |
| xgboost | **MISSING** | optional |
| lightgbm | **MISSING** | optional |
| catboost | **MISSING** | optional |

Older existing project venv `/home/abdur/industrial_ai/.venv` (Python 3.12.13) also contains:
pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0, torch 2.15.0+cu132 (CUDA OK).
It belongs to a **different project** and should not be reused for this project.

**Key fact:** The Phase 2 transformers were tested and successfully loaded/used under the
system versions above (numpy 2.3.5 / scikit-learn 1.9.0), so the exact pinned versions in
`requirements.txt` are **not required** to use the transferred artifacts.

---

## 3. GPU / CUDA / PyTorch

| Check | Result |
|---|---|
| `nvidia-smi` detects GPU | **PASS** (RTX 4060 Laptop GPU) |
| Driver / CUDA reported | **PASS** (595.99.02 / CUDA 13.2) |
| `torch.__version__` | **2.12.1+cu130** |
| `torch.version.cuda` | 13.0 (≤ driver 13.2 → compatible) |
| `torch.cuda.is_available()` | **PASS (True)** |
| Device count / name | 1 / NVIDIA GeForce RTX 4060 Laptop GPU |
| CUDA matmul self-test | **PASS** |

**Caveat:** scikit-learn does not use the GPU. The RTX 4060 only helps if
XGBoost/LightGBM/CatBoost GPU modes are confirmed. Those libraries are not installed, so
their GPU support is **unverified** (do not assume it works).

---

## 4. Transfer integrity vs `TRANSFER_MANIFEST.json`

- Manifest declares `total_included_files = 22` = the 22 payload files (the manifest itself
  is also listed, making 23 list entries). `total_size_bytes = 36,370,766` equals the sum of
  the 22 payload files. This is internally consistent.
- **22 / 22 payload files: SHA-256 and size PASS.**
- **1 FAIL:** `TRANSFER_MANIFEST.json`'s own entry (size 8,379 declared vs 8,435 actual;
  hash differs). This is **expected self-reference** — a file cannot contain its own final
  hash — and is **not** transfer corruption. The manifest was serialized after the entry
  was written.
- No missing files; no unexpected extra files.

| File | SHA-256 | Size | Result |
|---|---|---|---|
| data/processed/train.csv | PASS | PASS | PASS |
| data/processed/validation.csv | PASS | PASS | PASS |
| data/processed/train_encoded.csv | PASS | PASS | PASS |
| data/processed/validation_encoded.csv | PASS | PASS | PASS |
| data/processed/feature_lists.json | PASS | PASS | PASS |
| data/processed/transformers/onehot_encoder.pkl | PASS | PASS | PASS |
| data/processed/transformers/standard_scaler.pkl | PASS | PASS | PASS |
| docs/* (8 files) | PASS | PASS | PASS |
| reports/partition_verification.json, reports/eda/* (3 files) | PASS | PASS | PASS |
| scripts/* (3 files) | PASS | PASS | PASS |
| requirements.txt | PASS | PASS | PASS |
| TRANSFER_MANIFEST.json (self) | FAIL* | FAIL* | note: self-reference |

---

## 5. Dataset verification

| Check | Expected | Actual | Result |
|---|---|---|---|
| train.csv rows | 20,989 | 20,989 (54 cols) | PASS |
| validation.csv rows | 4,500 | 4,500 (54 cols) | PASS |
| train_encoded.csv | 20,989 × 120 | 20,989 × 120 | PASS |
| validation_encoded.csv | 4,500 × 120 | 4,500 × 120 | PASS |
| Numeric feature count | 42 | 42 | PASS |
| Categorical feature count | 9 | 9 | PASS |
| TARGET in numeric/categorical feature lists | must be absent | absent | PASS |
| `ID` in feature lists | must be absent | absent | PASS |
| `group_hash` in feature lists | must be absent | absent | PASS |
| `group_hash` present as separate column (raw + encoded) | yes | yes (both splits) | PASS |
| Raw vs encoded row order (ID, group_hash, target) | identical | identical | PASS |
| Encoded layout | metadata(3) + 42 scaled + 75 one-hot = 120 | exact match, same order | PASS |
| No group_hash overlap train ↔ validation | 0 | 0 | PASS |
| No duplicate IDs / no ID overlap | 0 | 0 | PASS |
| Target values | {0,1} | {0,1} | PASS |
| Default rate train / validation | ~22.12% | 22.1163% / 22.1333% | PASS |
| NaNs / infinities in features | 0 | 0 (raw and encoded) | PASS |
| Test set present | must be absent | absent | PASS |

### 5.1 Transformers

| Check | Result |
|---|---|
| Both pickles load successfully | PASS |
| StandardScaler `n_features_in_` = 42; `feature_names_in_` == numerical list | PASS |
| OneHotEncoder `n_features_in_` = 9; `feature_names_in_` == categorical list; 75 output cols | PASS |
| Reconstructed train/validation encodings match files | PASS (max diff ≤1.4e-14 scaled, 0.0 one-hot) |
| Scaler fit on **train only** | PASS — `mean_` equals train means exactly (diff 0.0); differs from validation means by 8,710 and from combined train+val by 1,540 |
| OneHot categories == train-only categories | PASS (all 9 features) |
| OneHot `handle_unknown="ignore"`, `sparse_output=False` | Confirmed |

### 5.2 Notes / minor observations (not corruption)

1. **`group_hash` is a truncated SHA-256** (first 16 hex chars, not 64). Valid as a grouping
   key; 20,960 unique groups in train (matches partition report). By design in
   `scripts/preprocess.py`.
2. **Categorical encoder was fit on string-cast values** (e.g. `"1"`, `"-2"`). When applying
   the transferred encoder in Phase 3, cast categorical columns with `.astype(str)` before
   `transform`, matching `preprocess.py` (`ohe.fit(train[cat].astype(str))`).
3. **2 validation rows contain a PAY level unseen in train**: `PAY_2 == 8` (1 row) and
   `PAY_5 == 8` (1 row). With `handle_unknown="ignore"` these become all-zero one-hot rows
   in the encoded file (verified: reconstruction still matches exactly). Expected/benign; be
   aware for Phase 3.

---

## 6. Script imports & declared dependencies

Third-party imports of the transferred scripts:

| Script | Imports | Available in system Python? |
|---|---|---|
| `scripts/eda_report.py` | numpy, pandas | **PASS** |
| `scripts/preprocess.py` | joblib, numpy, pandas, sklearn (+ reads raw `.xls` via `xlrd`) | sklearn/joblib/numpy/pandas PASS; **`xlrd` MISSING**; raw `.xls` not transferred |
| `scripts/inspect_dataset.py` | numpy, pandas, xlrd (+ reads raw `.xls`) | **`xlrd` MISSING**; raw `.xls` not transferred |

**Findings:**
- `xlrd` is missing, but it is only needed to re-run Phase 1/2 against the raw `.xls`, which
  is **intentionally excluded** from this transfer. It does **not** block Phase 3 (CSV-only).
- `requirements.txt` contains only `pandas==2.3.3`, `numpy==2.4.3`, `xlrd==2.0.2`,
  `openpyxl>=3.1.0`. It **omits** `scikit-learn`, `scipy`, and `joblib`, which
  `preprocess.py` actually imports. Docs (`GPU_LAPTOP_SETUP.md` §3.5) claim these are in
  `requirements.txt`, but they are not. **Documentation/fact mismatch.**
- All pinned versions exist on PyPI and have Python 3.14 wheels/config (verified via PyPI
  metadata): numpy 2.4.3, pandas 2.3.3, scikit-learn 1.9.0, scipy 1.18.0, joblib 1.5.3,
  xlrd 2.0.2, openpyxl 3.1.x. pandas 2.3.3 requires numpy≥2.3.3 on Python ≥3.14 (satisfied
  by 2.4.3); scipy 1.18.0 requires numpy<2.8 (satisfied).
- A full clean `pip` resolution could not be completed because the network was very slow
  (~200 kB/s) and timed out while downloading wheels — **and disk space is critically low**.
  This is not a compatibility failure; the pinned set is resolvable in principle.

---

## 7. Environment strategy decision (reuse, don't reinstall)

Because the heavy packages (pandas, numpy, scikit-learn, scipy, joblib, CUDA-enabled torch)
are **already installed and verified working**, reinstalling them is unnecessary and risky
given the disk/network constraints.

Recommended (minimal, isolated, no reinstall):

```bash
# from the project root
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
# This venv inherits the existing pandas/numpy/sklearn/scipy/joblib/torch.
# No downloads required for the Phase 3 core.
```

- Only install optional packages if/when required. For Phase 3 CPU baselines, **nothing
  needs to be installed**. `xlrd`/`openpyxl` are only relevant to raw `.xls` work (not in
  this transfer).
- If GPU boosting is desired, install `xgboost`/`lightgbm`/`catboost` **CPU-first**, then
  test GPU modes individually (they may not support the CUDA 13.2 driver / cu130 stack).
- **Do not install or upgrade torch** — the existing CUDA build already passes
  `torch.cuda.is_available()`.
- **Do not modify system Python.**

If strict reproduction of the source environment is required instead, create a Python 3.12
venv (uv-managed 3.12.13 is already on disk) and install the pinned set **plus the missing**
`scikit-learn==1.9.0`, `scipy==1.18.0`, `joblib==1.5.3` — but first free disk space.

---

## 8. Blockers & recommendations before Phase 3

1. **Free disk space (BLOCKER).** `/` has only ~3.4 GB free at 100% use; the setup guide
   asks for ~5–10 GB. Free space before creating/installing anything. `/tmp` (7.2 GB tmpfs)
   is suitable only for temporary validation, not persistent environments.
2. **Create the isolated venv** with `--system-site-packages` (command above) to satisfy the
   "separate virtual environment" requirement without reinstalling packages.
3. **Optionally** install `xgboost`/`lightgbm`/`catboost` and test GPU individually if GPU
   acceleration is wanted; otherwise use CPU scikit-learn (supported by the guide).
4. **Do not** reinstall pandas/numpy/scikit-learn/scipy/joblib/torch.
5. **Documentation fix (recommended, do not auto-apply):** update `requirements.txt` to
   include `scikit-learn`, `scipy`, `joblib` (or correct `GPU_LAPTOP_SETUP.md`), since the
   current file is incomplete relative to script imports.
6. When writing the Phase 3 script: use `python3` (no `python` alias), cast categoricals with
   `.astype(str)` before applying the transferred OneHotEncoder, and pass `group_hash` to
   `StratifiedGroupKFold` while excluding `ID`, `group_hash`, and target from `X`.

---

## 9. Confirmation

- No datasets were modified.
- No documents were modified.
- The test set was not accessed (it is absent from the transfer).
- **No model training, hyperparameter tuning, or Phase 3 execution was performed.**

**Awaiting explicit approval before any Phase 3 activity.**

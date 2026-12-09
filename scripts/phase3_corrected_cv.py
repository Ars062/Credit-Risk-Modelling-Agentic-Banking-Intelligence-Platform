#!/usr/bin/env python3
"""Phase 3 methodology correction - leakage-free cross-validation.

This script RE-RUNS the Phase 3 training-only cross-validation using fold-local
preprocessing (StandardScaler + OneHotEncoder fit inside each fold via a
ColumnTransformer/Pipeline), instead of the pre-encoded Phase 2 matrix.

Scope / guarantees:
- Reads ONLY data/processed/train.csv (raw + derived features). Never reads or
  scores the validation or test partitions.
- ID, TARGET and group_hash are excluded from the feature matrix; group_hash is
  used exclusively as the grouping key for StratifiedGroupKFold.
- Same 5-fold StratifiedGroupKFold(shuffle=True, random_state=42) as Phase 3.
- SAME model families, hyperparameters and class_weight variants as Phase 3
  (no new models, no tuning).
- Saves corrected outputs separately; does NOT overwrite original Phase 3 reports.
- Saves NO model artifacts (no large forest dumps).
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

SEED = 42
N_SPLITS = 5
THRESHOLD = 0.5


def load_train():
    fl = json.load(open(PROC / "feature_lists.json"))
    target = fl["target_column"]
    id_col = fl["id_column"]
    group = fl["group_hash_column"]
    num = fl["numerical_columns"]
    cat = fl["categorical_columns"]
    meta = set(fl["metadata_columns"])

    train = pd.read_csv(PROC / "train.csv")

    features = list(num) + list(cat)
    # Hard safety: no metadata / identifier / target may enter the feature matrix.
    assert id_col not in features
    assert group not in features
    assert target not in features
    assert set(features).isdisjoint(meta)

    X = train[features].copy()
    # Match Phase 2 semantics: categorical columns are one-hot on their string
    # form. This cast is stateless (no fitted parameters -> cannot leak).
    X[cat] = X[cat].astype(str)

    y = train[target].to_numpy(dtype=int)
    groups = train[group].to_numpy()

    return features, num, cat, X, y, groups


def build_preprocessor(num: list[str], cat: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_models():
    """Same families / hyperparameters / class-weight variants as Phase 3."""
    models = []

    def add(name, family, cw, est):
        models.append({"name": name, "family": family, "class_weight": cw, "estimator": est})

    add("dummy_stratified", "Dummy", None,
        DummyClassifier(strategy="stratified", random_state=SEED))

    for cw in (None, "balanced"):
        add(f"logreg_{cw}", "LogisticRegression", cw,
            LogisticRegression(max_iter=5000, class_weight=cw, random_state=SEED))

    for cw in (None, "balanced_subsample"):
        add(f"random_forest_{cw}", "RandomForest", cw,
            RandomForestClassifier(n_estimators=300, class_weight=cw,
                                   n_jobs=-1, random_state=SEED))

    for cw in (None, "balanced_subsample"):
        add(f"extra_trees_{cw}", "ExtraTrees", cw,
            ExtraTreesClassifier(n_estimators=300, class_weight=cw,
                                 n_jobs=-1, random_state=SEED))

    for cw in (None, "balanced"):
        add(f"hist_gb_{cw}", "HistGradientBoosting", cw,
            HistGradientBoostingClassifier(max_iter=300, class_weight=cw,
                                           random_state=SEED))

    return models


def compute_metrics(y_true, y_prob):
    y_pred = (y_prob >= THRESHOLD).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def main():
    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(str(msg))

    features, num, cat, X, y, groups = load_train()
    log(f"Features: {len(features)} raw/derived ({len(num)} numerical + {len(cat)} categorical)")
    log(f"Train rows: {len(y)} | positive rate: {y.mean():.4f} | unique groups: {len(set(groups))}")
    log("CV: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), groups=group_hash")
    log("Preprocessing: fold-local ColumnTransformer(StandardScaler[num], OneHotEncoder[cat]) in Pipeline")
    log("Not reading validation or test partitions.\n")

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(X, y, groups=groups))
    log(f"Folds created: {len(folds)}")

    # -------- Verification: fold isolation + fold-local preprocessing --------
    log("\n--- fold / group / preprocessing verification ---")
    Xnum = X[num].to_numpy(dtype=float)
    global_mean = Xnum.mean(axis=0)
    for k, (tr_idx, te_idx) in enumerate(folds, 1):
        gtr = set(groups[tr_idx]); gte = set(groups[te_idx])
        overlap = gtr & gte
        assert len(overlap) == 0, f"Group overlap in fold {k}: {len(overlap)}"
        log(f"  fold {k}: train={len(tr_idx)} test={len(te_idx)} group_overlap={len(overlap)} "
            f"test_pos_rate={y[te_idx].mean():.4f}")

    # Demonstrate the scaler is fit on fold-train rows only (fold 1).
    tr_idx0, _ = folds[0]
    prep0 = build_preprocessor(num, cat)
    prep0.fit(X.iloc[tr_idx0])
    fold_mean = prep0.named_transformers_["num"].mean_
    fold_train_mean = Xnum[tr_idx0].mean(axis=0)
    assert np.allclose(fold_mean, fold_train_mean), "Scaler not fit on fold-train rows"
    log(f"  scaler check: max|fold_mean - fold_train_mean| = "
        f"{float(np.max(np.abs(fold_mean - fold_train_mean))):.2e} (must be ~0)")
    log(f"  scaler check: differs from GLOBAL train mean by "
        f"{float(np.max(np.abs(fold_mean - global_mean))):.4f} (expected > 0 -> not global)")
    log(f"  OHE check: fold-1 categorical vocab sizes = "
        f"{[len(c) for c in prep0.named_transformers_['cat'].categories_]}")
    log("")

    models = build_models()
    rows = []
    per_fold_all = {}

    for m in models:
        name = m["name"]
        log(f"=== {name} ===")
        fold_metrics = []
        for k, (tr_idx, te_idx) in enumerate(folds, 1):
            pipe = Pipeline([
                ("prep", build_preprocessor(num, cat)),
                ("clf", clone(m["estimator"])),
            ])
            t0 = time.perf_counter()
            pipe.fit(X.iloc[tr_idx], y[tr_idx])           # preprocessing fit on fold-train only
            tfit = time.perf_counter() - t0
            t0 = time.perf_counter()
            prob = pipe.predict_proba(X.iloc[te_idx])[:, 1]
            tpred = time.perf_counter() - t0
            fm = compute_metrics(y[te_idx], prob)
            assert all(np.isfinite(v) for v in fm.values()), f"non-finite metric {name} fold {k}"
            fm.update({"train_time_s": tfit, "pred_time_s": tpred, "fold": k})
            fold_metrics.append(fm)
            log(f"  fold {k}: roc_auc={fm['roc_auc']:.4f} pr_auc={fm['pr_auc']:.4f} "
                f"f1={fm['f1']:.4f} brier={fm['brier']:.4f} fit={tfit:.2f}s")
            # no model artifact saved

        agg = {}
        for key in ("roc_auc", "pr_auc", "precision", "recall", "f1", "brier",
                    "train_time_s", "pred_time_s"):
            vals = np.array([f[key] for f in fold_metrics], dtype=float)
            agg[f"cv_{key}_mean"] = float(vals.mean())
            agg[f"cv_{key}_std"] = float(vals.std())

        rows.append({
            "model": name,
            "family": m["family"],
            "class_weight": str(m["class_weight"]),
            "n_features_raw": len(features),
            "n_folds": len(folds),
            **agg,
        })
        per_fold_all[name] = [
            {k: v for k, v in f.items()} for f in fold_metrics
        ]

    df = pd.DataFrame(rows).sort_values("cv_pr_auc_mean", ascending=False).reset_index(drop=True)
    df.to_csv(REPORTS / "phase3_corrected_cv.csv", index=False)
    out = {
        "method": "fold-local ColumnTransformer(StandardScaler, OneHotEncoder) inside Pipeline",
        "cv": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "threshold": THRESHOLD,
        "data": "data/processed/train.csv only (validation/test not used)",
        "models": rows,
        "per_fold": per_fold_all,
    }
    json.dump(out, open(REPORTS / "phase3_corrected_cv.json", "w"), indent=2)

    log("\n================ CORRECTED CV (fold-local preprocessing) ================")
    show = ["model", "cv_roc_auc_mean", "cv_pr_auc_mean", "cv_f1_mean", "cv_brier_mean"]
    log(df[show].to_string(index=False))
    log(f"\nWrote: {REPORTS/'phase3_corrected_cv.csv'}")
    log(f"Wrote: {REPORTS/'phase3_corrected_cv.json'}")
    (REPORTS / "phase3_corrected_cv.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"Wrote: {REPORTS/'phase3_corrected_cv.log'}")


if __name__ == "__main__":
    main()

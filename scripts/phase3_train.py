#!/usr/bin/env python3
"""Phase 3 - Initial model comparison.

Trains and compares a fixed candidate set of classifiers on the Phase 2 prepared
train/validation data. No hyperparameter tuning, no SHAP, no test-set use.

- StratifiedGroupKFold by group_hash for CV (no duplicate feature-profile leakage).
- ID, target and group_hash are never model features.
- Class-weighted vs unweighted variants compared where supported.
- Metrics: ROC-AUC, PR-AUC, precision, recall, F1, Brier, train/predict time.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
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
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
import joblib

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "models" / "phase3"
REPORTS.mkdir(parents=True, exist_ok=True)
ARTIFACTS.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
THRESHOLD = 0.5


def load_data():
    fl = json.load(open(PROC / "feature_lists.json"))
    meta = set(fl["metadata_columns"])
    target = fl["target_column"]
    group = fl["group_hash_column"]

    train = pd.read_csv(PROC / "train_encoded.csv")
    val = pd.read_csv(PROC / "validation_encoded.csv")

    features = [c for c in train.columns if c not in meta]
    # hard safety: never allow metadata into features
    assert target not in features and "ID" not in features and group not in features
    assert features == [c for c in val.columns if c not in meta]

    Xtr = train[features].to_numpy(dtype=float)
    ytr = train[target].to_numpy(dtype=int)
    gtr = train[group].to_numpy()
    Xva = val[features].to_numpy(dtype=float)
    yva = val[target].to_numpy(dtype=int)
    return features, Xtr, ytr, gtr, Xva, yva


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


def build_models():
    """Return list of dicts: name, family, class_weight, estimator."""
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

    # Optional boosted libraries - only if installed
    try:
        from xgboost import XGBClassifier
        for cw in (None, "balanced"):
            add(f"xgboost_{cw}", "XGBoost", cw,
                XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8,
                              scale_pos_weight=(1 if cw is None else 3.52),
                              eval_metric="logloss", tree_method="hist",
                              random_state=SEED, n_jobs=-1))
    except Exception:
        print("[info] xgboost not installed - skipping")

    try:
        from lightgbm import LGBMClassifier
        for cw in (None, "balanced"):
            add(f"lightgbm_{cw}", "LightGBM", cw,
                LGBMClassifier(n_estimators=300, class_weight=cw,
                               random_state=SEED, n_jobs=-1, verbose=-1))
    except Exception:
        print("[info] lightgbm not installed - skipping")

    try:
        from catboost import CatBoostClassifier
        for cw in (None, "balanced"):
            add(f"catboost_{cw}", "CatBoost", cw,
                CatBoostClassifier(iterations=300, auto_class_weights=("Balanced" if cw else None),
                                   random_seed=SEED, verbose=False))
    except Exception:
        print("[info] catboost not installed - skipping")

    return models


def main():
    features, Xtr, ytr, gtr, Xva, yva = load_data()
    print(f"Features: {len(features)} | train {Xtr.shape} | val {Xva.shape}")
    print(f"Train default rate: {ytr.mean():.4f} | Val default rate: {yva.mean():.4f}")

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(Xtr, ytr, groups=gtr))
    print(f"StratifiedGroupKFold folds: {len(folds)}")

    models = build_models()
    rows = []
    val_curves = {}

    for m in models:
        name, est = m["name"], m["estimator"]
        print(f"\n=== {name} ===")
        fold_metrics = []
        for k, (tr_idx, te_idx) in enumerate(folds, 1):
            clf = clone(est)
            t0 = time.perf_counter()
            clf.fit(Xtr[tr_idx], ytr[tr_idx])
            tfit = time.perf_counter() - t0
            t0 = time.perf_counter()
            prob = clf.predict_proba(Xtr[te_idx])[:, 1]
            tpred = time.perf_counter() - t0
            fm = compute_metrics(ytr[te_idx], prob)
            fm.update({"train_time_s": tfit, "pred_time_s": tpred, "fold": k})
            fold_metrics.append(fm)
            print(f"  fold {k}: roc_auc={fm['roc_auc']:.4f} pr_auc={fm['pr_auc']:.4f}")

        # aggregate CV
        agg = {}
        for key in ("roc_auc", "pr_auc", "precision", "recall", "f1", "brier",
                    "train_time_s", "pred_time_s"):
            vals = np.array([f[key] for f in fold_metrics], dtype=float)
            agg[f"cv_{key}_mean"] = float(vals.mean())
            agg[f"cv_{key}_std"] = float(vals.std())

        # fit on full train, evaluate on validation
        clf = clone(est)
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr)
        full_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        val_prob = clf.predict_proba(Xva)[:, 1]
        full_pred = time.perf_counter() - t0
        vm = compute_metrics(yva, val_prob)
        print(f"  VALIDATION: roc_auc={vm['roc_auc']:.4f} pr_auc={vm['pr_auc']:.4f} "
              f"f1={vm['f1']:.4f} brier={vm['brier']:.4f} fittime={full_fit:.2f}s")

        row = {
            "model": name,
            "family": m["family"],
            "class_weight": str(m["class_weight"]),
            "n_features": len(features),
            **agg,
            **{f"val_{k}": v for k, v in vm.items()},
            "val_train_time_s": float(full_fit),
            "val_pred_time_s": float(full_pred),
        }
        rows.append(row)
        val_curves[name] = (yva, val_prob)

        # save full-train model artifact
        joblib.dump(clf, ARTIFACTS / f"{name}.joblib")

    df = pd.DataFrame(rows)
    df = df.sort_values("val_pr_auc", ascending=False).reset_index(drop=True)
    df.to_csv(REPORTS / "phase3_model_comparison.csv", index=False)
    json.dump(rows, open(REPORTS / "phase3_model_comparison.json", "w"), indent=2)

    # save per-fold detail
    fold_rows = []
    # recompute per-fold detail is embedded above only in memory; re-run quickly is
    # unnecessary - store aggregated CV in main table. Keep JSON schema stable.

    # ---------------- plots ----------------
    # ROC + PR curves on validation (best variant per family to reduce clutter)
    best = df.groupby("family", sort=False).apply(
        lambda g: g.loc[g["val_pr_auc"].idxmax()]
    ).reset_index(drop=True)

    plt.figure(figsize=(8, 6))
    for _, r in best.iterrows():
        y_true, p = val_curves[r["model"]]
        fpr, tpr, _ = roc_curve(y_true, p)
        plt.plot(fpr, tpr, label=f"{r['model']} (AUC={r['val_roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("Phase 3 - Validation ROC curves (best variant per family)")
    plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(REPORTS / "phase3_roc_curves.png", dpi=130); plt.close()

    plt.figure(figsize=(8, 6))
    for _, r in best.iterrows():
        y_true, p = val_curves[r["model"]]
        prec, rec, _ = precision_recall_curve(y_true, p)
        plt.plot(rec, prec, label=f"{r['model']} (AP={r['val_pr_auc']:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Phase 3 - Validation Precision-Recall curves (best variant per family)")
    plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(REPORTS / "phase3_pr_curves.png", dpi=130); plt.close()

    # metric bar chart (all variants)
    fig, ax = plt.subplots(figsize=(11, max(4, 0.4 * len(df))))
    x = np.arange(len(df))
    w = 0.4
    ax.barh(x - w / 2, df["val_pr_auc"], height=w, label="Validation PR-AUC")
    ax.barh(x + w / 2, df["val_roc_auc"], height=w, label="Validation ROC-AUC")
    ax.set_yticks(x); ax.set_yticklabels(df["model"], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("Score")
    ax.set_title("Phase 3 - Model comparison (validation)")
    ax.legend(); plt.tight_layout()
    plt.savefig(REPORTS / "phase3_metric_bars.png", dpi=130); plt.close()

    print("\n================ TOP MODELS (by validation PR-AUC) ================")
    cols = ["model", "val_pr_auc", "val_roc_auc", "val_precision",
            "val_recall", "val_f1", "val_brier", "cv_pr_auc_mean", "cv_pr_auc_std"]
    print(df[cols].to_string(index=False))
    print(f"\nWrote: {REPORTS/'phase3_model_comparison.csv'}")
    print(f"Wrote: {REPORTS/'phase3_model_comparison.json'}")
    print(f"Artifacts: {ARTIFACTS}")


if __name__ == "__main__":
    main()

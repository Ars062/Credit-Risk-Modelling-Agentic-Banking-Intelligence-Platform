#!/usr/bin/env python3
"""Phase 4 - Controlled hyperparameter optimisation (leakage-free, group-aware).

Tunes exactly three Phase 3 candidates with a bounded randomized search:
  A. HistGradientBoostingClassifier (unweighted)
  B. HistGradientBoostingClassifier (balanced)
  C. RandomForestClassifier (unweighted)

Guarantees:
- Reads ONLY data/processed/train.csv (20,989 rows). Validation/test never touched.
- Fold-local preprocessing via Pipeline(ColumnTransformer(StandardScaler, OneHotEncoder)).
- StratifiedGroupKFold(5, shuffle=True, random_state=42) with groups=group_hash,
  precomputed once and reused by every model and every configuration.
- ID / TARGET / group_hash never enter the feature matrix.
- Primary metric: average_precision (PR-AUC). Records ROC-AUC, Brier, precision,
  recall, F1 (threshold 0.5), fit/predict time.
- Saves ONLY best estimators (compressed) - no per-config / per-fold artifacts.
- Does not hide warnings globally; captures and logs them per candidate.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import make_scorer

import joblib

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODELS4 = ROOT / "models" / "phase4"
SEED = 42
THRESHOLD = 0.5
N_SPLITS = 5

REPORTS.mkdir(parents=True, exist_ok=True)
MODELS4.mkdir(parents=True, exist_ok=True)

_LOG_FH = open(REPORTS / "phase4_run.log", "w", encoding="utf-8")


def log(msg: str = "") -> None:
    print(msg)
    _LOG_FH.write(str(msg) + "\n")
    _LOG_FH.flush()


def load_train():
    fl = json.load(open(PROC / "feature_lists.json"))
    target = fl["target_column"]
    id_col = fl["id_column"]
    group = fl["group_hash_column"]
    num = fl["numerical_columns"]
    cat = fl["categorical_columns"]
    meta = set(fl["metadata_columns"])

    train = pd.read_csv(PROC / "train.csv")
    assert len(train) == 20989, f"Unexpected train row count: {len(train)}"

    features = list(num) + list(cat)
    assert id_col not in features and group not in features and target not in features
    assert set(features).isdisjoint(meta)

    X = train[features].copy()
    X[cat] = X[cat].astype(str)  # stateless cast (matches Phase 3)
    y = train[target].to_numpy(dtype=int)
    groups = train[group].to_numpy()
    return features, num, cat, X, y, groups


def make_preprocessor(num, cat):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def scoring_dict():
    return {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "neg_brier": "neg_brier_score",
        "precision": make_scorer(precision_score, zero_division=0,
                                 response_method="predict"),
        "recall": make_scorer(recall_score, zero_division=0,
                              response_method="predict"),
        "f1": make_scorer(f1_score, zero_division=0, response_method="predict"),
    }


def candidate_specs():
    hist_space = {
        "clf__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "clf__max_iter": [150, 250, 350, 500],
        "clf__max_leaf_nodes": [15, 31, 63],
        "clf__max_depth": [None, 5, 8, 12],
        "clf__min_samples_leaf": [10, 20, 30, 50],
        "clf__l2_regularization": [0.0, 0.1, 1.0, 5.0],
    }
    rf_space = {
        "clf__n_estimators": [200, 300, 500],
        "clf__max_depth": [None, 10, 20, 30],
        "clf__min_samples_split": [2, 5, 10, 20],
        "clf__min_samples_leaf": [1, 2, 5, 10],
        "clf__max_features": ["sqrt", "log2", 0.5],
        "clf__bootstrap": [True],
    }
    return [
        {
            "key": "hist_gb_unweighted",
            "label": "HistGradientBoosting (unweighted)",
            "baseline_key": "hist_gb_None",
            "budget": 30,
            "estimator": HistGradientBoostingClassifier(
                max_iter=300, random_state=SEED),
            "space": hist_space,
        },
        {
            "key": "hist_gb_balanced",
            "label": "HistGradientBoosting (balanced)",
            "baseline_key": "hist_gb_balanced",
            "budget": 30,
            "estimator": HistGradientBoostingClassifier(
                max_iter=300, class_weight="balanced", random_state=SEED),
            "space": hist_space,
        },
        {
            "key": "random_forest_unweighted",
            "label": "RandomForest (unweighted)",
            "baseline_key": "random_forest_None",
            "budget": 20,
            "estimator": RandomForestClassifier(
                n_estimators=300, n_jobs=-1, random_state=SEED),
            "space": rf_space,
        },
    ]


def folds_for(X, y, groups):
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return list(sgkf.split(X, y, groups=groups))


def extract_cv_metrics(cvres, best_idx):
    """Pull per-fold and mean/std for all metrics for the best config."""
    metrics = ["average_precision", "roc_auc", "neg_brier", "precision", "recall", "f1"]
    out = {}
    for m in metrics:
        vals = np.array([cvres[f"split{k}_test_{m}"][best_idx] for k in range(N_SPLITS)], float)
        if m == "neg_brier":
            vals = -vals  # convert to positive Brier
            name = "brier"
        else:
            name = m
        out[name] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "folds": [float(v) for v in vals],
        }
    return out


def main():
    t_start = time.time()
    log("=" * 78)
    log("PHASE 4 - Controlled Hyperparameter Optimisation")
    log("=" * 78)

    # ---- environment metadata ----
    import platform
    import sklearn
    import numpy as _np
    import pandas as _pd
    import scipy
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
        "numpy": _np.__version__,
        "pandas": _pd.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
        "cpu": platform.processor() or "AMD Ryzen 7 8845HS",
        "n_cpu_os": len(__import__("os").sched_getaffinity(0)),
    }
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:  # pragma: no cover
        env["torch_error"] = str(e)
    log(f"Environment: {json.dumps(env)}")
    log("Note: sklearn HistGradientBoostingClassifier and RandomForestClassifier are CPU-only;")
    log("      the RTX 4060 is NOT used to accelerate these estimators.")

    features, num, cat, X, y, groups = load_train()
    log(f"\nData: train.csv rows={len(y)} features={len(features)} "
        f"({len(num)} num + {len(cat)} cat) | positive rate={y.mean():.4f} "
        f"| unique groups={len(set(groups))}")

    folds = folds_for(X, y, groups)
    log(f"CV: StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED}), groups=group_hash")
    log(f"Folds precomputed once, reused by all models/configs: {len(folds)} folds")
    for k, (tr, te) in enumerate(folds, 1):
        ov = set(groups[tr]) & set(groups[te])
        assert len(ov) == 0, f"group overlap in fold {k}"
        log(f"  fold {k}: train={len(tr)} test={len(te)} group_overlap={len(ov)} "
            f"test_pos_rate={y[te].mean():.4f}")

    # ---- runtime estimate ----
    log("\nRuntime estimate (from Phase 3 corrected-CV timings):")
    log("  Hist unweighted ~0.24 s/fit, Hist balanced ~2.0 s/fit, RF ~1.0 s/fit (300 trees).")
    log("  Budgets 30/30/20 configs x 5 folds -> approx 8-14 min total on this CPU.")
    log("  Running searches sequentially (n_jobs=1) to avoid memory exhaustion.")

    specs = candidate_specs()
    all_rows = []
    best_models = {}
    candidate_results = {}

    for spec in specs:
        key = spec["key"]
        log("\n" + "=" * 78)
        log(f"CANDIDATE: {spec['label']}  (budget={spec['budget']} configs)")
        log("=" * 78)
        pipe = Pipeline([
            ("prep", make_preprocessor(num, cat)),
            ("clf", spec["estimator"]),
        ])
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=spec["space"],
            n_iter=spec["budget"],
            scoring=scoring_dict(),
            refit="average_precision",
            cv=folds,
            n_jobs=1,
            random_state=SEED,
            error_score=np.nan,
            return_train_score=False,
            verbose=0,
        )
        t0 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            search.fit(X, y)
        elapsed = time.time() - t0
        # Log warnings (do NOT hide them globally).
        if caught:
            log(f"  warnings raised during search: {len(caught)}")
            seen = set()
            for w in caught:
                msg = f"{w.category.__name__}: {w.message}"
                if msg not in seen:
                    seen.add(msg)
                    log(f"    - {msg}")
        else:
            log("  warnings raised during search: 0")

        cvres = search.cv_results_
        n_cfg = len(cvres["params"])
        ap = np.array(cvres["mean_test_average_precision"], float)
        failed = [i for i, v in enumerate(ap) if not np.isfinite(v)]
        log(f"  configs evaluated: {n_cfg} | failed (non-finite AP): {len(failed)} | search time: {elapsed:.1f}s")
        if failed:
            for i in failed:
                log(f"    FAILED config {i}: params={cvres['params'][i]}")

        best_idx = int(np.nanargmax(ap))
        best_params = {k: (v.item() if hasattr(v, "item") else v)
                       for k, v in cvres["params"][best_idx].items()}
        cv_metrics = extract_cv_metrics(cvres, best_idx)
        log(f"  BEST params: {best_params}")
        log(f"  BEST CV average_precision = {cv_metrics['average_precision']['mean']:.5f} "
            f"± {cv_metrics['average_precision']['std']:.5f}")
        log(f"       ROC-AUC={cv_metrics['roc_auc']['mean']:.5f} "
            f"F1={cv_metrics['f1']['mean']:.5f} "
            f"Brier={cv_metrics['brier']['mean']:.5f}")

        # Persist only the best estimator, compressed.
        art_path = MODELS4 / f"{key}.joblib"
        joblib.dump(search.best_estimator_, art_path, compress=3)
        art_size = art_path.stat().st_size
        log(f"  Saved compressed best estimator: {art_path} ({art_size/1e6:.2f} MB)")

        # Assemble search-results rows for all configs.
        for i in range(n_cfg):
            p = {k: (v.item() if hasattr(v, "item") else v)
                 for k, v in cvres["params"][i].items()}
            row = {
                "candidate": key,
                "config_id": i,
                "rank_by_ap": int(cvres["rank_test_average_precision"][i]),
                "params": json.dumps(p, sort_keys=True),
                "mean_ap": float(cvres["mean_test_average_precision"][i]),
                "std_ap": float(cvres["std_test_average_precision"][i]),
                "mean_roc_auc": float(cvres["mean_test_roc_auc"][i]),
                "std_roc_auc": float(cvres["std_test_roc_auc"][i]),
                "mean_brier": float(-cvres["mean_test_neg_brier"][i]),
                "std_brier": float(cvres["std_test_neg_brier"][i]),
                "mean_precision": float(cvres["mean_test_precision"][i]),
                "std_precision": float(cvres["std_test_precision"][i]),
                "mean_recall": float(cvres["mean_test_recall"][i]),
                "std_recall": float(cvres["std_test_recall"][i]),
                "mean_f1": float(cvres["mean_test_f1"][i]),
                "std_f1": float(cvres["std_test_f1"][i]),
                "mean_fit_time_s": float(cvres["mean_fit_time"][i]),
                "std_fit_time_s": float(cvres["std_fit_time"][i]),
                "mean_score_time_s": float(cvres["mean_score_time"][i]),
            }
            for k in range(N_SPLITS):
                row[f"fold{k+1}_ap"] = float(cvres[f"split{k}_test_average_precision"][i])
                row[f"fold{k+1}_roc_auc"] = float(cvres[f"split{k}_test_roc_auc"][i])
            all_rows.append(row)

        candidate_results[key] = {
            "label": spec["label"],
            "baseline_key": spec["baseline_key"],
            "budget": spec["budget"],
            "n_configs_evaluated": n_cfg,
            "failed_configs": [int(i) for i in failed],
            "search_space": spec["space"],
            "best_params": best_params,
            "best_cv_average_precision": cv_metrics["average_precision"]["mean"],
            "cv_metrics": cv_metrics,
            "search_time_s": float(elapsed),
            "mean_fit_time_s": float(cvres["mean_fit_time"][best_idx]),
            "mean_score_time_s": float(cvres["mean_score_time"][best_idx]),
            "artifact": str(art_path.relative_to(ROOT)),
            "artifact_bytes": int(art_size),
        }
        best_models[key] = {
            "label": spec["label"],
            "best_params": best_params,
            "cv_metrics": cv_metrics,
            "artifact": str(art_path.relative_to(ROOT)),
            "artifact_bytes": int(art_size),
        }

    # ---- write search results ----
    df = pd.DataFrame(all_rows)
    # order columns sensibly
    df = df.sort_values(["candidate", "rank_by_ap"]).reset_index(drop=True)
    df.to_csv(REPORTS / "phase4_search_results.csv", index=False)

    # baseline for comparison
    base_json = json.load(open(REPORTS / "phase3_corrected_cv.json"))
    baseline = {r["model"]: r for r in base_json["models"]}
    baseline_per_fold = base_json.get("per_fold", {})

    comparison = {}
    for key, res in candidate_results.items():
        bkey = res["baseline_key"]
        b = baseline[bkey]
        tuned = res["cv_metrics"]
        comparison[key] = {
            "baseline_model": bkey,
            "delta_ap": tuned["average_precision"]["mean"] - b["cv_pr_auc_mean"],
            "delta_roc_auc": tuned["roc_auc"]["mean"] - b["cv_roc_auc_mean"],
            "delta_f1": tuned["f1"]["mean"] - b["cv_f1_mean"],
            "delta_brier": tuned["brier"]["mean"] - b["cv_brier_mean"],
            "baseline": {
                "average_precision": b["cv_pr_auc_mean"], "ap_std": b["cv_pr_auc_std"],
                "roc_auc": b["cv_roc_auc_mean"], "roc_auc_std": b["cv_roc_auc_std"],
                "f1": b["cv_f1_mean"], "f1_std": b["cv_f1_std"],
                "brier": b["cv_brier_mean"], "brier_std": b["cv_brier_std"],
                "precision": b["cv_precision_mean"], "recall": b["cv_recall_mean"],
            },
            "tuned": {k: v["mean"] for k, v in tuned.items()},
        }

    results_json = {
        "phase": 4,
        "primary_metric": "average_precision",
        "threshold_for_prf": THRESHOLD,
        "cv": f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED})",
        "data": "data/processed/train.csv only (validation/test not used)",
        "environment": env,
        "total_wall_time_s": float(time.time() - t_start),
        "candidates": candidate_results,
        "baseline_comparison": comparison,
    }
    json.dump(results_json, open(REPORTS / "phase4_search_results.json", "w"), indent=2)
    json.dump({
        "phase": 4,
        "note": "Best tuned estimator per candidate (compressed). No per-config artifacts saved.",
        "models": best_models,
    }, open(REPORTS / "phase4_best_models.json", "w"), indent=2)

    # ---- plots ----
    # 1) Per-fold PR-AUC: baseline vs tuned
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (key, res) in zip(axes, candidate_results.items()):
        bkey = res["baseline_key"]
        tuned_folds = res["cv_metrics"]["average_precision"]["folds"]
        base_folds = [f["pr_auc"] for f in baseline_per_fold.get(bkey, [])]
        x = np.arange(1, len(tuned_folds) + 1)
        if base_folds:
            ax.plot(x, base_folds, "o--", label="Phase 3 baseline", color="#888")
        ax.plot(x, tuned_folds, "o-", label="Phase 4 tuned", color="#1f77b4")
        ax.set_title(res["label"], fontsize=9)
        ax.set_xlabel("Fold"); ax.set_ylabel("PR-AUC (average precision)")
        ax.set_ylim(0.4, 0.62); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.suptitle("Phase 4 - Per-fold CV PR-AUC: baseline vs tuned", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(REPORTS / "phase4_cv_comparison.png", dpi=130); plt.close(fig)

    # 2) Metric comparison bars: baseline vs tuned
    metrics = [("average_precision", "PR-AUC"), ("roc_auc", "ROC-AUC"),
               ("f1", "F1 (t=0.5)"), ("brier", "Brier (lower=better)")]
    labels = [res["label"].replace(" (", "\n(") for res in candidate_results.values()]
    keys = list(candidate_results.keys())
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.4))
    for ax, (mname, mlabel) in zip(axes, metrics):
        base_vals = [comparison[k]["baseline"][mname] for k in keys]
        tune_vals = [comparison[k]["tuned"][mname] for k in keys]
        x = np.arange(len(keys)); w = 0.38
        ax.bar(x - w/2, base_vals, w, label="Baseline", color="#999")
        ax.bar(x + w/2, tune_vals, w, label="Tuned", color="#1f77b4")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(mlabel, fontsize=9); ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=7)
        if mname != "brier":
            ax.set_ylim(0.4, max(max(base_vals), max(tune_vals)) * 1.12)
    fig.suptitle("Phase 4 - Baseline vs tuned CV metrics (mean over 5 folds)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(REPORTS / "phase4_metric_comparison.png", dpi=130); plt.close(fig)

    # ---- summary log ----
    log("\n" + "=" * 78)
    log("SUMMARY - baseline vs tuned (CV means)")
    log("=" * 78)
    for key, c in comparison.items():
        log(f"{candidate_results[key]['label']}:")
        log(f"   AP    baseline={c['baseline']['average_precision']:.5f} -> tuned={c['tuned']['average_precision']:.5f} (Δ={c['delta_ap']:+.5f})")
        log(f"   ROC   baseline={c['baseline']['roc_auc']:.5f} -> tuned={c['tuned']['roc_auc']:.5f} (Δ={c['delta_roc_auc']:+.5f})")
        log(f"   F1    baseline={c['baseline']['f1']:.5f} -> tuned={c['tuned']['f1']:.5f} (Δ={c['delta_f1']:+.5f})")
        log(f"   Brier baseline={c['baseline']['brier']:.5f} -> tuned={c['tuned']['brier']:.5f} (Δ={c['delta_brier']:+.5f})")
    log(f"\nTotal wall time: {time.time()-t_start:.1f}s")
    log("Wrote phase4_search_results.csv/.json, phase4_best_models.json, 2 PNGs.")

    _LOG_FH.close()


if __name__ == "__main__":
    main()

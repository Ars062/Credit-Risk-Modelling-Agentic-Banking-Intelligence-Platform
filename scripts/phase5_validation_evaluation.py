#!/usr/bin/env python3
"""Phase 5 - Validation evaluation (pre-test gate).

Evaluates the three Phase 4 tuned pipelines on the held-out validation
partition only. This is NOT hyperparameter tuning and NOT test-set
evaluation (the test partition is intentionally absent from the transfer
and is never referenced here).

- Loads the saved Phase 4 pipelines (already fitted on train only).
- Applies each pipeline to the RAW validation.csv (42 numeric + 9 categorical),
  so preprocessing is the pipeline's own train-fitted transformer.
- Reports threshold-free ranking metrics (ROC-AUC, PR-AUC/AP, Brier) plus
  precision/recall/F1/confusion at threshold 0.5.
- Adds calibration (reliability + ECE) and a threshold sensitivity analysis.
- Compares tuned models against (a) their Phase 3 default-hyperparameter
  validation metrics and (b) their Phase 4 CV means.
No global warning suppression; no files outside reports/docs are modified.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "models" / "phase4"
REPORTS.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5
LOG_PATH = REPORTS / "phase5_run.log"

# Candidate order kept stable across reports/plots.
CANDIDATES = {
    "hist_gb_unweighted": {
        "label": "HistGradientBoosting (unweighted)",
        "baseline_key": "hist_gb_None",
    },
    "hist_gb_balanced": {
        "label": "HistGradientBoosting (balanced)",
        "baseline_key": "hist_gb_balanced",
    },
    "random_forest_unweighted": {
        "label": "RandomForest (unweighted)",
        "baseline_key": "random_forest_None",
    },
}
ORDER = ["hist_gb_unweighted", "hist_gb_balanced", "random_forest_unweighted"]
COLORS = {
    "hist_gb_unweighted": "#1f77b4",
    "hist_gb_balanced": "#2ca02c",
    "random_forest_unweighted": "#d62728",
}


def log(msg: str = "") -> None:
    print(msg)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def compute_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict:
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "predicted_positive_rate": float(y_pred.mean()),
    }


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000,
                 seed: int = 42) -> dict:
    """Row-bootstrap 95% CIs for PR-AUC and ROC-AUC (validation groups are ~unique)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aps, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy, pp = y_true[idx], y_prob[idx]
        if yy.min() == yy.max():
            continue
        aps.append(float(average_precision_score(yy, pp)))
        aucs.append(float(roc_auc_score(yy, pp)))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {
        "n_boot": int(n_boot),
        "seed": seed,
        "pr_auc_ci95": q(aps),
        "roc_auc_ci95": q(aucs),
        "pr_auc_std": float(np.std(aps)),
        "roc_auc_std": float(np.std(aucs)),
    }


def calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """Equal-width reliability bins in [0, 1]."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt == 0:
            rows.append(
                {
                    "bin": b,
                    "lower": float(edges[b]),
                    "upper": float(edges[b + 1]),
                    "n": 0,
                    "mean_pred": None,
                    "frac_positive": None,
                }
            )
            continue
        mean_pred = float(y_prob[m].mean())
        frac_pos = float(y_true[m].mean())
        ece += (cnt / n) * abs(frac_pos - mean_pred)
        rows.append(
            {
                "bin": b,
                "lower": float(edges[b]),
                "upper": float(edges[b + 1]),
                "n": cnt,
                "mean_pred": mean_pred,
                "frac_positive": frac_pos,
            }
        )
    return {"bins": rows, "ece": float(ece), "n_bins": n_bins}


def main() -> None:
    # ---- fresh log -------------------------------------------------------
    LOG_PATH.write_text("", encoding="utf-8")
    t_start = time.perf_counter()

    log("=" * 78)
    log("PHASE 5 - Validation evaluation (pre-test gate)")
    log("=" * 78)

    # ---- data + feature contract ----------------------------------------
    fl = json.load(open(PROC / "feature_lists.json", encoding="utf-8"))
    num = fl["numerical_columns"]
    cat = fl["categorical_columns"]
    target = fl["target_column"]
    id_col = fl["id_column"]
    group = fl["group_hash_column"]
    meta = set(fl["metadata_columns"])
    features = list(num) + list(cat)

    assert id_col not in features and group not in features and target not in features
    assert set(features).isdisjoint(meta)

    test_present = (PROC / "test.csv").exists()
    log(f"Test partition present in workspace: {test_present} (must be False; never read)")
    assert not test_present, "Test partition must not be present/used in this phase."

    val = pd.read_csv(PROC / "validation.csv")
    assert len(val) == 4500, f"Unexpected validation row count: {len(val)}"
    assert int(val[target].sum()) == 996, "Unexpected validation positives."

    Xva = val[features].copy()
    Xva[cat] = Xva[cat].astype(str)
    yva = val[target].to_numpy(dtype=int)
    gva = val[group].to_numpy()

    # group-disjointness vs train (protection check; does not fit anything)
    train_groups = set(pd.read_csv(PROC / "train.csv", usecols=[group])[group].astype(str))
    val_groups = set(pd.Series(gva).astype(str))
    overlap = train_groups & val_groups
    assert len(overlap) == 0, f"train/validation group overlap: {len(overlap)}"

    pos = int(yva.sum())
    neg = int(len(yva) - pos)
    log(
        f"Validation: rows={len(val)} features={len(features)} "
        f"(42 num + 9 cat) positives={pos} negatives={neg} "
        f"rate={yva.mean():.4f} unique_groups={len(val_groups)}"
    )
    log(f"Group overlap train<->validation: {len(overlap)} (must be 0)")
    log("Preprocessing: each saved Pipeline applies its own train-fitted "
        "StandardScaler + OneHotEncoder(handle_unknown='ignore').")

    # ---- reference tables ----------------------------------------------
    p3 = pd.read_csv(REPORTS / "phase3_model_comparison.csv").set_index("model")
    p4 = json.load(open(REPORTS / "phase4_search_results.json", encoding="utf-8"))

    # ---- evaluate -------------------------------------------------------
    val_prob: dict[str, np.ndarray] = {}
    results: dict[str, dict] = {}
    threshold_rows = []
    thr_grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    recall_targets = [0.50, 0.55, 0.60, 0.65, 0.70]

    for key in ORDER:
        label = CANDIDATES[key]["label"]
        base_key = CANDIDATES[key]["baseline_key"]
        log("")
        log("=" * 78)
        log(f"CANDIDATE: {label}  ({key})")
        log("=" * 78)

        model = joblib.load(ARTIFACTS / f"{key}.joblib")
        assert list(model.named_steps.keys()) == ["prep", "clf"], "unexpected pipeline steps"
        t0 = time.perf_counter()
        prob = model.predict_proba(Xva)[:, 1]
        pred_time = time.perf_counter() - t0
        assert len(prob) == len(yva) and np.all(np.isfinite(prob))
        val_prob[key] = prob

        m = compute_at_threshold(yva, prob, THRESHOLD)
        cal = calibration_bins(yva, prob, 10)
        boot = bootstrap_ci(yva, prob, n_boot=1000, seed=42)

        # Phase 3 validation (default hyperparameters) reference
        if base_key in p3.index:
            p3_ref = {
                "model": base_key,
                "roc_auc": float(p3.loc[base_key, "val_roc_auc"]),
                "pr_auc": float(p3.loc[base_key, "val_pr_auc"]),
                "precision": float(p3.loc[base_key, "val_precision"]),
                "recall": float(p3.loc[base_key, "val_recall"]),
                "f1": float(p3.loc[base_key, "val_f1"]),
                "brier": float(p3.loc[base_key, "val_brier"]),
            }
        else:
            p3_ref = None

        # Phase 4 CV reference
        cv = p4["candidates"][key]["cv_metrics"]
        cv_ref = {k: {"mean": cv[k]["mean"], "std": cv[k]["std"]} for k in cv}

        # threshold sweep
        for thr in thr_grid:
            row = compute_at_threshold(yva, prob, float(thr))
            row["model"] = key
            threshold_rows.append(row)

        tdf = pd.DataFrame([r for r in threshold_rows if r["model"] == key])
        best_f1_idx = tdf["f1"].idxmax()
        best_f1_row = tdf.loc[best_f1_idx].to_dict()

        recall_thresholds = {}
        for tgt in recall_targets:
            eligible = tdf[tdf["recall"] >= tgt]
            if len(eligible) == 0:
                recall_thresholds[str(tgt)] = None
            else:
                # highest threshold meeting the recall target -> best precision
                r = eligible.loc[eligible["threshold"].idxmax()]
                recall_thresholds[str(tgt)] = {
                    "threshold": float(r["threshold"]),
                    "precision": float(r["precision"]),
                    "recall": float(r["recall"]),
                    "f1": float(r["f1"]),
                }

        results[key] = {
            "label": label,
            "baseline_key": base_key,
            "n_rows": int(len(yva)),
            "positives": pos,
            "negatives": neg,
            "predict_time_s": float(pred_time),
            "metrics_at_0_5": m,
            "calibration": cal,
            "bootstrap_ci": boot,
            "phase3_validation_reference": p3_ref,
            "phase4_cv_reference": cv_ref,
            "best_f1_threshold": {
                "threshold": float(best_f1_row["threshold"]),
                "precision": float(best_f1_row["precision"]),
                "recall": float(best_f1_row["recall"]),
                "f1": float(best_f1_row["f1"]),
                "tp": int(best_f1_row["tp"]),
                "fp": int(best_f1_row["fp"]),
                "tn": int(best_f1_row["tn"]),
                "fn": int(best_f1_row["fn"]),
            },
            "recall_target_thresholds": recall_thresholds,
        }

        log(
            f"  @0.50: ROC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} "
            f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"Brier={m['brier']:.4f}"
        )
        log(
            f"  confusion@0.50: TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']} "
            f"| ECE={cal['ece']:.4f} | pred_time={pred_time:.3f}s"
        )
        log(
            f"  95% bootstrap CI (1000): PR-AUC [{boot['pr_auc_ci95'][0]:.4f}, "
            f"{boot['pr_auc_ci95'][1]:.4f}]  ROC-AUC "
            f"[{boot['roc_auc_ci95'][0]:.4f}, {boot['roc_auc_ci95'][1]:.4f}]"
        )
        if p3_ref is not None:
            log(
                f"  vs Phase 3 val ({base_key}): "
                f"dPR={m['pr_auc'] - p3_ref['pr_auc']:+.4f} "
                f"dROC={m['roc_auc'] - p3_ref['roc_auc']:+.4f} "
                f"dF1={m['f1'] - p3_ref['f1']:+.4f} "
                f"dBrier={m['brier'] - p3_ref['brier']:+.4f}"
            )
        log(
            f"  vs Phase 4 CV: dPR={m['pr_auc'] - cv['average_precision']['mean']:+.4f} "
            f"dROC={m['roc_auc'] - cv['roc_auc']['mean']:+.4f} "
            f"dBrier={m['brier'] - cv['brier']['mean']:+.4f}"
        )
        log(
            f"  best-F1 threshold={best_f1_row['threshold']:.2f} "
            f"(F1={best_f1_row['f1']:.4f} P={best_f1_row['precision']:.4f} "
            f"R={best_f1_row['recall']:.4f})"
        )

    # ---- head-to-head ranking ------------------------------------------
    ranking = sorted(
        ((k, results[k]["metrics_at_0_5"]["pr_auc"]) for k in ORDER),
        key=lambda x: x[1],
        reverse=True,
    )
    log("")
    log("=" * 78)
    log("HEAD-TO-HEAD (validation, threshold-free)")
    log("=" * 78)
    for rank, (k, ap) in enumerate(ranking, 1):
        m = results[k]["metrics_at_0_5"]
        log(
            f"  {rank}. {results[k]['label']:38s} "
            f"PR-AUC={ap:.4f} ROC={m['roc_auc']:.4f} Brier={m['brier']:.4f} F1@0.5={m['f1']:.4f}"
        )

    # ---- write CSV/JSON ------------------------------------------------
    table_rows = []
    for k in ORDER:
        r = results[k]
        m = r["metrics_at_0_5"]
        p3r = r["phase3_validation_reference"]
        cv = r["phase4_cv_reference"]
        table_rows.append(
            {
                "model": k,
                "label": r["label"],
                "n_validation": r["n_rows"],
                "positives": r["positives"],
                "negatives": r["negatives"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "pr_auc_ci_low": r["bootstrap_ci"]["pr_auc_ci95"][0],
                "pr_auc_ci_high": r["bootstrap_ci"]["pr_auc_ci95"][1],
                "roc_auc_ci_low": r["bootstrap_ci"]["roc_auc_ci95"][0],
                "roc_auc_ci_high": r["bootstrap_ci"]["roc_auc_ci95"][1],
                "precision_0.5": m["precision"],
                "recall_0.5": m["recall"],
                "f1_0.5": m["f1"],
                "brier": m["brier"],
                "tp": m["tp"],
                "fp": m["fp"],
                "tn": m["tn"],
                "fn": m["fn"],
                "ece": r["calibration"]["ece"],
                "predict_time_s": r["predict_time_s"],
                "best_f1_threshold": r["best_f1_threshold"]["threshold"],
                "best_f1": r["best_f1_threshold"]["f1"],
                "phase3_pr_auc": None if p3r is None else p3r["pr_auc"],
                "delta_pr_vs_phase3": None if p3r is None else m["pr_auc"] - p3r["pr_auc"],
                "delta_roc_vs_phase3": None if p3r is None else m["roc_auc"] - p3r["roc_auc"],
                "delta_f1_vs_phase3": None if p3r is None else m["f1"] - p3r["f1"],
                "delta_brier_vs_phase3": None if p3r is None else m["brier"] - p3r["brier"],
                "cv_pr_auc_mean": cv["average_precision"]["mean"],
                "cv_pr_auc_std": cv["average_precision"]["std"],
                "gap_pr_val_minus_cv": m["pr_auc"] - cv["average_precision"]["mean"],
                "cv_brier_mean": cv["brier"]["mean"],
                "gap_brier_val_minus_cv": m["brier"] - cv["brier"]["mean"],
            }
        )
    table = pd.DataFrame(table_rows)
    table.to_csv(REPORTS / "phase5_validation_metrics.csv", index=False)

    thr_df = pd.DataFrame(threshold_rows)
    thr_df = thr_df[
        ["model", "threshold", "roc_auc", "pr_auc", "precision", "recall", "f1",
         "tp", "fp", "tn", "fn", "predicted_positive_rate"]
    ]
    thr_df.to_csv(REPORTS / "phase5_threshold_analysis.csv", index=False)

    payload = {
        "phase": 5,
        "purpose": "validation evaluation (pre-test gate); test untouched and absent",
        "data": {
            "file": "data/processed/validation.csv (raw)",
            "rows": int(len(yva)),
            "positives": pos,
            "negatives": neg,
            "positive_rate": float(yva.mean()),
            "unique_groups": int(len(val_groups)),
            "group_overlap_with_train": int(len(overlap)),
            "test_partition_present": bool(test_present),
            "n_features": int(len(features)),
        },
        "threshold_for_prf": THRESHOLD,
        "candidates": results,
        "ranking_by_validation_pr_auc": [k for k, _ in ranking],
    }
    json.dump(payload, open(REPORTS / "phase5_validation_metrics.json", "w", encoding="utf-8"),
              indent=2)

    # ---- plots ---------------------------------------------------------
    # ROC
    plt.figure(figsize=(8, 6))
    for k in ORDER:
        fpr, tpr, _ = roc_curve(yva, val_prob[k])
        plt.plot(fpr, tpr, color=COLORS[k],
                 label=f"{results[k]['label']} (AUC={results[k]['metrics_at_0_5']['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Phase 5 - Validation ROC curves (tuned models)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORTS / "phase5_roc_curves.png", dpi=130)
    plt.close()

    # PR
    plt.figure(figsize=(8, 6))
    for k in ORDER:
        prec, rec, _ = precision_recall_curve(yva, val_prob[k])
        plt.plot(rec, prec, color=COLORS[k],
                 label=f"{results[k]['label']} (AP={results[k]['metrics_at_0_5']['pr_auc']:.3f})")
    plt.axhline(yva.mean(), color="grey", ls=":", lw=1,
                label=f"baseline={yva.mean():.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Phase 5 - Validation Precision-Recall curves (tuned models)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORTS / "phase5_pr_curves.png", dpi=130)
    plt.close()

    # Calibration
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    for ax, k in zip(axes, ORDER):
        cal = results[k]["calibration"]
        xs = [b["mean_pred"] for b in cal["bins"] if b["n"] > 0]
        ys = [b["frac_positive"] for b in cal["bins"] if b["n"] > 0]
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.plot(xs, ys, "o-", color=COLORS[k], ms=4)
        ax.set_title(f"{results[k]['label']}\nECE={cal['ece']:.3f}", fontsize=9)
        ax.set_xlabel("Mean predicted probability")
    axes[0].set_ylabel("Observed default rate")
    fig.suptitle("Phase 5 - Validation calibration (10 equal-width bins)")
    fig.tight_layout()
    fig.savefig(REPORTS / "phase5_calibration.png", dpi=130)
    plt.close(fig)

    # Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, k in zip(axes, ORDER):
        m = results[k]["metrics_at_0_5"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        im = ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(f"{results[k]['label']}\n@0.50", fontsize=9)
    fig.suptitle("Phase 5 - Validation confusion matrices")
    fig.tight_layout()
    fig.savefig(REPORTS / "phase5_confusion_matrices.png", dpi=130)
    plt.close(fig)

    # Threshold analysis (F1 and recall/precision vs threshold)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for k in ORDER:
        t = thr_df[thr_df["model"] == k]
        axes[0].plot(t["threshold"], t["f1"], color=COLORS[k],
                     label=results[k]["label"])
        axes[0].plot(t["threshold"], t["recall"], color=COLORS[k], ls="--", alpha=0.7)
        axes[1].plot(t["threshold"], t["precision"], color=COLORS[k],
                     label=results[k]["label"])
    axes[0].set_title("F1 (solid) and Recall (dashed) vs threshold")
    axes[1].set_title("Precision vs threshold")
    for ax in axes:
        ax.axvline(THRESHOLD, color="grey", ls=":", lw=1)
        ax.set_xlabel("Decision threshold")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.suptitle("Phase 5 - Validation threshold sensitivity")
    fig.tight_layout()
    fig.savefig(REPORTS / "phase5_threshold_analysis.png", dpi=130)
    plt.close(fig)

    total = time.perf_counter() - t_start
    log("")
    log(f"Wrote phase5_validation_metrics.csv/.json, phase5_threshold_analysis.csv, "
        f"5 PNGs. Total wall time: {total:.2f}s")
    log("Test partition never read. No tuning performed.")


if __name__ == "__main__":
    main()

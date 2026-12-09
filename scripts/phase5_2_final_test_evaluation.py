#!/usr/bin/env python
"""
Phase 5.2 - FINAL HELD-OUT TEST EVALUATION (one-time).

Frozen model : models/phase4/hist_gb_unweighted.joblib
Frozen threshold : 0.29
Primary metric : Average Precision (PR-AUC)

This script:
  * re-runs all pre-evaluation integrity checks and STOPS on any failure;
  * loads the already-fitted pipeline and calls predict_proba ONLY (no fit);
  * scores the entire held-out test partition exactly once;
  * computes metrics, group-aware bootstrap CIs, plots and persisted evidence.

No retraining, no tuning, no recalibration, no threshold search, no model
selection, no modification of any existing artifact.
"""

import os, sys, json, hashlib, platform, warnings, traceback
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib
import sklearn
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)

# ----------------------------------------------------------------------------
# Frozen constants / expected integrity values
# ----------------------------------------------------------------------------
ROOT = Path("/home/abdur/industrial_ai/ai -banking/credit-risk-agentic-banking")
TEST_CSV = ROOT / "data/processed/test.csv"
TRAIN_CSV = ROOT / "data/processed/train.csv"
VAL_CSV = ROOT / "data/processed/validation.csv"
FEATURES_JSON = ROOT / "data/processed/feature_lists.json"
MODEL_PATH = ROOT / "models/phase4/hist_gb_unweighted.joblib"
VERIF_REPORT = ROOT / "reports/phase5_2_test_transfer_verification.txt"

EXPECTED = {
    "test_sha256": "8de8df3e15a5298acb634ac0975e7e1748495917cde1935a4857cc46b03e8ed3",
    "test_rows": 4511,
    "test_cols": 54,
    "test_pos": 998,
    "test_neg": 3513,
    "test_groups": 4492,
    "model_sha256": "1ad74711d7caf192521ed2c48fef1cc6b42c0d17a79ef8c546deb27a71ccd1f6",
    "model_md5": "4c856f3a339398b66219f2afc007fab7",
    "model_bytes": 124126,
    "train_md5": "3afc4ca2f92380edc3c67bc7bcb9bcc0",
    "val_md5": "95546464692ed8a52ef7e0020e2db24d",
    "features_md5": "83529c2595ad34b08a5c5530b00a17fa",
}
THRESHOLD = 0.29
SEED = 42
N_BOOT = 1000
N_BINS = 10
TARGET = "default payment next month"

OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)
LOG_PATH = OUT / "phase5_2_run.log"

_log_fh = open(LOG_PATH, "w")
def log(msg=""):
    print(msg)
    _log_fh.write(msg + "\n")
    _log_fh.flush()

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def ece_equal_width(y, p, n_bins=N_BINS):
    """ECE with n equal-width bins on [0,1] (same documented method as Phase 5)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    n = len(y)
    ece = 0.0
    bins = []
    for b in range(n_bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt == 0:
            bins.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]),
                         "n": 0, "mean_prob": None, "frac_pos": None, "gap": None})
            continue
        mp = float(p[m].mean())
        fp = float(y[m].mean())
        gap = abs(fp - mp)
        ece += (cnt / n) * gap
        bins.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]),
                     "n": cnt, "mean_prob": mp, "frac_pos": fp, "gap": float(gap)})
    return float(ece), bins

# ----------------------------------------------------------------------------
precheck_failures = []
def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    log(f"  [{status}] {name}" + (f"  :: {detail}" if detail else ""))
    if not ok:
        precheck_failures.append(name)
    return ok

try:
    log("=" * 78)
    log("PHASE 5.2 - FINAL HELD-OUT TEST EVALUATION (ONE-TIME)")
    log("=" * 78)
    log(f"Timestamp (UTC): {datetime.now(timezone.utc).isoformat()}")
    log(f"Project root   : {ROOT}")
    log(f"Mode           : single scoring of the held-out test partition; "
        f"predict_proba only; NO fit/refit/tuning/calibration/threshold search.")
    log("")

    # ------------------------------------------------------------------
    # 1. PRE-EVALUATION CHECKS (must all pass before loading the model)
    # ------------------------------------------------------------------
    log("-" * 78)
    log("1. PRE-EVALUATION CHECKS")
    log("-" * 78)

    # 1a. Read the transfer verification report
    vr = VERIF_REPORT.read_text()
    check("Transfer verification report exists & reports PASS",
          VERIF_REPORT.exists() and "OVERALL RESULT: PASS" in vr,
          f"{VERIF_REPORT} ({len(vr)} chars)")

    # 1b. Test CSV SHA-256 (+ size)
    test_sha = sha256_file(TEST_CSV)
    test_bytes = TEST_CSV.stat().st_size
    check("Test CSV SHA-256 == expected", test_sha == EXPECTED["test_sha256"], test_sha)
    check("Test CSV size (bytes) > 0", test_bytes > 0, f"{test_bytes} bytes")

    # 1c. Model artifact SHA-256 + MD5 (BEFORE loading)
    model_sha = sha256_file(MODEL_PATH)
    model_md5 = md5_file(MODEL_PATH)
    model_bytes = MODEL_PATH.stat().st_size
    check("Model artifact SHA-256 == frozen hash",
          model_sha == EXPECTED["model_sha256"], model_sha)
    check("Model artifact MD5 == frozen hash (verification report)",
          model_md5 == EXPECTED["model_md5"], model_md5)
    check("Model artifact size == frozen size",
          model_bytes == EXPECTED["model_bytes"], f"{model_bytes} bytes")

    # 1d. Train/validation/feature-list integrity (MD5)
    train_md5 = md5_file(TRAIN_CSV)
    val_md5 = md5_file(VAL_CSV)
    feat_md5 = md5_file(FEATURES_JSON)
    check("train.csv MD5 unchanged", train_md5 == EXPECTED["train_md5"], train_md5)
    check("validation.csv MD5 unchanged", val_md5 == EXPECTED["val_md5"], val_md5)
    check("feature_lists.json MD5 unchanged", feat_md5 == EXPECTED["features_md5"], feat_md5)

    # 1e. Load data + partitions
    te = pd.read_csv(TEST_CSV)
    tr = pd.read_csv(TRAIN_CSV)
    va = pd.read_csv(VAL_CSV)
    feat = json.loads(FEATURES_JSON.read_text())
    num_cols = feat["numerical_columns"]
    cat_cols = feat["categorical_columns"]
    meta_cols = feat["metadata_columns"]

    # 1f. Test shape / target / groups / missing
    shape_ok = (te.shape[0] == EXPECTED["test_rows"] and te.shape[1] == EXPECTED["test_cols"])
    check("Test shape == 4,511 x 54", shape_ok, f"{te.shape}")
    pos = int((te[TARGET] == 1).sum())
    neg = int((te[TARGET] == 0).sum())
    check("Test TARGET=1 count == 998", pos == EXPECTED["test_pos"], str(pos))
    check("Test TARGET=0 count == 3,513", neg == EXPECTED["test_neg"], str(neg))
    check("Test target values == {0,1}", set(te[TARGET].unique().tolist()) == {0, 1},
          str(sorted(te[TARGET].unique().tolist())))
    n_groups = int(te["group_hash"].nunique())
    check("Test unique group_hash == 4,492", n_groups == EXPECTED["test_groups"], str(n_groups))
    check("Test missing cells == 0", int(te.isna().sum().sum()) == 0,
          str(int(te.isna().sum().sum())))
    check("Test unique ID == 4,511", int(te["ID"].nunique()) == EXPECTED["test_rows"],
          str(int(te["ID"].nunique())))

    # 1g. Schema compatibility
    cols_ok = (list(te.columns) == list(tr.columns) == list(va.columns))
    check("Column order identical across train/val/test", cols_ok)
    check("Required contract columns present (ID/TARGET/group_hash)",
          all(c in te.columns for c in ["ID", TARGET, "group_hash"]) and
          all(c in te.columns for c in num_cols + cat_cols))
    check("Feature contract: 42 num + 9 cat + 3 meta",
          len(num_cols) == 42 and len(cat_cols) == 9 and len(meta_cols) == 3,
          f"{len(num_cols)}/{len(cat_cols)}/{len(meta_cols)}")

    # 1h. Zero group overlap
    g_te = set(te["group_hash"].astype(str))
    g_tr = set(tr["group_hash"].astype(str))
    g_va = set(va["group_hash"].astype(str))
    ov_tr = len(g_te & g_tr)
    ov_va = len(g_te & g_va)
    check("Zero group_hash overlap test vs train", ov_tr == 0, str(ov_tr))
    check("Zero group_hash overlap test vs validation", ov_va == 0, str(ov_va))

    # 1i. Environment + seed + script hash
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }
    script_sha = sha256_file(Path(__file__).resolve())
    log(f"  Environment: {json.dumps(env)}")
    log(f"  Random seed: {SEED} (numpy default_rng; 1,000 group-bootstrap replicates)")
    log(f"  Evaluation script SHA-256: {script_sha}")
    log(f"  Script path: {Path(__file__).resolve()}")

    if precheck_failures:
        log("")
        log(f"PRE-EVALUATION FAILED: {precheck_failures}")
        log("STOPPING. Model not loaded; test not scored.")
        _log_fh.close()
        sys.exit(2)

    log("")
    log("ALL PRE-EVALUATION CHECKS PASSED -> proceeding to one-time scoring.")

    # ------------------------------------------------------------------
    # 2. LOAD FROZEN PIPELINE (load only; no fit)
    # ------------------------------------------------------------------
    log("")
    log("-" * 78)
    log("2. FROZEN MODEL (load-only)")
    log("-" * 78)
    pipe = joblib.load(MODEL_PATH)
    log(f"  Pipeline type : {type(pipe).__name__}")
    log(f"  Steps         : {list(pipe.named_steps.keys())}")
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    log(f"  Preprocessors : {[t[0] for t in prep.transformers]}")
    log(f"  Classifier    : {type(clf).__name__}")
    log(f"  Classifier params: {json.dumps(clf.get_params(), default=str)}")
    classes = list(getattr(clf, "classes_", []))
    log(f"  classes_      : {classes}")
    if classes != [0, 1]:
        raise RuntimeError(f"Unexpected clf.classes_={classes}; expected [0,1]")

    # ------------------------------------------------------------------
    # 3. ONCE-ONLY SCORING (raw test -> fitted pipeline -> probabilities)
    # ------------------------------------------------------------------
    log("")
    log("-" * 78)
    log("3. HELD-OUT TEST SCORING (single pass)")
    log("-" * 78)
    X = te[num_cols + cat_cols].copy()
    X[cat_cols] = X[cat_cols].astype(str)          # training-consistent dtype, no fit
    y = te[TARGET].to_numpy().astype(int)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        proba = pipe.predict_proba(X)[:, 1].astype(float)
    warn_msgs = [str(w.message) for w in caught]
    log(f"  Scored rows   : {len(proba)}")
    log(f"  proba finite  : {bool(np.all(np.isfinite(proba)))}")
    log(f"  proba range   : [{proba.min():.6f}, {proba.max():.6f}]")
    log(f"  Warnings during scoring: {len(warn_msgs)}")
    for w in warn_msgs:
        log(f"    ! {w}")
    if not np.all(np.isfinite(proba)):
        raise RuntimeError("Non-finite probabilities produced")

    pred = (proba >= THRESHOLD).astype(int)

    # ------------------------------------------------------------------
    # 4. METRICS
    # ------------------------------------------------------------------
    log("")
    log("-" * 78)
    log("4. METRICS (threshold = 0.29)")
    log("-" * 78)
    ap = float(average_precision_score(y, proba))
    roc = float(roc_auc_score(y, proba))
    brier = float(brier_score_loss(y, proba))
    ece, bins = ece_equal_width(y, proba, N_BINS)
    prec = float(precision_score(y, pred, zero_division=0))
    rec = float(recall_score(y, pred, zero_division=0))
    f1 = float(f1_score(y, pred, zero_division=0))
    acc = float(accuracy_score(y, pred))
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    rep = classification_report(y, pred, labels=[0, 1],
                                target_names=["non-default (0)", "default (1)"],
                                zero_division=0, output_dict=True)

    log(f"  Average Precision (PR-AUC) : {ap:.6f}   <-- PRIMARY")
    log(f"  ROC-AUC                    : {roc:.6f}")
    log(f"  Brier score                : {brier:.6f}")
    log(f"  ECE (10 equal-width bins)  : {ece:.6f}")
    log(f"  Precision @0.29            : {prec:.6f}")
    log(f"  Recall @0.29               : {rec:.6f}")
    log(f"  F1 @0.29                   : {f1:.6f}")
    log(f"  Accuracy @0.29             : {acc:.6f}")
    log(f"  Confusion: TN={tn} FP={fp} FN={fn} TP={tp}")
    log("  Classification report:")
    for line in classification_report(y, pred, labels=[0, 1],
                                      target_names=["non-default (0)", "default (1)"],
                                      zero_division=0).splitlines():
        log("    " + line)

    # ------------------------------------------------------------------
    # 5. GROUP-AWARE BOOTSTRAP 95% CIs
    # ------------------------------------------------------------------
    log("")
    log("-" * 78)
    log("5. GROUP-AWARE BOOTSTRAP (groups resampled; all rows of a group kept)")
    log("-" * 78)
    g_arr = te["group_hash"].astype(str).to_numpy()
    idx_by_group = {}
    for i, g in enumerate(g_arr):
        idx_by_group.setdefault(g, []).append(i)
    groups_sorted = sorted(idx_by_group.keys())
    groups_np = np.array(groups_sorted, dtype=object)
    idx_arrays = [np.asarray(idx_by_group[g], dtype=np.int64) for g in groups_sorted]
    log(f"  Groups: {len(groups_sorted)} | rows: {len(g_arr)} | replicates: {N_BOOT} | seed: {SEED}")

    rng = np.random.default_rng(SEED)
    ap_b, roc_b, brier_b = [], [], []
    inv_ap = inv_roc = 0
    for b in range(N_BOOT):
        picks = rng.integers(0, len(groups_np), size=len(groups_np))
        idx = np.concatenate([idx_arrays[k] for k in picks])
        yb = y[idx]
        pb = proba[idx]
        brier_b.append(brier_score_loss(yb, pb))
        npos = int(yb.sum())
        if 0 < npos < len(yb):
            ap_b.append(average_precision_score(yb, pb))
            roc_b.append(roc_auc_score(yb, pb))
        elif npos == len(yb):
            ap_b.append(1.0)
            inv_roc += 1
        else:
            inv_ap += 1
            inv_roc += 1

    def ci(a):
        a = np.asarray(a, dtype=float)
        lo, hi = np.percentile(a, [2.5, 97.5])
        return {"ci95_low": float(lo), "ci95_high": float(hi),
                "mean": float(a.mean()), "std": float(a.std(ddof=0)),
                "n_valid": int(len(a))}

    ci_ap = ci(ap_b)
    ci_roc = ci(roc_b)
    ci_brier = ci(brier_b)
    log(f"  PR-AUC 95% CI : [{ci_ap['ci95_low']:.6f}, {ci_ap['ci95_high']:.6f}] "
        f"(n_valid={ci_ap['n_valid']}, invalid={inv_ap})")
    log(f"  ROC-AUC 95% CI: [{ci_roc['ci95_low']:.6f}, {ci_roc['ci95_high']:.6f}] "
        f"(n_valid={ci_roc['n_valid']}, invalid={inv_roc})")
    log(f"  Brier 95% CI  : [{ci_brier['ci95_low']:.6f}, {ci_brier['ci95_high']:.6f}] "
        f"(n_valid={ci_brier['n_valid']}, invalid=0)")

    # ------------------------------------------------------------------
    # 6. PERSIST EVIDENCE
    # ------------------------------------------------------------------
    log("")
    log("-" * 78)
    log("6. PERSISTING EVIDENCE")
    log("-" * 78)

    preds_df = pd.DataFrame({
        "ID": te["ID"].to_numpy(),
        "group_hash": te["group_hash"].to_numpy(),
        "TARGET": y,
        "predicted_probability": proba,
        "predicted_class_at_0.29": pred,
    })
    preds_path = OUT / "phase5_2_test_predictions.csv"
    preds_df.to_csv(preds_path, index=False, float_format="%.17g")
    log(f"  Wrote {preds_path} ({preds_path.stat().st_size} bytes, {len(preds_df)} rows)")

    # ---- reproducibility check from persisted predictions ----
    chk = pd.read_csv(preds_path)
    y2 = chk["TARGET"].to_numpy().astype(int)
    p2 = chk["predicted_probability"].to_numpy(float)
    c2 = chk["predicted_class_at_0.29"].to_numpy(int)
    ap2 = float(average_precision_score(y2, p2))
    roc2 = float(roc_auc_score(y2, p2))
    brier2 = float(brier_score_loss(y2, p2))
    cm2 = confusion_matrix(y2, c2, labels=[0, 1])
    clf_consistent = bool(np.array_equal(c2, (p2 >= THRESHOLD).astype(int)))
    repro = {
        "ap_abs_diff": abs(ap2 - ap),
        "roc_abs_diff": abs(roc2 - roc),
        "brier_abs_diff": abs(brier2 - brier),
        "confusion_equal": bool(np.array_equal(cm2, cm)),
        "predicted_class_matches_threshold": clf_consistent,
    }
    repro_ok = (repro["ap_abs_diff"] < 1e-9 and repro["roc_abs_diff"] < 1e-9 and
                repro["brier_abs_diff"] < 1e-9 and repro["confusion_equal"] and
                clf_consistent)
    log(f"  Reproducibility from persisted predictions: "
        f"AP|d|={repro['ap_abs_diff']:.2e} ROC|d|={repro['roc_abs_diff']:.2e} "
        f"Brier|d|={repro['brier_abs_diff']:.2e} CM_equal={repro['confusion_equal']} "
        f"class==(p>=0.29)={clf_consistent} -> {'PASS' if repro_ok else 'FAIL'}")

    metrics = {
        "phase": "5.2",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "hist_gb_unweighted",
        "model_path": str(MODEL_PATH),
        "model_sha256": model_sha,
        "model_md5": model_md5,
        "model_bytes": model_bytes,
        "threshold": THRESHOLD,
        "primary_metric": "average_precision",
        "n_test_rows": int(len(y)),
        "n_positive": pos,
        "n_negative": neg,
        "n_groups": n_groups,
        "metrics": {
            "average_precision": ap,
            "roc_auc": roc,
            "brier": brier,
            "ece_10_equal_width": ece,
            "precision_at_0.29": prec,
            "recall_at_0.29": rec,
            "f1_at_0.29": f1,
            "accuracy_at_0.29": acc,
        },
        "confusion_matrix": {"labels": [0, 1], "matrix": cm.tolist(),
                             "TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "classification_report": rep,
        "calibration_bins": bins,
        "bootstrap_ci": {"average_precision": ci_ap, "roc_auc": ci_roc, "brier": ci_brier},
        "reproducibility_check": repro,
        "environment": env,
        "random_seed": SEED,
        "script_sha256": script_sha,
        "warnings_during_scoring": warn_msgs,
        "test_sha256": test_sha,
        "data_protection": {
            "no_fit_or_refit": True,
            "no_tuning": True,
            "no_recalibration": True,
            "no_threshold_search": True,
            "no_model_selection": True,
            "test_used_once": True,
        },
    }
    (OUT / "phase5_2_test_metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"  Wrote {OUT/'phase5_2_test_metrics.json'}")

    # tidy CSV
    rows = [
        ("average_precision", ap, ci_ap["ci95_low"], ci_ap["ci95_high"]),
        ("roc_auc", roc, ci_roc["ci95_low"], ci_roc["ci95_high"]),
        ("brier", brier, ci_brier["ci95_low"], ci_brier["ci95_high"]),
        ("ece_10_equal_width", ece, "", ""),
        ("precision_at_0.29", prec, "", ""),
        ("recall_at_0.29", rec, "", ""),
        ("f1_at_0.29", f1, "", ""),
        ("accuracy_at_0.29", acc, "", ""),
        ("TP", tp, "", ""),
        ("FP", fp, "", ""),
        ("TN", tn, "", ""),
        ("FN", fn, "", ""),
        ("n_test_rows", len(y), "", ""),
        ("n_positive", pos, "", ""),
        ("n_negative", neg, "", ""),
        ("n_groups", n_groups, "", ""),
        ("threshold", THRESHOLD, "", ""),
    ]
    mdf = pd.DataFrame(rows, columns=["metric", "value", "ci95_low", "ci95_high"])
    mdf.to_csv(OUT / "phase5_2_test_metrics.csv", index=False)
    log(f"  Wrote {OUT/'phase5_2_test_metrics.csv'}")

    boot = {
        "method": "group-aware bootstrap",
        "description": ("Resample unique group_hash values with replacement; include ALL rows "
                        "belonging to each sampled group (a group drawn k times contributes its "
                        "rows k times). No row-level resampling."),
        "n_groups": len(groups_sorted),
        "n_rows": int(len(y)),
        "n_bootstrap": N_BOOT,
        "random_seed": SEED,
        "ci_type": "percentile (2.5th, 97.5th)",
        "intervals": {
            "average_precision": ci_ap,
            "roc_auc": ci_roc,
            "brier": ci_brier,
        },
        "invalid_replicates": {
            "average_precision": inv_ap,
            "roc_auc": inv_roc,
            "brier": 0,
            "reason": ("A replicate is invalid for AP/ROC when the resampled groups contain "
                       "only one class. Brier is always computable."),
        },
    }
    (OUT / "phase5_2_group_bootstrap_ci.json").write_text(json.dumps(boot, indent=2))
    log(f"  Wrote {OUT/'phase5_2_group_bootstrap_ci.json'}")

    # ------------------------------------------------------------------
    # 7. PLOTS
    # ------------------------------------------------------------------
    log("")
    log("-" * 78)
    log("7. PLOTS")
    log("-" * 78)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"]); ax.set_yticklabels(["Actual 0", "Actual 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_title(f"Confusion matrix @0.29\nTP={tp} FP={fp} FN={fn} TN={tn}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "phase5_2_confusion_matrix.png", dpi=140)
    plt.close(fig)
    log("  Wrote phase5_2_confusion_matrix.png")

    # ROC
    fpr, tpr, _ = roc_curve(y, proba)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, lw=2, label=f"HistGB unweighted (AUC={roc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve - held-out test"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "phase5_2_roc_curve.png", dpi=140); plt.close(fig)
    log("  Wrote phase5_2_roc_curve.png")

    # Precision-recall
    pr_p, pr_r, _ = precision_recall_curve(y, proba)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(pr_r, pr_p, lw=2, label=f"HistGB unweighted (AP={ap:.4f})")
    ax.axhline(pos / len(y), color="grey", ls="--", lw=1,
               label=f"Baseline prevalence={pos/len(y):.4f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve - held-out test"); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "phase5_2_precision_recall_curve.png", dpi=140)
    plt.close(fig)
    log("  Wrote phase5_2_precision_recall_curve.png")

    # Calibration (10 equal-width bins)
    xs, ys = [], []
    for b in bins:
        if b["n"] > 0:
            xs.append(b["mean_prob"]); ys.append(b["frac_pos"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Perfect calibration")
    ax.plot(xs, ys, "o-", lw=2, label=f"Observed (ECE={ece:.4f})")
    ax.set_xlabel("Mean predicted probability (bin)"); ax.set_ylabel("Observed default fraction")
    ax.set_title("Calibration curve - held-out test (10 equal-width bins)")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "phase5_2_calibration_curve.png", dpi=140)
    plt.close(fig)
    log("  Wrote phase5_2_calibration_curve.png")

    # ------------------------------------------------------------------
    # 8. POST-EVALUATION AUDIT
    # ------------------------------------------------------------------
    log("")
    log("-" * 78)
    log("8. POST-EVALUATION AUDIT")
    log("-" * 78)
    model_sha_after = sha256_file(MODEL_PATH)
    test_sha_after = sha256_file(TEST_CSV)
    train_md5_after = md5_file(TRAIN_CSV)
    val_md5_after = md5_file(VAL_CSV)
    feat_md5_after = md5_file(FEATURES_JSON)
    audit = {
        "model_sha256_unchanged": model_sha_after == model_sha,
        "test_sha256_unchanged": test_sha_after == test_sha,
        "train_md5_unchanged": train_md5_after == train_md5,
        "validation_md5_unchanged": val_md5_after == val_md5,
        "features_md5_unchanged": feat_md5_after == feat_md5,
        "reproducible_from_predictions": repro_ok,
    }
    for k, v in audit.items():
        log(f"  [{'PASS' if v else 'FAIL'}] {k}")
    metrics["post_evaluation_audit"] = audit
    (OUT / "phase5_2_test_metrics.json").write_text(json.dumps(metrics, indent=2))

    log("")
    log("=" * 78)
    log("PHASE 5.2 FINAL TEST EVALUATION COMPLETE")
    log(f"  PR-AUC           : {ap:.6f}  95% CI [{ci_ap['ci95_low']:.4f}, {ci_ap['ci95_high']:.4f}]")
    log(f"  ROC-AUC          : {roc:.6f}  95% CI [{ci_roc['ci95_low']:.4f}, {ci_roc['ci95_high']:.4f}]")
    log(f"  Brier            : {brier:.6f}  95% CI [{ci_brier['ci95_low']:.4f}, {ci_brier['ci95_high']:.4f}]")
    log(f"  ECE (10 bins)    : {ece:.6f}")
    log(f"  @0.29 P/R/F1     : {prec:.4f} / {rec:.4f} / {f1:.4f}")
    log(f"  Confusion        : TN={tn} FP={fp} FN={fn} TP={tp}")
    log("=" * 78)

    _log_fh.close()
except Exception:
    log("")
    log("EXCEPTION - evaluation aborted:")
    log(traceback.format_exc())
    _log_fh.close()
    raise

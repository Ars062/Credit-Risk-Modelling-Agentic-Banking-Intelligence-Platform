#!/usr/bin/env python3
"""Phase 6 - SHAP explainability for the frozen credit-risk model.

Explains the positive class (TARGET=1) raw margin (log-odds) of the frozen
HistGradientBoosting pipeline using exact TreeSHAP on the fitted preprocessing
output. Only train.csv and validation.csv are read. No model fitting, tuning,
recalibration, threshold changes, or holdout-partition access occurs.
"""
from __future__ import annotations

import hashlib
import json
import resource
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from scipy.stats import spearmanr

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODEL_PATH = ROOT / "models" / "phase4" / "hist_gb_unweighted.joblib"
TRAIN_PATH = DATA / "train.csv"
VAL_PATH = DATA / "validation.csv"
FEATURE_PATH = DATA / "feature_lists.json"
LOG_PATH = REPORTS / "phase6_shap_run.log"
DEP_DIR = REPORTS / "phase6_shap_dependence"
LOCAL_DIR = REPORTS / "phase6_local_explanations"

REF_N = 1000
TOP_N = 20
DEP_N = 5
WATERFALL_N = 15


class RunLog:
    def __init__(self, path: Path):
        self.path = path
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, message: str = "") -> None:
        text = str(message)
        print(text)
        self.fh.write(text + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_contract():
    with open(FEATURE_PATH) as fh:
        contract = json.load(fh)
    return (
        contract,
        contract["numerical_columns"],
        contract["categorical_columns"],
        contract["target_column"],
        contract["group_hash_column"],
    )


def feature_frame(df: pd.DataFrame, num: list[str], cat: list[str]) -> pd.DataFrame:
    x = df[num + cat].copy()
    x[cat] = x[cat].astype(str)
    return x


def build_display_frame(df, xt, num, cat, cats, names) -> pd.DataFrame:
    parts = [df[num].to_numpy(dtype=float)]
    offset = len(num)
    for cs in cats:
        parts.append(xt[:, offset:offset + len(cs)])
        offset += len(cs)
    return pd.DataFrame(np.concatenate(parts, axis=1), columns=names, index=df.index)


def build_feature_metadata(num, cat, cats, names) -> pd.DataFrame:
    onehot = {}
    for col, cs in zip(cat, cats):
        for c in cs:
            onehot[f"{col}_{c}"] = (col, str(c))
    rows = []
    for i, name in enumerate(names):
        if name in onehot:
            original, category = onehot[name]
            ftype = "one_hot"
        else:
            original, category = name, ""
            ftype = "numerical"
        rows.append({
            "index": i,
            "transformed_feature": name,
            "original_feature": original,
            "category": category,
            "feature_type": ftype,
        })
    return pd.DataFrame(rows)


def compatibility_test(clf, xbg, xex, raw, proba, log):
    results = {}

    def record(name, build):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                started = time.perf_counter()
                explainer = build()
                values = np.asarray(explainer.shap_values(xex), dtype=float)
                elapsed = time.perf_counter() - started
            base = float(np.asarray(explainer.expected_value).ravel()[-1])
            recon = base + values.sum(axis=1)
            results[name] = {
                "ok": True,
                "seconds": float(elapsed),
                "shape": [int(v) for v in values.shape],
                "base_value": base,
                "max_abs_additivity_error_vs_margin": float(np.max(np.abs(recon - raw))),
                "max_abs_additivity_error_vs_probability": float(np.max(np.abs(recon - proba))),
                "warnings": [str(w.message) for w in caught],
            }
        except Exception as exc:
            results[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    record(
        "tree_path_dependent/raw",
        lambda: shap.TreeExplainer(clf, model_output="raw", feature_perturbation="tree_path_dependent"),
    )
    record(
        "tree_path_dependent/probability",
        lambda: shap.TreeExplainer(clf, model_output="probability", feature_perturbation="tree_path_dependent"),
    )
    record(
        "interventional/raw",
        lambda: shap.TreeExplainer(clf, data=xbg, model_output="raw", feature_perturbation="interventional"),
    )
    record(
        "interventional/probability",
        lambda: shap.TreeExplainer(clf, data=xbg, model_output="probability", feature_perturbation="interventional"),
    )

    log("Compatibility test (100 train-reference rows as candidate background; 60 validation rows):")
    for name, info in results.items():
        if info["ok"]:
            log(
                f"  {name}: OK shape={info['shape']} base={info['base_value']:.6f} "
                f"additivity_vs_margin={info['max_abs_additivity_error_vs_margin']:.3e} "
                f"additivity_vs_probability={info['max_abs_additivity_error_vs_probability']:.3e} "
                f"{info['seconds']:.3f}s warnings={len(info['warnings'])}"
            )
        else:
            log(f"  {name}: FAILED {info['error']}")

    chosen = "tree_path_dependent/raw"
    info = results.get(chosen, {})
    reliable = bool(info.get("ok")) and info.get("max_abs_additivity_error_vs_margin", np.inf) < 1e-6
    return results, chosen, reliable


def save_summary_plot(values, display, names, path, plot_type):
    plt.figure()
    shap.summary_plot(
        values,
        features=display,
        feature_names=names,
        max_display=TOP_N,
        plot_type=plot_type,
        show=False,
    )
    fig = plt.gcf()
    fig.set_size_inches(12, 9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_bar_by_original(agg, path):
    top = agg.head(TOP_N).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top["original_feature"], top["mean_abs_shap"], color="#4C72B0")
    ax.set_xlabel("Mean |SHAP| of feature group (log-odds)")
    ax.set_title("Top 20 original features (one-hot columns aggregated)")
    for i, value in enumerate(top["mean_abs_shap"]):
        ax.text(value, i, f" {value:.3f}", va="center", fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def group_columns(meta, original):
    return meta.loc[meta["original_feature"] == original, "index"].to_numpy()


def is_categorical(meta, original):
    return bool((meta.loc[meta["original_feature"] == original, "feature_type"] == "one_hot").any())


def plot_dependence_numeric(feature, x, y, rank, mean_abs, path):
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x, y, s=8, alpha=0.25, color="#4C72B0", edgecolors="none")
    ax.axhline(0, color="grey", linewidth=1, linestyle="--")
    try:
        bins = pd.qcut(pd.Series(x), q=20, duplicates="drop")
        grouped = pd.DataFrame({"x": x, "y": y, "bin": bins}).groupby("bin", observed=True)
        ax.plot(grouped["x"].mean(), grouped["y"].mean(), color="#C44E52", linewidth=2, marker="o", markersize=4)
    except Exception:
        pass
    ax.set_xlabel(f"{feature} (original units)")
    ax.set_ylabel("SHAP value (log-odds)")
    ax.set_title(f"{feature}: rank {rank}, mean |SHAP|={mean_abs:.4f}")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_dependence_categorical(feature, x, y, rank, mean_abs, path):
    unique = list(pd.unique(x))
    try:
        unique = sorted(unique, key=lambda v: float(v))
    except Exception:
        unique = sorted(unique)
    data = [y[x == c] for c in unique]
    fig, ax = plt.subplots(figsize=(max(9, 0.7 * len(unique)), 6))
    ax.boxplot(data, tick_labels=[str(c) for c in unique], showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#AECBE8"}, medianprops={"color": "#C44E52"})
    rng = np.random.default_rng(SEED)
    for i, values in enumerate(data, start=1):
        if len(values) > 300:
            values = rng.choice(values, size=300, replace=False)
        ax.scatter(rng.normal(i, 0.04, size=len(values)), values, s=5, alpha=0.25,
                   color="#4C72B0", edgecolors="none")
    ax.scatter(range(1, len(unique) + 1), [v.mean() for v in data], color="#C44E52",
               marker="D", s=30, zorder=3, label="mean")
    ax.axhline(0, color="grey", linewidth=1, linestyle="--")
    ax.set_xlabel(feature)
    ax.set_ylabel("SHAP value (log-odds)")
    ax.set_title(f"{feature}: rank {rank}, mean |SHAP|={mean_abs:.4f}")
    ax.legend()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def dependence_summary(feature, x, y, role, categorical):
    rows = []
    if categorical:
        unique = list(pd.unique(x))
        try:
            unique = sorted(unique, key=lambda v: float(v))
        except Exception:
            unique = sorted(unique)
        for c in unique:
            mask = x == c
            rows.append({
                "feature": feature,
                "plot_role": role,
                "bin_or_category": str(c),
                "n": int(mask.sum()),
                "mean_feature_value": np.nan,
                "mean_shap": float(y[mask].mean()),
                "mean_abs_shap": float(np.abs(y[mask]).mean()),
            })
    else:
        try:
            bins = pd.qcut(pd.Series(x), q=10, duplicates="drop")
        except Exception:
            bins = pd.Series(["all"] * len(x))
        frame = pd.DataFrame({"x": x, "y": y, "bin": bins})
        for key, part in frame.groupby("bin", observed=True):
            rows.append({
                "feature": feature,
                "plot_role": role,
                "bin_or_category": str(key),
                "n": int(len(part)),
                "mean_feature_value": float(part["x"].mean()),
                "mean_shap": float(part["y"].mean()),
                "mean_abs_shap": float(part["y"].abs().mean()),
            })
    return rows


def select_examples(proba):
    targets = np.percentile(proba, [5, 50, 95])
    chosen, used = [], set()
    for target in targets:
        for idx in np.argsort(np.abs(proba - target)):
            idx = int(idx)
            if idx not in used:
                used.add(idx)
                chosen.append(idx)
                break
    return chosen, targets


def main():
    started_all = time.perf_counter()
    REPORTS.mkdir(parents=True, exist_ok=True)
    DEP_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    log = RunLog(LOG_PATH)

    log("=" * 78)
    log("PHASE 6 - SHAP EXPLAINABILITY")
    log("=" * 78)
    log(f"shap={shap.__version__} sklearn={sklearn.__version__} numpy={np.__version__} "
        f"pandas={pd.__version__} python={__import__('sys').version.split()[0]}")
    log(f"model={MODEL_PATH}")
    log(f"model sha256={sha256(MODEL_PATH)} md5={md5(MODEL_PATH)} bytes={MODEL_PATH.stat().st_size}")

    model_sha_before = sha256(MODEL_PATH)
    model_md5_before = md5(MODEL_PATH)
    train_md5_before = md5(TRAIN_PATH)
    val_md5_before = md5(VAL_PATH)
    feature_md5_before = md5(FEATURE_PATH)

    contract, num, cat, target, group = load_contract()
    log(f"features: {len(num)} numerical + {len(cat)} categorical; target={target!r}; group={group!r}")

    pipe = joblib.load(MODEL_PATH)
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    cats = list(prep.named_transformers_["cat"].categories_)
    meta = build_feature_metadata(num, cat, cats, names)
    log(f"pipeline: {type(prep).__name__} -> {type(clf).__name__}; {len(names)} transformed features")
    expected_params = {
        "min_samples_leaf": 30,
        "max_leaf_nodes": 15,
        "max_iter": 350,
        "max_depth": 12,
        "learning_rate": 0.05,
        "l2_regularization": 0.1,
        "random_state": 42,
    }
    actual_params = {k: clf.get_params()[k] for k in expected_params}
    assert actual_params == expected_params, actual_params
    assert list(clf.classes_) == [0, 1]
    assert int(clf.n_features_in_) == len(names)
    log(f"frozen params verified: {json.dumps(actual_params)}")
    log(f"classes_={list(clf.classes_)} n_features_in_={clf.n_features_in_}")

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VAL_PATH)
    log(f"train rows={len(train)} | validation rows={len(validation)} | holdout partition not read")

    rng = np.random.default_rng(SEED)
    ref_idx = rng.choice(len(train), size=min(REF_N, len(train)), replace=False)
    ref = train.iloc[ref_idx].copy()
    x_ref = prep.transform(feature_frame(ref, num, cat))
    x_val = prep.transform(feature_frame(validation, num, cat))
    log(f"train reference sample n={len(ref)} (random, seed={SEED}, without replacement)")
    log(f"validation explanation sample n={len(validation)} (full validation partition)")
    log(f"transformed shapes: reference={x_ref.shape} validation={x_val.shape}")

    raw_val = np.asarray(clf.decision_function(x_val)).ravel()
    proba_val = np.asarray(clf.predict_proba(x_val))[:, 1]
    raw_ref = np.asarray(clf.decision_function(x_ref)).ravel()
    proba_ref = np.asarray(clf.predict_proba(x_ref))[:, 1]

    compat, chosen, reliable = compatibility_test(clf, x_ref[:100], x_val[:60], raw_val[:60], proba_val[:60], log)
    compat_path = REPORTS / "phase6_shap_method_compatibility.json"
    with open(compat_path, "w") as fh:
        json.dump({"selected": chosen if reliable else None, "reliable": reliable, "tests": compat}, fh, indent=2)
    log(f"wrote {compat_path.name}")
    if not reliable:
        log("ERROR: no exact, reliable TreeSHAP configuration; stopping without substituting non-SHAP importance.")
        log.close()
        raise SystemExit(2)
    log(f"selected method: {chosen} (exact additivity in raw log-odds space)")

    explainer = shap.TreeExplainer(clf, model_output="raw", feature_perturbation="tree_path_dependent")
    base = float(np.asarray(explainer.expected_value).ravel()[-1])

    with warnings.catch_warnings(record=True) as caught_main:
        warnings.simplefilter("always")
        shap_started = time.perf_counter()
        sv_val = np.asarray(explainer.shap_values(x_val), dtype=float)
        shap_seconds = time.perf_counter() - shap_started
    main_warnings = [str(w.message) for w in caught_main]

    with warnings.catch_warnings(record=True) as caught_ref:
        warnings.simplefilter("always")
        sv_ref = np.asarray(explainer.shap_values(x_ref), dtype=float)
    ref_warnings = [str(w.message) for w in caught_ref]

    additivity = float(np.max(np.abs(base + sv_val.sum(axis=1) - raw_val)))
    link_error = float(np.max(np.abs(proba_val - 1.0 / (1.0 + np.exp(-raw_val)))))
    assert np.isfinite(sv_val).all() and np.isfinite(sv_ref).all()
    assert additivity < 1e-9, additivity
    assert link_error < 1e-12, link_error
    log(f"SHAP values shape={sv_val.shape} base_value={base:.6f} runtime={shap_seconds:.2f}s")
    log(f"additivity max|base+sum-margin|={additivity:.3e} | probability-link error={link_error:.3e}")
    log(f"validation predicted probability range [{proba_val.min():.6f}, {proba_val.max():.6f}]")
    log(f"main SHAP warnings={len(main_warnings)} reference SHAP warnings={len(ref_warnings)}")

    display_val = build_display_frame(validation, x_val, num, cat, cats, names)

    importance = pd.DataFrame({
        "index": np.arange(len(names)),
        "transformed_feature": names,
        "original_feature": meta["original_feature"].to_numpy(),
        "category": meta["category"].to_numpy(),
        "feature_type": meta["feature_type"].to_numpy(),
        "mean_abs_shap": np.abs(sv_val).mean(axis=0),
        "mean_shap": sv_val.mean(axis=0),
    })
    importance["share_of_total"] = importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()
    importance = importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance["rank"] = np.arange(1, len(importance) + 1)
    importance = importance[[
        "rank", "transformed_feature", "original_feature", "category", "feature_type",
        "mean_abs_shap", "mean_shap", "share_of_total",
    ]]
    importance_path = REPORTS / "phase6_shap_global_importance.csv"
    importance.to_csv(importance_path, index=False)
    log(f"wrote {importance_path.name} (117 transformed features)")
    log("Top 10 transformed features by mean |SHAP| (log-odds):")
    for row in importance.head(10).itertuples():
        log(f"  {row.rank:2d}. {row.transformed_feature:28s} mean|SHAP|={row.mean_abs_shap:.4f} "
            f"meanSHAP={row.mean_shap:+.4f} original={row.original_feature}")

    agg_rows = []
    for original in pd.unique(meta["original_feature"]):
        cols = group_columns(meta, original)
        total = sv_val[:, cols].sum(axis=1)
        agg_rows.append({
            "original_feature": original,
            "feature_type": "categorical" if is_categorical(meta, original) else "numerical",
            "n_encoded_columns": int(len(cols)),
            "mean_abs_shap": float(np.abs(total).mean()),
            "mean_shap": float(total.mean()),
        })
    agg = pd.DataFrame(agg_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    agg["rank"] = np.arange(1, len(agg) + 1)
    agg = agg[[
        "rank", "original_feature", "feature_type", "n_encoded_columns", "mean_abs_shap", "mean_shap",
    ]]
    agg_path = REPORTS / "phase6_shap_global_importance_by_original_feature.csv"
    agg.to_csv(agg_path, index=False)
    log(f"wrote {agg_path.name} ({len(agg)} original features)")
    log("Top 10 original features (one-hot columns aggregated):")
    for row in agg.head(10).itertuples():
        log(f"  {row.rank:2d}. {row.original_feature:24s} type={row.feature_type:11s} "
            f"mean|SHAP|={row.mean_abs_shap:.4f} meanSHAP={row.mean_shap:+.4f}")

    save_summary_plot(sv_val, display_val, names, REPORTS / "phase6_shap_summary.png", "dot")
    save_summary_plot(sv_val, display_val, names, REPORTS / "phase6_shap_bar.png", "bar")
    save_bar_by_original(agg, REPORTS / "phase6_shap_bar_by_original_feature.png")
    log("wrote phase6_shap_summary.png, phase6_shap_bar.png, phase6_shap_bar_by_original_feature.png")

    top_dep = agg.head(DEP_N)["original_feature"].tolist()
    themes = {
        "repayment_delay": ["avg_repayment_delay", "max_repayment_delay", "n_delayed_months"],
        "pay_history": ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"],
        "credit_utilisation": ["avg_credit_utilisation"],
        "payment_behaviour": [
            "total_payment_amount", "avg_payment_to_bill_ratio",
            "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
        ],
    }
    supplementary = []
    for feats in themes.values():
        cand = agg.loc[agg["original_feature"].isin(feats)]
        if len(cand):
            name = cand.iloc[0]["original_feature"]
            if name not in top_dep and name not in supplementary:
                supplementary.append(name)
    supplementary = supplementary[:3]

    dep_rows = []
    for role, features in (("top5", top_dep), ("supplementary", supplementary)):
        for feature in features:
            cols = group_columns(meta, feature)
            total = sv_val[:, cols].sum(axis=1)
            categorical = is_categorical(meta, feature)
            rank = int(agg.loc[agg["original_feature"] == feature, "rank"].iloc[0])
            mean_abs = float(agg.loc[agg["original_feature"] == feature, "mean_abs_shap"].iloc[0])
            if categorical:
                x = validation[feature].astype(str).to_numpy()
                path = DEP_DIR / f"{role}_{feature}.png"
                plot_dependence_categorical(feature, x, total, rank, mean_abs, path)
            else:
                x = validation[feature].to_numpy(dtype=float)
                path = DEP_DIR / f"{role}_{feature}.png"
                plot_dependence_numeric(feature, x, total, rank, mean_abs, path)
            dep_rows.extend(dependence_summary(feature, x, total, role, categorical))
            log(f"dependence ({role}): {feature} rank={rank} mean|SHAP|={mean_abs:.4f} -> {path.name}")

    dep_summary = pd.DataFrame(dep_rows)
    dep_summary_path = DEP_DIR / "phase6_shap_dependence_summary.csv"
    dep_summary.to_csv(dep_summary_path, index=False)
    log(f"wrote {dep_summary_path}")

    example_idx, example_targets = select_examples(proba_val)
    labels = ["low_predicted_risk", "medium_predicted_risk", "high_predicted_risk"]
    local_rows = []
    local_meta = []
    for label, idx, q in zip(labels, example_idx, example_targets):
        exp = shap.Explanation(
            values=sv_val[idx],
            base_values=base,
            data=display_val.iloc[idx].to_numpy(dtype=float),
            feature_names=names,
        )
        plt.figure()
        shap.waterfall_plot(exp, max_display=WATERFALL_N, show=False)
        fig = plt.gcf()
        fig.set_size_inches(10, 7)
        fig.savefig(LOCAL_DIR / f"{label}_ID{int(validation.iloc[idx]['ID'])}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        order = np.argsort(sv_val[idx])
        ordered_all = np.concatenate([order[:5], order[-5:][::-1]])
        for j in range(len(names)):
            value = float(sv_val[idx, j])
            local_rows.append({
                "example": label,
                "ID": int(validation.iloc[idx]["ID"]),
                "group_hash": str(validation.iloc[idx][group]),
                "TARGET": int(validation.iloc[idx][target]),
                "predicted_probability": float(proba_val[idx]),
                "raw_margin": float(raw_val[idx]),
                "base_value": base,
                "transformed_feature": names[j],
                "original_feature": meta.iloc[j]["original_feature"],
                "category": meta.iloc[j]["category"],
                "feature_value": float(display_val.iloc[idx, j]),
                "shap_value": value,
                "abs_shap": abs(value),
                "direction": "increases_default_log_odds" if value > 0 else ("decreases_default_log_odds" if value < 0 else "neutral"),
            })
        positives = [int(j) for j in order[-5:][::-1]]
        negatives = [int(j) for j in order[:5]]
        local_meta.append({
            "example": label,
            "ID": int(validation.iloc[idx]["ID"]),
            "group_hash": str(validation.iloc[idx][group]),
            "TARGET": int(validation.iloc[idx][target]),
            "predicted_probability": float(proba_val[idx]),
            "raw_margin": float(raw_val[idx]),
            "base_value": base,
            "probability_quantile_target": float(q),
            "top_positive": [
                {
                    "transformed_feature": names[j],
                    "original_feature": meta.iloc[j]["original_feature"],
                    "category": meta.iloc[j]["category"],
                    "feature_value": float(display_val.iloc[idx, j]),
                    "shap_value": float(sv_val[idx, j]),
                } for j in positives
            ],
            "top_negative": [
                {
                    "transformed_feature": names[j],
                    "original_feature": meta.iloc[j]["original_feature"],
                    "category": meta.iloc[j]["category"],
                    "feature_value": float(display_val.iloc[idx, j]),
                    "shap_value": float(sv_val[idx, j]),
                } for j in negatives
            ],
        })
        log(f"local example {label}: ID={int(validation.iloc[idx]['ID'])} "
            f"TARGET={int(validation.iloc[idx][target])} p(default)={proba_val[idx]:.4f} "
            f"margin={raw_val[idx]:+.4f}")

    local_df = pd.DataFrame(local_rows)
    local_df.to_csv(LOCAL_DIR / "phase6_local_explanations.csv", index=False)
    with open(LOCAL_DIR / "phase6_local_explanations.json", "w") as fh:
        json.dump(local_meta, fh, indent=2)
    log(f"wrote local explanations for {len(example_idx)} validation examples to {LOCAL_DIR}")

    mean_abs_ref = np.abs(sv_ref).mean(axis=0)
    mean_abs_val = np.abs(sv_val).mean(axis=0)
    rho, rho_p = spearmanr(mean_abs_ref, mean_abs_val)
    top20_ref = set(np.array(names)[np.argsort(-mean_abs_ref)[:TOP_N]])
    top20_val = set(np.array(names)[np.argsort(-mean_abs_val)[:TOP_N]])

    agg_ref_rows = []
    for original in pd.unique(meta["original_feature"]):
        cols = group_columns(meta, original)
        total = sv_ref[:, cols].sum(axis=1)
        agg_ref_rows.append({
            "original_feature": original,
            "mean_abs_shap": float(np.abs(total).mean()),
        })
    agg_ref = pd.DataFrame(agg_ref_rows)
    merged = agg.merge(agg_ref, on="original_feature", suffixes=("_val", "_ref"))
    rho_agg, rho_agg_p = spearmanr(merged["mean_abs_shap_val"], merged["mean_abs_shap_ref"])
    top10_val = set(agg.head(10)["original_feature"])
    top10_ref = set(agg_ref.sort_values("mean_abs_shap", ascending=False).head(10)["original_feature"])
    stability = {
        "reference_n": int(len(ref)),
        "reference_selection": f"random without replacement, numpy default_rng seed={SEED}",
        "validation_n": int(len(validation)),
        "transformed_feature_spearman_rho": float(rho),
        "transformed_feature_spearman_p": float(rho_p),
        "top20_overlap": int(len(top20_ref & top20_val)),
        "original_feature_spearman_rho": float(rho_agg),
        "original_feature_spearman_p": float(rho_agg_p),
        "top10_overlap": int(len(top10_ref & top10_val)),
    }
    with open(REPORTS / "phase6_shap_stability.json", "w") as fh:
        json.dump(stability, fh, indent=2)
    log(f"stability: feature-level spearman={rho:.4f} top20 overlap={len(top20_ref & top20_val)}/20; "
        f"original-level spearman={rho_agg:.4f} top10 overlap={len(top10_ref & top10_val)}/10")

    np.savez_compressed(
        REPORTS / "phase6_shap_values.npz",
        shap_values=sv_val.astype(np.float32),
        feature_names=np.array(names, dtype="U"),
        ids=validation["ID"].to_numpy(),
        group_hash=validation[group].to_numpy(dtype="U"),
        base_value=np.float64(base),
    )
    pd.DataFrame({
        "ID": validation["ID"],
        "group_hash": validation[group],
        "TARGET": validation[target],
        "predicted_probability": proba_val,
        "raw_margin": raw_val,
        "base_value": base,
    }).to_csv(REPORTS / "phase6_shap_sample_metadata.csv", index=False)

    np.savez_compressed(
        REPORTS / "phase6_shap_reference_values.npz",
        shap_values=sv_ref.astype(np.float32),
        feature_names=np.array(names, dtype="U"),
        row_index=ref_idx,
        ids=ref["ID"].to_numpy(),
        group_hash=ref[group].to_numpy(dtype="U"),
        base_value=np.float64(base),
    )
    pd.DataFrame({
        "row_index": ref_idx,
        "ID": ref["ID"].to_numpy(),
        "group_hash": ref[group].to_numpy(),
    }).to_csv(REPORTS / "phase6_shap_reference_sample.csv", index=False)
    log("wrote phase6_shap_values.npz, phase6_shap_sample_metadata.csv, "
        "phase6_shap_reference_values.npz, phase6_shap_reference_sample.csv")

    model_sha_after = sha256(MODEL_PATH)
    model_md5_after = md5(MODEL_PATH)
    train_md5_after = md5(TRAIN_PATH)
    val_md5_after = md5(VAL_PATH)
    feature_md5_after = md5(FEATURE_PATH)
    assert model_sha_before == model_sha_after
    assert model_md5_before == model_md5_after
    assert train_md5_before == train_md5_after
    assert val_md5_before == val_md5_after
    assert feature_md5_before == feature_md5_after
    log("integrity: model, train, validation and feature-list hashes unchanged after run")
    log(f"model sha256={model_sha_after}")
    log(f"train md5={train_md5_after} validation md5={val_md5_after} feature_lists md5={feature_md5_after}")

    elapsed = time.perf_counter() - started_all
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    log(f"runtime={elapsed:.2f}s peak_rss={peak_rss_mb:.1f}MB")
    log(f"script sha256={sha256(Path(__file__))}")
    log(f"main warnings={main_warnings}")
    log(f"reference warnings={ref_warnings}")
    log("PHASE 6 COMPLETE - stopping before Phase 7")
    log("=" * 78)
    log.close()


if __name__ == "__main__":
    main()

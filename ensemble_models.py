# # Name: Srishanth Surakanti
# Date: Dec 12, 2026,
# Class: CPT_S 437
# 
# Task: Ensemble / tree-based models (Random Forest, XGBoost) with hyperparameter
#       optimization, evaluated with the same four settings as baseline_model.py
#       (within-region, pooled, leave-one-cohort-out, train-on-Cleveland), plus
#       per-region error analysis and feature importances.
#
# Reuses the data loading, preprocessing, metrics and CV scaffolding from
# baseline_model.py so every model is compared on exactly the same footing.

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

import baseline_model as bm
from baseline_model import (
    DATA_DIR,
    RESULTS_DIR,
    SEED,
    build_preprocessor,
    describe_data,
    drop_features,
    get_scoring,
    load_all_regions,
    make_target,
    plot_confusion_matrices,
    plot_results,
    print_table,
    run_loco,
    run_pooled,
    run_train_one_test_others,
    run_within_region,
)

try:
    from xgboost import XGBClassifier

    HAVE_XGB = True
except ImportError:  # fall back so the script still runs without xgboost
    from sklearn.ensemble import HistGradientBoostingClassifier

    HAVE_XGB = False

BOOSTED_NAME = "XGBoost" if HAVE_XGB else "Gradient Boosting (sklearn)"


# *** MODELS ***


# Build {name: estimator} for the ensemble models.
# Both are wrapped in GridSearchCV (inner CV, macro F1) so that, when passed to
# cross_validate, the hyperparameter search is redone inside each outer training
# split (nested CV). Test folds never influence model selection.
def build_ensemble_models(inner_folds=5, quick=False, n_jobs=-1):
    if quick:
        inner_folds = 3
    inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=SEED)

    # Random Forest
    #   n_estimators: number of trees
    #   max_depth: depth cap per tree (None = grow fully)
    #   min_samples_leaf: minimum patients per leaf (limits overfitting)
    rf = GridSearchCV(
        Pipeline(
            [
                ("prep", build_preprocessor(scale=False)),
                ("model", RandomForestClassifier(random_state=SEED, n_jobs=1)),
            ]
        ),
        param_grid=(
            {"model__n_estimators": [100], "model__max_depth": [4, None]}
            if quick
            else {
                "model__n_estimators": [150],
                "model__max_depth": [4, 8, None],
                "model__min_samples_leaf": [1, 5],
            }
        ),
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=n_jobs,
    )

    # Boosted trees
    #   max_depth / learning_rate / n_estimators control model complexity
    if HAVE_XGB:
        booster = XGBClassifier(
            random_state=SEED,
            n_jobs=1,
            eval_metric="logloss",
            tree_method="hist",
            verbosity=0,
        )
        grid = (
            {"model__max_depth": [2, 3], "model__n_estimators": [100]}
            if quick
            else {
                "model__max_depth": [2, 3],
                "model__learning_rate": [0.05, 0.1],
                "model__n_estimators": [100, 200],
            }
        )
    else:
        booster = HistGradientBoostingClassifier(random_state=SEED)
        grid = (
            {"model__max_depth": [2, 3]}
            if quick
            else {
                "model__max_depth": [2, 3, 4],
                "model__learning_rate": [0.05, 0.1],
                "model__max_iter": [100, 200],
            }
        )
    boost = GridSearchCV(
        Pipeline(
            [("prep", build_preprocessor(scale=False)), ("model", booster)]
        ),
        param_grid=grid,
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=n_jobs,
    )

    return {"Random Forest": rf, BOOSTED_NAME: boost}


# *** ANALYSIS ***


# Pooled out-of-fold confusion matrices for every model, saved as CSV + heatmap.
def report_confusions(df, y, models, task, n_folds, out_dir, tag):
    cv = StratifiedKFold(
        n_splits=min(n_folds, np.bincount(y).min()), shuffle=True, random_state=SEED
    )
    print("\nPooled out-of-fold confusion matrices (rows = true, cols = predicted)")
    print("-" * 70)
    matrices, preds = {}, {}
    for name, model in models.items():
        pred = cross_val_predict(model, df[bm.FEATURES], y, cv=cv)
        preds[name] = pred
        cm = confusion_matrix(y, pred)
        matrices[name] = cm
        print(f"{name}:\n{cm}")
        if task == "binary":
            tn, fp, fn, tp = cm.ravel()
            print(f"  missed diagnoses (FN) = {fn}, false alarms (FP) = {fp}")
        pd.DataFrame(cm).to_csv(
            os.path.join(
                out_dir, f"confusion_{name.replace(' ', '_').lower()}_{tag}.csv"
            )
        )
    plot_confusion_matrices(
        matrices, task, os.path.join(out_dir, f"confusion_ensemble_{tag}.png")
    )
    return preds


# Per-region error analysis from the pooled out-of-fold predictions.
# Shows WHERE each model fails (which site, which kind of error), which pooled
# metrics hide. Binary task only.
def error_analysis_by_region(df, y, preds, out_dir, tag):
    rows = []
    for name, pred in preds.items():
        for region in df["region"].unique():
            m = (df["region"] == region).to_numpy()
            yt, yp = y[m], pred[m]
            tp = int(((yt == 1) & (yp == 1)).sum())
            fn = int(((yt == 1) & (yp == 0)).sum())
            fp = int(((yt == 0) & (yp == 1)).sum())
            tn = int(((yt == 0) & (yp == 0)).sum())
            rows.append(
                {
                    "model": name,
                    "region": region,
                    "n": int(m.sum()),
                    "TP": tp,
                    "FN": fn,
                    "FP": fp,
                    "TN": tn,
                    "miss_rate (FN/positives)": fn / (tp + fn) if tp + fn else np.nan,
                    "false_alarm_rate (FP/negatives)": fp / (fp + tn)
                    if fp + tn
                    else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    print("\nPer-region error analysis (pooled out-of-fold)")
    print("-" * 70)
    print(out.round(3).to_string(index=False))
    out.to_csv(os.path.join(out_dir, f"error_analysis_{tag}.csv"), index=False)
    return out


# Fit the best Random Forest on all pooled data and plot its top feature importances.
# Missing-value indicator columns (missingindicator_*) show whether the model is
# leaning on *which site a patient came from* rather than on clinical signal.
def plot_feature_importance(df, y, rf_search, out_path, top=15):
    fitted = rf_search.fit(df[bm.FEATURES], y)
    pipe = fitted.best_estimator_
    names = pipe.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]
    imp = pipe.named_steps["model"].feature_importances_
    order = np.argsort(imp)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([names[i] for i in order], imp[order], color="#3987e5")
    ax.set_xlabel("Impurity-based importance")
    ax.set_title("Random Forest: top features (fit on pooled data)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out_path}")
    return fitted.best_params_


# *** MAIN ***


def main():
    parser = argparse.ArgumentParser(
        description="Random Forest and XGBoost models with nested CV, LOCO "
        "evaluation and error analysis."
    )
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--out-dir", default=RESULTS_DIR)
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--drop-features", nargs="*", default=[], metavar="COL")
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--skip-within",
        action="store_true",
        help="skip the within-region CV (the slowest setting)",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading data from {args.data_dir}/ (task = {args.task})")
    if not HAVE_XGB:
        print("[note] xgboost not installed; using sklearn HistGradientBoosting")
    df = load_all_regions(args.data_dir)
    y = make_target(df, args.task)

    tag = args.task
    if args.drop_features:
        unknown = set(args.drop_features) - set(bm.FEATURES)
        if unknown:
            parser.error(f"unknown feature(s): {sorted(unknown)}")
        drop_features(args.drop_features)
        tag += "_no_" + "_".join(args.drop_features)
        print(f"Excluding features: {args.drop_features}")
    describe_data(df)

    models = build_ensemble_models(args.folds, args.quick, args.jobs)
    scoring = get_scoring(args.task)

    within = []
    if not args.skip_within:
        within = run_within_region(df, y, models, scoring, args.folds)
        print_table(within, scoring, f"Within-region {args.folds}-fold CV (mean)")
    pooled = run_pooled(df, y, models, scoring, args.folds)
    print_table(pooled, scoring, f"Pooled {args.folds}-fold CV (mean)")
    loco = run_loco(df, y, models, scoring)
    print_table(loco, scoring, "Leave-one-cohort-out (train on others, test on region)")
    transfer = run_train_one_test_others(df, y, models, scoring, "Cleveland")
    print_table(transfer, scoring, "Train on Cleveland only, test on each other region")

    all_rows = within + pooled + loco + transfer
    csv_path = os.path.join(args.out_dir, f"ensemble_results_{tag}.csv")
    pd.DataFrame(all_rows).to_csv(csv_path, index=False)
    print(f"\nSaved results -> {csv_path}")

    # Combine with the baseline results (if baseline_model.py was run first) so the
    # chart compares all models side by side: Majority, LogReg, Tree, RF, XGBoost.
    plot_rows = pooled + loco
    base_csv = os.path.join(args.out_dir, f"baseline_results_{tag}.csv")
    if os.path.exists(base_csv):
        base = pd.read_csv(base_csv)
        base = base[base["setting"].str.startswith(("pooled", "LOCO"))]
        base = base[base["model"] != "Majority class"]
        plot_rows = base.to_dict("records") + plot_rows
        combined = pd.concat(
            [pd.read_csv(base_csv), pd.DataFrame(all_rows)], ignore_index=True
        )
        combined.to_csv(
            os.path.join(args.out_dir, f"all_models_results_{tag}.csv"), index=False
        )
    else:
        print(f"[note] {base_csv} not found; chart shows ensemble models only")
    plot_results(
        plot_rows or all_rows,
        scoring,
        args.task,
        os.path.join(args.out_dir, f"all_models_{tag}.png"),
    )

    preds = report_confusions(df, y, models, args.task, args.folds, args.out_dir, tag)
    if args.task == "binary":
        error_analysis_by_region(df, y, preds, args.out_dir, tag)

    print("\nHyperparameters chosen on pooled data")
    print("-" * 70)
    best_rf = plot_feature_importance(
        df, y, models["Random Forest"], os.path.join(args.out_dir, f"rf_importance_{tag}.png")
    )
    print(f"Random Forest: {best_rf}")
    print(
        f"{BOOSTED_NAME}: "
        f"{models[BOOSTED_NAME].fit(df[bm.FEATURES], y).best_params_}"
    )


if __name__ == "__main__":
    main()

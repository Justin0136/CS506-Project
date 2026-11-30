# Train and evaluate ADS injury models with the new features (Nov check-in follow-up)
#
# Configurations (injury_features.MODEL_CONFIGS): original features with / without Crash With,
# new features (direction of impact + other vehicle's movement) with / without Crash With, and Crash With only.
# Models: logistic regression, random forest, XGBoost (same settings to try as train_models.py), plus a baseline.
# 1. train on 2021-2024, pick settings by PR-AUC on 2025
# 2. with that model's 2025 scores, pick the highest cutoff that still catches TARGET_RECALL of 2025 injuries
# 3. retrain on 2021-2025 with the same settings, score once on 2026 and keep the cutoff frozen
# 2026 labels are never used to pick features, settings or cutoffs.
#
# Run: python scripts/train_injury_models.py
# Quick check: python scripts/train_injury_models.py --models "Logistic regression" --out <folder>

import argparse
import json
import platform
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve
from xgboost import XGBClassifier

from model_features import build_preprocessor
from injury_features import MODEL_CONFIGS, TARGET, load_splits, check_inputs

SEED = 0
TARGET_RECALL = 0.75
N_BOOT = 2000

root = Path(__file__).resolve().parent.parent

# models and the settings to try for each (same as train_models.py)
MODELS = {
    "Logistic regression": (
        lambda **p: LogisticRegression(class_weight="balanced", max_iter=5000, **p),
        [{"C": c} for c in [0.01, 0.1, 1, 10]],
    ),
    "Random forest": (
        lambda **p: RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                           random_state=SEED, n_jobs=-1, **p),
        [{"min_samples_leaf": m, "max_depth": d} for m in [1, 5, 10, 20] for d in [None, 5, 10]],
    ),
    "XGBoost": (
        lambda **p: XGBClassifier(objective="binary:logistic", eval_metric="aucpr", n_estimators=500,
                                  tree_method="hist", random_state=SEED, n_jobs=-1, verbosity=0, **p),
        [{"max_depth": depth, "learning_rate": lr, "min_child_weight": mcw,
          "subsample": 0.8, "colsample_bytree": 0.8}
         for depth in [3, 5] for lr in [0.03, 0.1] for mcw in [1, 5]],
    ),
}


def make_model(name, settings, y_train):
    params = dict(settings)
    # XGBoost has no class_weight="balanced", so weight injuries by the no-injury / injury ratio of this fit
    if name == "XGBoost":
        y = np.asarray(y_train)
        params["scale_pos_weight"] = np.sum(y == 0) / np.sum(y == 1)
    return MODELS[name][0](**params)


def make_pipeline(model, cats, nums):
    steps = [("prep", build_preprocessor(categorical=cats, numerical=nums))]
    if isinstance(model, LogisticRegression):
        # logistic regression needs features on a similar scale (e.g. model year ~2020 vs 0/1 flags)
        steps.append(("scale", StandardScaler(with_mean=False)))
    steps.append(("model", model))
    return Pipeline(steps)


def pick_cutoff(y, prob, target_recall=TARGET_RECALL):
    """Highest cutoff (flag crashes with score >= cutoff) that still catches target_recall of injuries.

    Candidates are the observed scores, so crashes with tied scores are always flagged together and the
    recall actually reached can be above the target.
    """
    y, prob = np.asarray(y), np.asarray(prob)
    for cutoff in np.sort(np.unique(prob))[::-1]:
        if y[prob >= cutoff].sum() / y.sum() >= target_recall:
            return cutoff
    return prob.min()


def at_cutoff(y, prob, cutoff):
    """Confusion matrix and the metrics built from it when crashes with score >= cutoff are flagged."""
    y, flagged = np.asarray(y), np.asarray(prob) >= cutoff
    tp, fp = int(np.sum(flagged & (y == 1))), int(np.sum(flagged & (y == 0)))
    fn, tn = int(np.sum(~flagged & (y == 1))), int(np.sum(~flagged & (y == 0)))
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "share flagged": flagged.mean(),
        "macro-F1": f1_score(y, flagged.astype(int), average="macro"),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def bootstrap(y, prob, cutoff, n=N_BOOT):
    """95% ranges from resampling the test crashes: PR-AUC, and recall / precision at the frozen cutoff."""
    y, prob = np.asarray(y), np.asarray(prob)
    rng = np.random.default_rng(SEED)
    pr, rec, prec = [], [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        pr.append(average_precision_score(y[i], prob[i]))
        m = at_cutoff(y[i], prob[i], cutoff)
        rec.append(m["recall"])
        prec.append(m["precision"])
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in [("PR-AUC", pr), ("recall", rec), ("precision", prec)]}


def split_checks(train, validate, test):
    """No crash (Report ID or non-blank Same Incident ID) may appear in more than one split."""
    def ids(df, col):
        s = df[col].dropna().astype(str).str.strip()
        return set(s[s != ""])
    parts = {"train": train, "validate": validate, "test": test}
    checks = {name: {"crashes": len(df), "injuries": int(df[TARGET].sum()),
                     "years": sorted(df["Incident Year"].unique().tolist())} for name, df in parts.items()}
    for col in ["Report ID", "Same Incident ID"]:
        for a, b in [("train", "validate"), ("train", "test"), ("validate", "test")]:
            overlap = len(ids(parts[a], col) & ids(parts[b], col))
            checks[f"{col} overlap {a}/{b}"] = overlap
            if overlap:
                raise ValueError(f"{overlap} {col} values appear in both {a} and {b}")
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--configs", nargs="+", default=list(MODEL_CONFIGS), choices=list(MODEL_CONFIGS))
    parser.add_argument("--out", type=Path, default=root / "results" / "injury_models")
    args = parser.parse_args()
    out, fig_folder = args.out, args.out / "figures"
    fig_folder.mkdir(parents=True, exist_ok=True)

    train, validate, test = load_splits()
    train_val = pd.concat([train, validate], ignore_index=True)
    checks = split_checks(train, validate, test)
    print(json.dumps(checks, indent=1))

    results, tuning, predictions, encoded, curves = [], [], [], [], {}

    # baseline: same score for every crash, so every crash is flagged and PR-AUC equals the injury rate
    base_val = np.full(len(validate), train[TARGET].mean())
    base_test = DummyClassifier(strategy="prior").fit(train_val, train_val[TARGET]).predict_proba(test)[:, 1]
    base_cut = pick_cutoff(validate[TARGET], base_val)
    results.append({"config": "Any", "model": "Baseline (no injury)", "best setting": "{}",
                    "val PR-AUC": average_precision_score(validate[TARGET], base_val), "cutoff": base_cut,
                    **{f"val {k}": v for k, v in at_cutoff(validate[TARGET], base_val, base_cut).items()},
                    "test PR-AUC (average precision)": average_precision_score(test[TARGET], base_test),
                    "test ROC-AUC": 0.5,
                    **{f"test {k}": v for k, v in at_cutoff(test[TARGET], base_test, base_cut).items()}})

    for config in args.configs:
        cats, nums = MODEL_CONFIGS[config]
        cols = check_inputs(cats, nums)
        # models only ever see the listed feature columns
        X_train, X_val, X_train_val, X_test = train[cols], validate[cols], train_val[cols], test[cols]

        for name in args.models:
            # 1. pick the setting with the best PR-AUC on 2025 (trained on 2021-2024)
            best = None
            for s in MODELS[name][1]:
                pipe = make_pipeline(make_model(name, s, train[TARGET]), cats, nums).fit(X_train, train[TARGET])
                val_prob = pipe.predict_proba(X_val)[:, 1]
                val_pr = average_precision_score(validate[TARGET], val_prob)
                tuning.append({"config": config, "model": name, "setting": str(s), "val PR-AUC": val_pr})
                if best is None or val_pr > best[1]:
                    best = (s, val_pr, val_prob, pipe)
            settings, val_pr, val_prob, val_pipe = best

            # 2. cutoff from the 2025 scores of the model that never saw 2025
            cutoff = pick_cutoff(validate[TARGET], val_prob)
            train_pr = average_precision_score(train[TARGET], val_pipe.predict_proba(X_train)[:, 1])

            # 3. retrain on 2021-2025, score 2026 once with the frozen cutoff
            pipe = make_pipeline(make_model(name, settings, train_val[TARGET]), cats, nums).fit(
                X_train_val, train_val[TARGET])
            test_prob = pipe.predict_proba(X_test)[:, 1]
            ranges = bootstrap(test[TARGET], test_prob, cutoff)
            # check only (not used for any choice): the 2021-2024 model on 2026 with the same cutoff,
            # to separate the effect of retraining from the change between years
            check_prob = val_pipe.predict_proba(X_test)[:, 1]
            check = at_cutoff(test[TARGET], check_prob, cutoff)

            row = {"config": config, "model": name, "best setting": str(settings),
                   "train PR-AUC (2021-2024 fit)": train_pr, "val PR-AUC": val_pr, "cutoff": cutoff,
                   **{f"val {k}": v for k, v in at_cutoff(validate[TARGET], val_prob, cutoff).items()},
                   "test PR-AUC (average precision)": average_precision_score(test[TARGET], test_prob),
                   "test PR-AUC 95% low": ranges["PR-AUC"][0], "test PR-AUC 95% high": ranges["PR-AUC"][1],
                   "test ROC-AUC": roc_auc_score(test[TARGET], test_prob),
                   **{f"test {k}": v for k, v in at_cutoff(test[TARGET], test_prob, cutoff).items()},
                   "test recall 95% low": ranges["recall"][0], "test recall 95% high": ranges["recall"][1],
                   "test precision 95% low": ranges["precision"][0],
                   "test precision 95% high": ranges["precision"][1],
                   "test macro-F1 at 0.5": f1_score(test[TARGET], (test_prob >= 0.5).astype(int), average="macro"),
                   "check: 2021-2024 model test recall": check["recall"],
                   "check: 2021-2024 model test precision": check["precision"],
                   "check: 2021-2024 model test share flagged": check["share flagged"]}
            results.append(row)
            curves[(config, name)] = (precision_recall_curve(test[TARGET], test_prob), row)

            for split, df, prob, fit in [("validate", validate, val_prob, "2021-2024"),
                                         ("test", test, test_prob, "2021-2025"),
                                         ("test (check only)", test, check_prob, "2021-2024")]:
                predictions.append(pd.DataFrame({
                    "config": config, "model": name, "split": split, "trained on": fit,
                    "Report ID": df["Report ID"].to_numpy(), "Same Incident ID": df["Same Incident ID"].to_numpy(),
                    "Incident Year": df["Incident Year"].to_numpy(), TARGET: df[TARGET].to_numpy(),
                    "score": prob, "cutoff": cutoff, "flagged": (prob >= cutoff).astype(int)}))
            if name == args.models[0]:
                names = pipe.named_steps["prep"].get_feature_names_out()
                encoded += [{"config": config, "encoded column": n} for n in names]
            print(f"{config:25s} {name:20s} val PR-AUC {val_pr:.3f}  cutoff {cutoff:.3f}  "
                  f"test PR-AUC {row['test PR-AUC (average precision)']:.3f}  "
                  f"test recall {row['test recall']:.2f}  precision {row['test precision']:.2f}")

    results = pd.DataFrame(results)
    results.round(4).to_csv(out / "model_results.csv", index=False)
    pd.DataFrame(tuning).round(4).to_csv(out / "tuning_results.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(encoded).to_csv(out / "model_input_columns.csv", index=False)

    import sklearn, xgboost, matplotlib as mpl, scipy
    run_info = {
        "command": "python " + " ".join(sys.argv),
        "seed": SEED, "target recall": TARGET_RECALL, "bootstrap resamples": N_BOOT,
        "PR-AUC": "average precision (sklearn average_precision_score)",
        "feature columns": {c: MODEL_CONFIGS[c] for c in args.configs},
        "split checks": checks,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "scipy": scipy.__version__, "matplotlib": mpl.__version__},
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))

    plot_pr_curves(curves, args.configs, args.models, test[TARGET].mean(), fig_folder / "pr_curves_2026.png")
    plot_confusion(results, args.configs, args.models, fig_folder / "confusion_matrices_2026.png")
    print(f"\nsaved {out}")


def plot_pr_curves(curves, configs, models, base_rate, path):
    ncols = min(3, len(configs))
    nrows = -(-len(configs) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.4 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(configs):]:
        ax.axis("off")
    for ax, config in zip(axes, configs):
        for name in models:
            (precision, recall, _), row = curves[(config, name)]
            # the last point (recall 0, precision 1) is added by sklearn, not a real cutoff
            line, = ax.plot(recall[:-1], precision[:-1],
                            label=f"{name} ({row['test PR-AUC (average precision)']:.2f})")
            # the frozen 2025 cutoff applied to 2026
            ax.plot(row["test recall"], row["test precision"], "o", color=line.get_color())
        ax.axhline(base_rate, color="gray", linestyle="--", label=f"Guessing ({base_rate:.2f})")
        ax.set_title(config, fontsize=10)
        ax.set_xlabel("Recall (share of injuries caught)")
        ax.set_ylabel("Precision (share of flagged\ncrashes that were injuries)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, title="PR-AUC", title_fontsize=7)
    fig.suptitle("2026 test set: precision-recall curves (dot = frozen cutoff picked on 2025)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(results, configs, models, path):
    fig, axes = plt.subplots(len(models), len(configs), figsize=(3.1 * len(configs), 2.9 * len(models)),
                             squeeze=False)
    for i, name in enumerate(models):
        for j, config in enumerate(configs):
            r = results.query("config == @config and model == @name").iloc[0]
            m = np.array([[r["test TN"], r["test FP"]], [r["test FN"], r["test TP"]]])
            ax = axes[i][j]
            ax.imshow(m, cmap="Blues")
            for (a, b), v in np.ndenumerate(m):
                ax.text(b, a, int(v), ha="center", va="center", color="white" if v > m.max() / 2 else "black")
            ax.set_xticks([0, 1], ["no flag", "flagged"])
            ax.set_yticks([0, 1], ["no injury", "injury"])
            ax.set_title(f"{config}\n{name}", fontsize=8)
    fig.suptitle("2026 test set confusion matrices at the frozen 2025 cutoff")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

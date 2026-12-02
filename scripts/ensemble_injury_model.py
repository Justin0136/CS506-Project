# Improved ADS injury models (after nov check-in feedback)
#
# Uses the updated shared features in model_features.py (occupancy, direction of impact,
# other vehicle's movement, grouped Crash With). Run prepare_ads_model.py first.
# Models: logistic regression, random forest, gradient boosting, and an ensemble (average of all 3),
# each with and without Crash With group.
# 1. pick settings on the 2025 validation set (trained on 2021-2024)
# 2. pick a recall-focused cutoff on 2025: catch 75% of 2025 injuries
# 3. retrain on 2021-2025 and score once on the 2026 test set
# Results: results/models/ensemble_*.csv, charts in docs/figures/ensemble_*.png

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             confusion_matrix, ConfusionMatrixDisplay)

from model_features import build_preprocessor, categorical_features, numerical_features

root = Path(__file__).resolve().parent.parent
data_folder = root / "data" / "processed" / "model_input"
results_folder = root / "results" / "models"
fig_folder = root / "docs" / "figures"
results_folder.mkdir(parents=True, exist_ok=True)
fig_folder.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(data_folder / "train.csv")
validate = pd.read_csv(data_folder / "validate.csv")
test = pd.read_csv(data_folder / "test.csv")
train_val = pd.concat([train, validate], ignore_index=True)

TARGET_RECALL = 0.75  # cutoff picked on 2025 to catch about 75% of injuries

# models and the settings to try for each
MODELS = {
    "Logistic regression": (
        lambda p: LogisticRegression(class_weight="balanced", max_iter=5000, C=p),
        [0.01, 0.03, 0.1, 0.3, 1],
    ),
    "Random forest": (
        lambda p: RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0, n_jobs=-1,
                                         min_samples_leaf=p[0], max_depth=p[1], max_features=p[2]),
        [(leaf, depth, feats) for leaf in [5, 10, 20] for depth in [5, None] for feats in ["sqrt", 0.5]],
    ),
    # sklearn's gradient boosting (like XGBoost, but needs no extra install)
    "Gradient boosting": (
        lambda p: HistGradientBoostingClassifier(learning_rate=p[0], max_depth=p[1], max_iter=p[2],
                                                 l2_regularization=1.0, class_weight="balanced", random_state=0),
        [(rate, depth, trees) for rate in [0.03, 0.1] for depth in [2, 3] for trees in [100, 300]],
    ),
}


def make_pipeline(name, setting, with_crash_partner):
    steps = [("prep", build_preprocessor(with_crash_partner))]
    if name == "Logistic regression":
        # logistic regression needs features on a similar scale
        steps.append(("scale", StandardScaler()))
    steps.append(("model", MODELS[name][0](setting)))
    return Pipeline(steps)


def to_rank(prob):
    # ensemble averages each model's ranking of the crashes (0 = lowest risk, 1 = highest)
    # so models with different probability scales count equally
    return pd.Series(prob).rank(pct=True).to_numpy()


def pr_auc_range(y, prob, n=2000):
    # 95% range of PR-AUC when the 2026 crashes are resampled (the test set has few injuries)
    y, prob = np.asarray(y), np.asarray(prob)
    rng = np.random.default_rng(0)
    scores = [average_precision_score(y[i], prob[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(scores, [2.5, 97.5])


rows, curves, fitted, test_probs = [], {}, {}, {}

for with_cp in [True, False]:
    label = "with Crash With" if with_cp else "without Crash With"
    val_probs, probs = {}, {}

    for name, (_, settings) in MODELS.items():
        # 1. pick the setting with the best PR-AUC on 2025
        best = max(settings, key=lambda s: average_precision_score(
            validate["Injury"], make_pipeline(name, s, with_cp).fit(train, train["Injury"]).predict_proba(validate)[:, 1]))
        val_probs[name] = make_pipeline(name, best, with_cp).fit(train, train["Injury"]).predict_proba(validate)[:, 1]

        # 3. retrain on 2021-2025 with that setting, score once on 2026
        pipe = make_pipeline(name, best, with_cp).fit(train_val, train_val["Injury"])
        probs[name] = pipe.predict_proba(test)[:, 1]
        fitted[(name, label)] = (pipe, best)

    # ensemble = average ranking of the three models
    val_probs["Ensemble (average of 3)"] = np.mean([to_rank(p) for p in val_probs.values()], axis=0)
    probs["Ensemble (average of 3)"] = np.mean([to_rank(probs[n]) for n in MODELS], axis=0)

    for name, prob in probs.items():
        # 2. recall-focused cutoff from 2025: the score that catches TARGET_RECALL of 2025 injuries
        val_y = validate["Injury"].to_numpy()
        cutoff = np.quantile(val_probs[name][val_y == 1], 1 - TARGET_RECALL)
        flagged = (prob >= cutoff).astype(int)
        tn, fp, fn, tp = confusion_matrix(test["Injury"], flagged).ravel()
        low, high = pr_auc_range(test["Injury"], prob)
        rows.append({"model": name, "features": label,
                     "best setting": str(fitted[(name, label)][1]) if name in MODELS else "average of 3",
                     "val PR-AUC": average_precision_score(validate["Injury"], val_probs[name]),
                     "PR-AUC": average_precision_score(test["Injury"], prob),
                     "PR-AUC 95% low": low, "PR-AUC 95% high": high,
                     "ROC-AUC": roc_auc_score(test["Injury"], prob),
                     "recall at cutoff": tp / (tp + fn), "precision at cutoff": tp / (tp + fp),
                     "share of crashes flagged": flagged.mean(),
                     "TP": tp, "FP": fp, "FN": fn, "TN": tn})
        curves[(name, label)] = precision_recall_curve(test["Injury"], prob)
        test_probs[(name, label)] = (prob, flagged)

results = pd.DataFrame(rows).round(3)
results.to_csv(results_folder / "ensemble_model_results.csv", index=False)
print(results[["model", "features", "val PR-AUC", "PR-AUC", "PR-AUC 95% low", "PR-AUC 95% high", "ROC-AUC",
               "recall at cutoff", "precision at cutoff", "share of crashes flagged"]].to_string(index=False))

# precision-recall curves on 2026, one panel per feature set
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, label in zip(axes, ["with Crash With", "without Crash With"]):
    ax.axhline(test["Injury"].mean(), color="gray", linestyle="--", label="Guessing (PR-AUC 0.09)")
    for name in list(MODELS) + ["Ensemble (average of 3)"]:
        pr_auc = results.query("model == @name and features == @label")["PR-AUC"].item()
        precision, recall, _ = curves[(name, label)]
        ax.plot(recall, precision, label=f"{name} (PR-AUC {pr_auc:.2f})",
                linewidth=2.5 if name.startswith("Ensemble") else 1.2)
    ax.set_title(f"2026 test set, {label}")
    ax.set_xlabel("Recall (share of injury crashes caught)")
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].set_ylabel("Precision (share of flagged crashes that were injuries)")
fig.suptitle("Improved ADS injury models: precision-recall curves")
fig.tight_layout()
fig.savefig(fig_folder / "ensemble_pr_curves.png", dpi=150)

# confusion matrix for the ensemble at the recall-focused cutoff
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, label in zip(axes, ["with Crash With", "without Crash With"]):
    _, flagged = test_probs[("Ensemble (average of 3)", label)]
    ConfusionMatrixDisplay(confusion_matrix(test["Injury"], flagged),
                           display_labels=["No injury", "Injury"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Ensemble, {label}")
    ax.set_xlabel("Predicted (cutoff picked on 2025)")
    ax.set_ylabel("Actual")
fig.suptitle("2026 confusion matrices at the recall-focused cutoff")
fig.tight_layout()
fig.savefig(fig_folder / "ensemble_confusion_matrix.png", dpi=150)

# feature importance: gradient boosting trained on 2021-2024, measured on 2025
# (how much PR-AUC drops when one feature's values are shuffled)
best = fitted[("Gradient boosting", "with Crash With")][1]
gb = make_pipeline("Gradient boosting", best, True).fit(train, train["Injury"])
features = categorical_features + numerical_features
perm = permutation_importance(gb, validate[features], validate["Injury"], scoring="average_precision",
                              n_repeats=30, random_state=0)
importance = pd.Series(perm.importances_mean, index=features).sort_values()
importance.round(4).to_csv(results_folder / "ensemble_feature_importance.csv", header=["PR-AUC drop"])

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(importance.index, importance.values)
ax.axvline(0, color="gray", linewidth=1)
ax.set_title("Gradient boosting feature importance on 2025 (with Crash With)")
ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
fig.tight_layout()
fig.savefig(fig_folder / "ensemble_feature_importance.png", dpi=150)
print("\nsaved results/models/ensemble_*.csv and docs/figures/ensemble_*.png")

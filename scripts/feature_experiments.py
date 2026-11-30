# Test new engineered features for predicting injury in ADS crashes
# 1. pull extra columns from the raw SGO files (contact areas, other vehicle's movement, operator info)
# 2. build engineered features on the team's train / validate / test splits
# 3. compare feature sets with logistic regression and random forest
#    pick settings on 2025, retrain on 2021-2025, score once on 2026
# 4. save a results table and a chart of PR-AUC with 95% ranges
# SV = subject vehicle (the automated vehicle), CP = crash partner (what it hit)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

from injury_features import (load_splits, WEATHER, DIRECTION, IMPACT_POINTS, SIMPLIFIED_CAT, SIMPLIFIED_NUM,
                             CONTEXT_CAT, CONTEXT_NUM, DIR_MOVE)

root = Path(__file__).resolve().parent.parent
results_folder = root / "results" / "feature_experiments"
fig_folder = root / "docs" / "figures"
results_folder.mkdir(parents=True, exist_ok=True)
fig_folder.mkdir(parents=True, exist_ok=True)

TARGET_RECALL = 0.75  # cutoff picked on 2025 to catch about 75% of injuries

# 1-2. extra columns from the raw SGO files and engineered features, built in injury_features.py
# (shared with train_injury_models.py so both use the same definitions)
train, validate, test = load_splits()
train_val = pd.concat([train, validate], ignore_index=True)

# 3. feature sets to compare (feature groups are defined in injury_features.py)
# current = the features the team's models use now (without Crash With)
current = (["Roadway Type", "SV Pre-Crash Movement"], ["SV Precrash Speed (MPH)", "Wet Surface"] + WEATHER)

FEATURE_SETS = {  # name: (categorical columns, numeric columns)
    "Current features": current,
    "Simplified (speed bins, stopped, 1 bad-weather flag)": (SIMPLIFIED_CAT, SIMPLIFIED_NUM),
    "Simplified + direction of impact": (SIMPLIFIED_CAT, SIMPLIFIED_NUM + DIRECTION),
    "Simplified + other vehicle's movement": (SIMPLIFIED_CAT + ["CP movement"], SIMPLIFIED_NUM),
    "Simplified + context (Waymo, driverless, state)": (SIMPLIFIED_CAT + CONTEXT_CAT, SIMPLIFIED_NUM + CONTEXT_NUM),
    "Direction of impact + other vehicle's movement": DIR_MOVE,
    "Direction + movement + number of impact points": (DIR_MOVE[0], DIR_MOVE[1] + IMPACT_POINTS),
    "Crash With only": (["Crash With"], []),
    "Direction + movement + Crash With": (DIR_MOVE[0] + ["Crash With"], DIR_MOVE[1]),
}

# models and the settings to try for each
MODELS = {
    "Logistic regression": (lambda **p: LogisticRegression(class_weight="balanced", max_iter=5000, **p),
                            [{"C": c} for c in [0.01, 0.1, 1]]),
    "Random forest": (lambda **p: RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                                         random_state=0, n_jobs=-1, **p),
                      [{"min_samples_leaf": m, "max_depth": d} for m in [5, 10, 20] for d in [5, None]]),
}


# categorical columns: fill blanks with Unknown, then one-hot encode (rare values under 10 crashes grouped)
# numeric columns: fill blanks with the median, then scale
def make_pipeline(cats, nums, model):
    parts = []
    if cats:
        parts.append(("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
                                       ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                                min_frequency=10))]), cats))
    if nums:
        parts.append(("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), nums))
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", model)])


# 95% range for PR-AUC: resample the 2026 crashes 1000 times and take the middle 95% of scores
def pr_auc_range(y, prob, n=1000):
    y, prob = np.asarray(y), np.asarray(prob)
    rng = np.random.default_rng(0)
    scores = [average_precision_score(y[i], prob[i])
              for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(scores, [2.5, 97.5])


# 4. run every feature set with both models
rows = []
for set_name, (cats, nums) in FEATURE_SETS.items():
    for model_name, (make_model, settings) in MODELS.items():
        # pick settings on 2025
        best = None
        for s in settings:
            pipe = make_pipeline(cats, nums, make_model(**s)).fit(train, train["Injury"])
            val_prob = pipe.predict_proba(validate)[:, 1]
            score = average_precision_score(validate["Injury"], val_prob)
            if best is None or score > best[1]:
                best = (s, score, val_prob)

        # recall-focused cutoff: highest cutoff that still catches TARGET_RECALL of 2025 injuries
        val_y = validate["Injury"].to_numpy()
        cutoff = np.quantile(best[2][val_y == 1], 1 - TARGET_RECALL)

        # retrain on 2021-2025, test once on 2026
        pipe = make_pipeline(cats, nums, make_model(**best[0])).fit(train_val, train_val["Injury"])
        prob = pipe.predict_proba(test)[:, 1]
        # crashes at or above the cutoff are flagged as likely injury
        flagged = (prob >= cutoff).astype(int)
        low, high = pr_auc_range(test["Injury"], prob)
        # recall = share of real injuries caught, precision = share of flagged crashes that were injuries
        rows.append({
            "feature set": set_name, "model": model_name,
            "PR-AUC": average_precision_score(test["Injury"], prob),
            "PR-AUC 95% low": low, "PR-AUC 95% high": high,
            "recall at cutoff": recall_score(test["Injury"], flagged),
            "precision at cutoff": precision_score(test["Injury"], flagged, zero_division=0),
            "share of crashes flagged": flagged.mean(),
        })
        print(f"{set_name:55s} {model_name:20s} PR-AUC {rows[-1]['PR-AUC']:.3f}")

results = pd.DataFrame(rows).round(3)
results.to_csv(results_folder / "feature_set_results.csv", index=False)

# 5. chart: best model per feature set, with 95% ranges
# dashed line = guessing (the 2026 injury rate)
best_per_set = results.loc[results.groupby("feature set", sort=False)["PR-AUC"].idxmax()]
fig, ax = plt.subplots(figsize=(10, 6))
y = np.arange(len(best_per_set))[::-1]
ax.errorbar(best_per_set["PR-AUC"], y,
            xerr=[best_per_set["PR-AUC"] - best_per_set["PR-AUC 95% low"],
                  best_per_set["PR-AUC 95% high"] - best_per_set["PR-AUC"]],
            fmt="o", capsize=4)
ax.axvline(test["Injury"].mean(), color="gray", linestyle="--", label="Guessing")
ax.set_yticks(y)
ax.set_yticklabels(best_per_set["feature set"] + "  (" + best_per_set["model"].str.replace("Logistic regression", "LR").str.replace("Random forest", "RF") + ")")
ax.set_xlabel("PR-AUC on 2026 (dot = score, line = 95% range)")
ax.set_title("Which features help predict injury in ADS crashes?")
ax.legend(loc="upper right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(fig_folder / "feature_experiments.png", dpi=150)
print("\nsaved results/feature_experiments/feature_set_results.csv and docs/figures/feature_experiments.png")

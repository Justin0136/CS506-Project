# Other ideas tried after the improved models (see docs/ensemble_model.md)
#
# Each idea is compared with the current ensemble (average of logistic regression, random forest
# and gradient boosting) on two validation years:
#   train 2021-2023 -> check 2024      train 2021-2024 -> check 2025
# Rule (set before running): an idea is only adopted if it beats the current ensemble on BOTH years.
# 2026 is reported for transparency only, never used to choose.
# Run prepare_ads_model.py and ensemble_injury_model.py first (uses the settings ensemble_injury_model.py picked).

import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

import model_features
from model_features import build_preprocessor

root = Path(__file__).resolve().parent.parent
data_folder = root / "data" / "processed" / "model_input"
ads = pd.concat([pd.read_csv(data_folder / f) for f in ["train.csv", "validate.csv", "test.csv"]], ignore_index=True)
settings = pd.read_csv(root / "results" / "models" / "ensemble_model_results.csv")


# the three models with the settings ensemble_injury_model.py picked on 2025
def base_models(with_cp, balanced=True):
    label = "with Crash With" if with_cp else "without Crash With"
    best = {r["model"]: eval(r["best setting"]) for _, r in settings[settings["features"] == label].iterrows()
            if r["model"] != "Ensemble (average of 3)"}
    weight = "balanced" if balanced else None
    leaf, depth, feats = best["Random forest"]
    rate, gb_depth, trees = best["Gradient boosting"]
    return [
        Pipeline([("p", build_preprocessor(with_cp)), ("s", StandardScaler()),
                  ("m", LogisticRegression(class_weight=weight, max_iter=5000, C=best["Logistic regression"]))]),
        Pipeline([("p", build_preprocessor(with_cp)),
                  ("m", RandomForestClassifier(n_estimators=500, class_weight=weight, random_state=0, n_jobs=-1,
                                               min_samples_leaf=leaf, max_depth=depth, max_features=feats))]),
        Pipeline([("p", build_preprocessor(with_cp)),
                  ("m", HistGradientBoostingClassifier(learning_rate=rate, max_depth=gb_depth, max_iter=trees,
                                                       l2_regularization=1.0, class_weight=weight, random_state=0))]),
    ]


def to_rank(prob):
    return pd.Series(prob).rank(pct=True).to_numpy()


def average(models, test):
    return np.mean([to_rank(m.predict_proba(test)[:, 1]) for m in models], axis=0)


class LinearRegressionClassifier(BaseEstimator, ClassifierMixin):
    # linear regression on the 0/1 label, used like a classifier (score clipped to 0-1)
    def __init__(self, with_cp=True):
        self.with_cp = with_cp

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.model_ = Pipeline([("p", build_preprocessor(self.with_cp)), ("s", StandardScaler()),
                                ("m", LinearRegression())]).fit(X, y)
        return self

    def predict_proba(self, X):
        p = np.clip(self.model_.predict(X), 0, 1)
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# narrative text before the crash: keep sentences up to the first "contact" sentence,
# then drop any sentence with words about the outcome (injury, police, towing, ...)
raw = pd.concat([pd.read_csv(root / "data" / "raw" / f"{f}.csv", low_memory=False, encoding_errors="replace")
                 for f in ["ADS_archive", "ADS_current"]])
raw = raw.sort_values(["Report ID", "Report Version"], kind="stable").drop_duplicates("Report ID", keep="last")
CONTACT = re.compile(r"made contact|contact with|struck|collided|impacted|\bimpact\b", re.I)
OUTCOME = re.compile(r"injur|pain|hospital|ambulance|\bems\b|medic|hurt|treat|transport|police|officer|airbag|air bag|"
                     r"tow|damage|complain|fatal|paramedic|emergency|evaluat|sore|bleed|wound|minor|moderate|serious", re.I)


def pre_contact(text):
    text = re.sub(r"\[REDACTED[^\]]*\]|\[XXX\]", " ", str(text) if pd.notna(text) else "")
    keep = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        keep.append(sentence)
        if CONTACT.search(sentence):
            break
    return " ".join(s for s in keep if not OUTCOME.search(s))


ads["Narrative before contact"] = ads["Report ID"].map(raw.set_index("Report ID")["Narrative"]).map(pre_contact)
# Matthew's time of day and seat-belt features (same definitions as feature_experiments.py)
raw_by_id = raw.set_index("Report ID")
hour = pd.to_datetime(raw_by_id["Incident Time (24:00)"].astype("string").str.strip(), format="%H:%M", errors="coerce").dt.hour
time_of_day = pd.Series(np.select([hour.between(7, 9), hour.between(10, 15), hour.between(16, 19), hour.ge(20) | hour.le(6)],
                                  ["Morning rush", "Midday", "Evening rush", "Night"], default="Unknown"), index=raw_by_id.index)
belt = raw_by_id["SV Were All Passengers Belted?"].combine_first(raw_by_id["Were All Passengers Belted?"]).fillna("").astype(str).str.strip().str.lower()
belt_status = pd.Series(np.select([belt.str.contains("no passengers|no passenger"), belt.str.contains("not belted|no, see narrative|not all"),
                                   belt.str.contains("all belted|^yes$")],
                                  ["No passengers in subject vehicle", "Not all belted", "All belted"], default="Unknown"), index=raw_by_id.index)
ads["Time of day"] = ads["Report ID"].map(time_of_day)
ads["Passenger belt status"] = ads["Report ID"].map(belt_status)

print("Outcome words left in filtered narratives:", ads["Narrative before contact"].str.contains(OUTCOME).sum())


def run(idea, train, test, with_cp):
    if idea == "Current ensemble":
        return average([m.fit(train, train["Injury"]) for m in base_models(with_cp)], test)

    if idea == "Stacking (logistic regression on top)":
        stack = StackingClassifier([(str(i), m) for i, m in enumerate(base_models(with_cp))],
                                   final_estimator=LogisticRegression(max_iter=5000),
                                   cv=StratifiedKFold(5, shuffle=True, random_state=0))
        return stack.fit(train, train["Injury"]).predict_proba(test)[:, 1]

    if idea == "Logistic + linear regression -> random forest":
        stack = StackingClassifier([("logistic", base_models(with_cp)[0]), ("linear", LinearRegressionClassifier(with_cp))],
                                   final_estimator=RandomForestClassifier(n_estimators=500, min_samples_leaf=20,
                                                                          class_weight="balanced", random_state=0, n_jobs=-1),
                                   cv=StratifiedKFold(5, shuffle=True, random_state=0))
        return stack.fit(train, train["Injury"]).predict_proba(test)[:, 1]

    if idea.startswith("Weight recent years"):
        # each year back counts 1/1.5 or 1/2 as much as the most recent training year
        factor = float(idea.split("x")[1].rstrip(")"))
        weight = (factor ** (train["Incident Year"] - train["Incident Year"].max())).to_numpy()
        return average([m.fit(train, train["Injury"], m__sample_weight=weight) for m in base_models(with_cp)], test)

    if idea == "Train on last 2 years only":
        recent = train[train["Incident Year"] >= train["Incident Year"].max() - 1]
        return average([m.fit(recent, recent["Injury"]) for m in base_models(with_cp)], test)

    if idea == "Monotonic constraints (gradient boosting)":
        models = base_models(with_cp)
        gb = models[2]
        gb.steps[0] = ("p", build_preprocessor(with_cp).set_output(transform="pandas"))
        names = gb.steps[0][1].fit(train).get_feature_names_out()
        # risk can only go up with these
        rules = {"categorical__Crash With group_person": 1, "numeric__Occupied": 1,
                 "numeric__CP front": 1, "numeric__Head-on": 1}
        gb.set_params(m__monotonic_cst={k: v for k, v in rules.items() if k in names})
        return average([m.fit(train, train["Injury"]) for m in models], test)

    if idea == "Separate models for empty / occupied":
        prob = np.zeros(len(test))
        for occupied in [0, 1]:
            tr = train[train["Occupied"].fillna(1) == occupied]
            rows = (test["Occupied"].fillna(1) == occupied).to_numpy()
            # no class balancing so the two groups' probabilities are on the same scale
            models = [m.fit(tr, tr["Injury"]) for m in base_models(with_cp, balanced=False)]
            prob[rows] = np.mean([m.predict_proba(test[rows])[:, 1] for m in models], axis=0)
        return prob

    if idea in ["Add time of day", "Add seat-belt status", "Add time of day + seat-belt status"]:
        extra = {"Add time of day": ["Time of day"], "Add seat-belt status": ["Passenger belt status"],
                 "Add time of day + seat-belt status": ["Time of day", "Passenger belt status"]}[idea]
        original = model_features.categorical_features
        model_features.categorical_features = original + extra
        try:
            return average([m.fit(train, train["Injury"]) for m in base_models(with_cp)], test)
        finally:
            model_features.categorical_features = original

    if idea == "Add narrative text before contact":
        text = Pipeline([("t", TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=3000, sublinear_tf=True)),
                         ("m", LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000))])
        text_prob = text.fit(train["Narrative before contact"], train["Injury"]).predict_proba(test["Narrative before contact"])[:, 1]
        probs = [m.fit(train, train["Injury"]).predict_proba(test)[:, 1] for m in base_models(with_cp)]
        return np.mean([to_rank(p) for p in probs + [text_prob]], axis=0)


IDEAS = ["Current ensemble", "Stacking (logistic regression on top)", "Logistic + linear regression -> random forest",
         "Weight recent years (x1.5)", "Weight recent years (x2)", "Train on last 2 years only",
         "Monotonic constraints (gradient boosting)", "Separate models for empty / occupied",
         "Add narrative text before contact", "Add time of day", "Add seat-belt status", "Add time of day + seat-belt status"]

rows = []
for with_cp in [True, False]:
    for idea in IDEAS:
        row = {"features": "with Crash With" if with_cp else "without Crash With", "idea": idea}
        for year in [2024, 2025, 2026]:
            train = ads[ads["Incident Year"] < year]
            test = ads[ads["Incident Year"] == year]
            row[f"PR-AUC {year}" + (" (test)" if year == 2026 else "")] = average_precision_score(
                test["Injury"], run(idea, train, test, with_cp))
        rows.append(row)
        print(f"{row['features']:20s} {idea:48s} " + "  ".join(f"{v:.3f}" for k, v in row.items() if k.startswith("PR")))

results = pd.DataFrame(rows)
current = results[results["idea"] == "Current ensemble"].set_index("features")
results["beats current on both validation years"] = [
    (r["PR-AUC 2024"] > current.loc[r["features"], "PR-AUC 2024"] + 0.001)
    and (r["PR-AUC 2025"] > current.loc[r["features"], "PR-AUC 2025"] + 0.001)
    for _, r in results.iterrows()]
results.round(3).to_csv(root / "results" / "models" / "model_idea_comparison.csv", index=False)
print("\nsaved results/models/model_idea_comparison.csv")

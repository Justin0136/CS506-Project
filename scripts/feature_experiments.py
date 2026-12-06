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

root = Path(__file__).resolve().parent.parent
input_folder = root / "data" / "processed" / "model_input"
raw_folder = root / "data" / "raw"
results_folder = root / "results" / "feature_experiments"
fig_folder = root / "docs" / "figures"
results_folder.mkdir(parents=True, exist_ok=True)
fig_folder.mkdir(parents=True, exist_ok=True)

TARGET_RECALL = 0.75  # cutoff picked on 2025 to catch about 75% of injuries

# 1. extra columns from the raw SGO files (read from the raw ADS files)
# keep only the latest version of each report so each crash appears once
raw = pd.concat([pd.read_csv(raw_folder / f"{f}.csv", low_memory=False, encoding_errors="replace")
                 for f in ["ADS_archive", "ADS_current"]])
raw = (raw.sort_values(["Report ID", "Report Version"], kind="stable")
          .drop_duplicates("Report ID", keep="last").set_index("Report ID"))


# direction of impact for one vehicle (prefix = "SV" or "CP")
# the raw data has one Y/N column per contact area, e.g. "SV Contact Area - Front Left"
# front = any front area hit, rear = any rear area hit, side = left or right side hit
# impact points = how many areas were hit in total
def zones(prefix):
    def hit(*sides):
        cols = [f"{prefix} Contact Area - {s}" for s in sides]
        return raw[cols].eq("Y").any(axis=1).astype(int)
    out = pd.DataFrame({
        f"{prefix} front": hit("Front", "Front Left", "Front Right"),
        f"{prefix} rear": hit("Rear", "Rear Left", "Rear Right"),
        f"{prefix} side": hit("Left", "Right"),
    })
    all_areas = [c for c in raw.columns if c.startswith(f"{prefix} Contact Area") and "Unknown" not in c]
    out[f"{prefix} impact points"] = raw[all_areas].eq("Y").sum(axis=1)
    return out


extra = pd.concat([zones("SV"), zones("CP")], axis=1)

# Incident time: binned into 4 groups (morning rush, midday, evening rush, night)
incident_time = pd.to_datetime(
    raw["Incident Time (24:00)"].astype("string").str.strip(),
    format="%H:%M",
    errors="coerce"
)
hour = incident_time.dt.hour
extra["Time of day"] = np.select(
    [
        hour.between(7, 9),
        hour.between(10, 15),
        hour.between(16, 19),
        hour.ge(20) | hour.le(6),
    ],
    ["Morning rush", "Midday", "Evening rush", "Night"],
    default="Unknown"
)

# Seat-belt fields have different names/wording in the archive and current files.
# Keep "No passengers" separate from "Not all belted"; unclear/missing reports stay Unknown.
belt_raw = raw["SV Were All Passengers Belted?"].combine_first(
    raw["Were All Passengers Belted?"]
).fillna("").astype(str).str.strip().str.lower()

extra["Passenger belt status"] = np.select(
    [
        belt_raw.str.contains("no passengers|no passenger", regex=True),
        belt_raw.str.contains("not belted|no, see narrative|not all", regex=True),
        belt_raw.str.contains("all belted|^yes$", regex=True),
    ],
    ["No passengers in subject vehicle", "Not all belted", "All belted"],
    default="Unknown"
)

# what the other vehicle was doing right before the crash (e.g. proceeding straight, backing, parked)
extra["CP movement"] = raw["CP Pre-Crash Movement"]
# 1 if the company running the vehicle is Waymo
extra["Waymo"] = raw["Operating Entity"].fillna("").str.contains("waymo", case=False).astype(int)
# 1 if no one was in the vehicle and it was only monitored remotely
extra["Driverless (remote only)"] = raw["Driver / Operator Type"].eq("Remote (Commercial / Test)").astype(int)
# main testing states kept, all others grouped as Other
extra["State"] = raw["State"].str.strip().where(lambda s: s.isin(["CA", "AZ", "TX"]), "Other")

# 2. load the team's splits and build engineered features
# Crash With has many small groups, so combine them into a few bigger ones
CRASH_WITH_GROUP = {
    "Non-Motorist: Cyclist": "person", "Non-Motorist: Pedestrian": "person", "Non-Motorist: Other": "person",
    "Motorcycle": "motorcycle",
    "Passenger Car": "car", "SUV": "car", "Pickup Truck": "car", "Van": "car", "First Responder Vehicle": "car",
    "Heavy Truck": "big vehicle", "Bus": "big vehicle",
    "Other Fixed Object": "object", "Pole / Tree": "object", "Animal": "object",
}


def build(df):
    # add the extra raw columns by matching Report ID
    # splits already have some of these columns
    df = df.drop(columns=extra.columns, errors="ignore").join(extra, on="Report ID")
    speed = df["SV Precrash Speed (MPH)"]
    # most ADS crashes happen at 0 mph, so stopped gets its own flag
    df["Stopped"] = (speed == 0).astype(int)
    # speed in mph groups instead of exact speed
    df["Speed bin"] = pd.cut(speed, [-0.1, 0, 10, 25, 200], labels=["0", "1-10", "11-25", "26+"]).astype(str)
    df["Crash With group"] = df["Crash With"].map(CRASH_WITH_GROUP).fillna("other")
    # one flag for any bad weather instead of separate weather columns
    df["Bad weather"] = df[["Weather - Rain", "Weather - Snow", "Weather - Fog/Smoke/Haze Combined",
                            "Weather - Severe Wind"]].max(axis=1)
    # crash types made by combining columns
    # rear-ended while stopped = vehicle at 0 mph and hit in the rear
    df["Rear-ended while stopped"] = (df["Stopped"] & df["SV rear"]).astype(int)
    # head-on = front of both vehicles hit
    df["Head-on"] = (df["SV front"] & df["CP front"]).astype(int)
    # side impact = side of either vehicle hit
    df["Side impact"] = (df["SV side"] | df["CP side"]).astype(int)
    return df


train, validate, test = [build(pd.read_csv(input_folder / f)) for f in ["train.csv", "validate.csv", "test.csv"]]
train_val = pd.concat([train, validate], ignore_index=True)

# 3. feature sets to compare
# current = the features the team's models use now (without Crash With)
current = (["Roadway Type", "SV Pre-Crash Movement"],
           ["SV Precrash Speed (MPH)", "Wet Surface"] + [c for c in train.columns if c.startswith("Weather")])
# direction of impact: which side of each vehicle was hit, and crash types built from it
direction = ["SV front", "SV rear", "SV side", "CP front", "CP rear", "CP side",
             "Rear-ended while stopped", "Head-on", "Side impact"]
# number of areas hit: strong, but partly measures how severe the crash was, so it is kept separate
impact_points = ["SV impact points", "CP impact points"]
# simplified = current features with speed bins, a stopped flag and one bad-weather flag
simplified_num = ["Stopped", "Bad weather", "Wet Surface"]
simplified_cat = ["Roadway Type", "SV Pre-Crash Movement", "Speed bin"]
# context = who ran the vehicle and where
context_num, context_cat = ["Waymo", "Driverless (remote only)"], ["State"]
# direction + movement = simplified + direction of impact + other vehicle's movement
dir_move = (simplified_cat + ["CP movement"], simplified_num + direction)

# time of day and seatbelts
time_cat = ["Time of day"]
belt_cat = ["Passenger belt status"]

FEATURE_SETS = {  # name: (categorical columns, numeric columns)
    "Current features": current,
    "Simplified (speed bins, stopped, 1 bad-weather flag)": (simplified_cat, simplified_num),
    "Simplified + direction of impact": (simplified_cat, simplified_num + direction),
    "Simplified + other vehicle's movement": (simplified_cat + ["CP movement"], simplified_num),
    "Simplified + context (Waymo, driverless, state)": (simplified_cat + context_cat, simplified_num + context_num),
    "Direction of impact + other vehicle's movement": dir_move,
    "Direction + movement + number of impact points": (dir_move[0], dir_move[1] + impact_points),
    "Crash With only": (["Crash With"], []),
    "Direction + movement + Crash With": (dir_move[0] + ["Crash With"], dir_move[1]),
    "Time of day": (time_cat, []),
    "Seat-belt status": (belt_cat, []),
    "Time of day + seat-belt status": (time_cat + belt_cat, []),
    "Direction + movement + time + belt status":
            (dir_move[0] + time_cat + belt_cat, dir_move[1]),
    "Direction + movement + Crash With + time + belt status":
        (dir_move[0] + ["Crash With"] + time_cat + belt_cat, dir_move[1]),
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

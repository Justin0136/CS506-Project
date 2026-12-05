# Shared feature building for the ADS injury models
# 1. read the latest version of each report from the raw ADS files
# 2. build the engineered features from the feature experiments (direction of impact, other vehicle's movement, ...)
# 3. feature lists for each model configuration
# Nothing here looks at the Injury label. Filling blanks, one-hot encoding and scaling are learned from
# training data, so they stay inside the model pipeline (model_features.py)
# SV = subject vehicle (the automated vehicle), CP = crash partner (what it hit)

import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parent.parent
raw_folder = root / "data" / "raw"
split_folder = root / "data" / "processed" / "model_input"

TARGET = "Injury"
# kept in the data for tracking and splitting, never used as model inputs
ID_COLUMNS = ["Report ID", "Same Incident ID", "Incident Date", "Incident Year"]


# keep only the latest version of each report so each crash appears once
def load_raw_latest(folder=raw_folder):
    raw = pd.concat([pd.read_csv(folder / f"{f}.csv", low_memory=False, encoding_errors="replace")
                     for f in ["ADS_archive", "ADS_current"]])
    return (raw.sort_values(["Report ID", "Report Version"], kind="stable")
               .drop_duplicates("Report ID", keep="last").set_index("Report ID"))


# direction of impact for one vehicle (prefix = "SV" or "CP")
# the raw data has one Y/N column per contact area, e.g. "SV Contact Area - Front Left"
# front = any front area hit, rear = any rear area hit, side = left or right side hit
# impact points = how many areas were hit in total
# a blank, missing or "Unknown" contact area counts as not hit (0)
def contact_zones(raw, prefix):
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


# extra columns from the raw files, one row per Report ID
def build_raw_extras(raw):
    extra = pd.concat([contact_zones(raw, "SV"), contact_zones(raw, "CP")], axis=1)
    # what the other vehicle was doing right before the crash (e.g. proceeding straight, backing, parked)
    extra["CP movement"] = raw["CP Pre-Crash Movement"]
    # 1 if the company running the vehicle is Waymo
    extra["Waymo"] = raw["Operating Entity"].fillna("").str.contains("waymo", case=False).astype(int)
    # 1 if no one was in the vehicle and it was only monitored remotely
    extra["Driverless (remote only)"] = raw["Driver / Operator Type"].eq("Remote (Commercial / Test)").astype(int)
    # main testing states kept, all others grouped as Other
    extra["State"] = raw["State"].str.strip().where(lambda s: s.isin(["CA", "AZ", "TX"]), "Other")
    return extra


# Crash With has many small groups, so combine them into a few bigger ones
CRASH_WITH_GROUP = {
    "Non-Motorist: Cyclist": "person", "Non-Motorist: Pedestrian": "person", "Non-Motorist: Other": "person",
    "Motorcycle": "motorcycle",
    "Passenger Car": "car", "SUV": "car", "Pickup Truck": "car", "Van": "car", "First Responder Vehicle": "car",
    "Heavy Truck": "big vehicle", "Bus": "big vehicle",
    "Other Fixed Object": "object", "Pole / Tree": "object", "Animal": "object",
}


def add_features(df, extra):
    # every crash must match exactly one raw report, so the join cannot add, drop or mix up rows
    if extra.index.duplicated().any():
        raise ValueError("raw extras have duplicate Report IDs")
    unmatched = ~df["Report ID"].isin(extra.index)
    if unmatched.any():
        raise ValueError(f"{unmatched.sum()} crashes have no raw report")
    n = len(df)
    # The team's current splits also carry engineered columns. Rebuild those used by this experiment.
    df = df.drop(columns=df.columns.intersection(extra.columns)).join(extra, on="Report ID")
    assert len(df) == n

    speed = df["SV Precrash Speed (MPH)"]
    # most ADS crashes happen at 0 mph, so stopped gets its own flag
    df["Stopped"] = (speed == 0).astype(int)
    # speed in mph groups instead of exact speed
    # missing speed (9 crashes) stays missing with pandas 3 and is filled as "Unknown" in the model pipeline;
    # pandas < 3 turns it into the text "nan" instead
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


# the team's train (2021-2024), validate (2025) and test (2026) splits with the engineered features added
def load_splits(splits=split_folder, raw=raw_folder):
    extra = build_raw_extras(load_raw_latest(raw))
    return [add_features(pd.read_csv(splits / f), extra) for f in ["train.csv", "validate.csv", "test.csv"]]


# feature groups (categorical columns, numeric columns)
WEATHER = ["Weather - Clear", "Weather - Cloudy", "Weather - Rain", "Weather - Severe Wind",
           "Weather - Snow", "Weather - Fog/Smoke/Haze Combined"]
# Historical ADS baseline inputs from before the team's final feature set.
ORIGINAL_CATEGORICAL = ["Crash With", "Roadway Type", "SV Pre-Crash Movement"]
ORIGINAL_NUMERICAL = ["SV Precrash Speed (MPH)"] + WEATHER + ["Wet Surface", "Model Year", "Vehicle Age"]
# direction of impact: which side of each vehicle was hit, and crash types built from it
DIRECTION = ["SV front", "SV rear", "SV side", "CP front", "CP rear", "CP side",
             "Rear-ended while stopped", "Head-on", "Side impact"]
# number of areas hit: strong, but partly measures how severe the crash was, so it is kept separate
IMPACT_POINTS = ["SV impact points", "CP impact points"]
# simplified = current features with speed bins, a stopped flag and one bad-weather flag
SIMPLIFIED_CAT = ["Roadway Type", "SV Pre-Crash Movement", "Speed bin"]
SIMPLIFIED_NUM = ["Stopped", "Bad weather", "Wet Surface"]
# context = who ran the vehicle and where
CONTEXT_CAT, CONTEXT_NUM = ["State"], ["Waymo", "Driverless (remote only)"]
# direction + movement = simplified + direction of impact + other vehicle's movement
DIR_MOVE = (SIMPLIFIED_CAT + ["CP movement"], SIMPLIFIED_NUM + DIRECTION)

# configurations for the main injury models: name -> (categorical columns, numeric columns)
# "Original" keeps the inputs of the first ADS models (including model year and vehicle age)
# "New" is the direction + movement set from the feature experiments: no model year, vehicle age,
# impact points, operator or state
MODEL_CONFIGS = {
    "Original + Crash With": (ORIGINAL_CATEGORICAL, ORIGINAL_NUMERICAL),
    "Original, no Crash With": (ORIGINAL_CATEGORICAL[1:], ORIGINAL_NUMERICAL),
    "New + Crash With": (DIR_MOVE[0] + ["Crash With"], DIR_MOVE[1]),
    "New, no Crash With": DIR_MOVE,
    "Crash With only": (["Crash With"], []),
}


def check_inputs(cats, nums):
    cols = list(cats) + list(nums)
    leaks = set(cols) & set(ID_COLUMNS + [TARGET])
    if leaks:
        raise ValueError(f"not allowed as model inputs: {sorted(leaks)}")
    if len(set(cols)) != len(cols):
        raise ValueError("a column is listed twice")
    return cols

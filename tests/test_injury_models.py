# Checks for the shared injury features and the cutoff / metric helpers
# Run: python tests/test_injury_models.py   (or pytest tests/)

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from injury_features import (MODEL_CONFIGS, ID_COLUMNS, TARGET, add_features, build_raw_extras,
                             check_inputs, contact_zones, load_splits, split_folder)
from model_features import build_preprocessor, categorical_features, numerical_features
from train_injury_models import at_cutoff, pick_cutoff

AREAS = ["Front", "Front Left", "Front Right", "Rear", "Rear Left", "Rear Right", "Left", "Right",
         "Top", "Bottom", "Unknown"]


def fake_raw():
    # three reports: front + top hit on the SV / only "Unknown" marked / missing (NaN) contact areas
    rows = {"A": {"Front": "Y", "Top": "Y"}, "B": {"Unknown": "Y"}, "C": None}
    data = {}
    for prefix in ["SV", "CP"]:
        for area in AREAS:
            data[f"{prefix} Contact Area - {area}"] = [
                np.nan if marks is None else marks.get(area, " ") for marks in rows.values()]
    data["CP Contact Area - Rear"] = ["Y", " ", np.nan]
    raw = pd.DataFrame(data, index=pd.Index(list(rows), name="Report ID"))
    raw["CP Pre-Crash Movement"] = ["Backing", np.nan, "Unknown"]
    raw["Operating Entity"] = ["Waymo LLC", "Zoox", np.nan]
    raw["Driver / Operator Type"] = ["Remote (Commercial / Test)", "In-Vehicle", np.nan]
    raw["State"] = ["CA ", "NV", "AZ"]
    return raw


def fake_split(ids, speeds):
    df = pd.DataFrame({"Report ID": ids, "SV Precrash Speed (MPH)": speeds, "Crash With": "SUV", TARGET: 0})
    for col in ["Weather - Rain", "Weather - Snow", "Weather - Fog/Smoke/Haze Combined", "Weather - Severe Wind"]:
        df[col] = 0
    return df


def test_contact_zones_blank_unknown_and_missing_count_as_not_hit():
    z = contact_zones(fake_raw(), "SV")
    assert z.loc["A"].tolist() == [1, 0, 0, 2]  # front, rear, side, impact points (front + top)
    assert z.loc["B"].tolist() == [0, 0, 0, 0]  # "Unknown" is not counted as an impact point
    assert z.loc["C"].tolist() == [0, 0, 0, 0]


def test_engineered_crash_types():
    df = add_features(fake_split(["A", "B", "C"], [0, np.nan, 30]), build_raw_extras(fake_raw()))
    # A: SV front, CP front + rear -> head-on; stopped but SV rear not hit -> not rear-ended while stopped
    assert df["Head-on"].tolist() == [1, 0, 0]
    assert df["Rear-ended while stopped"].tolist() == [0, 0, 0]
    assert df["Stopped"].tolist() == [1, 0, 0]
    assert df["Speed bin"][[0, 2]].tolist() == ["0", "26+"]
    assert pd.isna(df["Speed bin"][1]) or df["Speed bin"][1] == "nan"
    assert df["Waymo"].tolist() == [1, 0, 0]
    assert df["State"].tolist() == ["CA", "Other", "AZ"]


def test_join_keeps_rows_and_rejects_unmatched_reports():
    extra = build_raw_extras(fake_raw())
    assert len(add_features(fake_split(["C", "A"], [1, 2]), extra)) == 2
    try:
        add_features(fake_split(["A", "Z"], [1, 2]), extra)
    except ValueError:
        pass
    else:
        raise AssertionError("unmatched Report ID should raise")


def test_model_configs_use_only_allowed_columns():
    for name, (cats, nums) in MODEL_CONFIGS.items():
        cols = check_inputs(cats, nums)
        assert not set(cols) & set(ID_COLUMNS + [TARGET]), name
        if "no Crash With" in name:
            assert "Crash With" not in cols, name
    for name in ["New + Crash With", "New, no Crash With"]:
        cols = set(sum(MODEL_CONFIGS[name], []))
        excluded = {"Model Year", "Vehicle Age", "SV impact points", "CP impact points", "Waymo",
                    "Driverless (remote only)", "State"}
        assert not cols & excluded, name
    assert sum(MODEL_CONFIGS["Crash With only"], []) == ["Crash With"]
    try:
        check_inputs(["Crash With"], [TARGET])
    except ValueError:
        pass
    else:
        raise AssertionError("the label should be rejected as an input")


def test_default_preprocessor_unchanged():
    prep = build_preprocessor(with_crash_partner=False)
    cols = {name: c for name, _, c in prep.transformers}
    assert cols["categorical"] == [c for c in categorical_features if c != "Crash With group"]
    assert cols["numeric"] == numerical_features
    assert [name for name, _, _ in build_preprocessor(categorical=["Crash With"], numerical=[]).transformers] \
        == ["categorical"]


def test_cutoff_with_ties_reaches_target_recall():
    # 4 injuries; the top two scores catch 50%, so the tie at 0.5 must be flagged together
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    prob = np.array([0.9, 0.8, 0.5, 0.5, 0.5, 0.2, 0.1, 0.1])
    cutoff = pick_cutoff(y, prob, 0.75)
    assert cutoff == 0.5
    m = at_cutoff(y, prob, cutoff)
    assert (m["TP"], m["FP"], m["FN"], m["TN"]) == (4, 1, 0, 3)
    assert m["recall"] == 1.0 and m["share flagged"] == 5 / 8
    assert pick_cutoff(y, prob, 0.5) == 0.8


def test_real_splits_unchanged():
    if not (split_folder / "train.csv").exists():
        return
    train, validate, test = load_splits()
    assert [len(train), len(validate), len(test)] == [1017, 1011, 850]
    assert [int(d[TARGET].sum()) for d in (train, validate, test)] == [101, 101, 79]
    assert train["Incident Year"].max() <= 2024
    assert set(validate["Incident Year"]) == {2025} and set(test["Incident Year"]) == {2026}


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} checks passed")

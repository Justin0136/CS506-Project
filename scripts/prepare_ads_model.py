import numpy as np
import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent.parent / "data"
output_folder = data_folder / "processed" / "model_input"
output_folder.mkdir(parents=True, exist_ok=True)

ads = pd.read_csv(data_folder / "processed" / "ads_model.csv")

print("ADS crashes:", len(ads))

ads["Incident Year"] = pd.to_datetime(ads["Incident Date"].str.title(), format="%b-%Y").dt.year

raw = pd.concat([
    pd.read_csv(data_folder / "raw" / "ADS_archive.csv", low_memory=False, encoding_errors="replace"),
    pd.read_csv(data_folder / "raw" / "ADS_current.csv", low_memory=False, encoding_errors="replace")
])

# latest version of each report
raw = raw.sort_values(["Report ID", "Report Version"], kind="stable").drop_duplicates(subset="Report ID", keep="last")
raw = raw.set_index("Report ID")

ads = ads.join(raw["Model Year"], on="Report ID")

print("\nMissing model years:", ads["Model Year"].isna().sum())

# newer model year than crash -> age 0
ads["Vehicle Age"] = (ads["Incident Year"] - ads["Model Year"]).clip(lower=0)

# SV = ADS vehicle, CP = crash partner
# which side of each vehicle was hit
for prefix in ["SV", "CP"]:
    for side, areas in [("front", ["Front", "Front Left", "Front Right"]),
                        ("rear", ["Rear", "Rear Left", "Rear Right"]),
                        ("side", ["Left", "Right"])]:
        hit = raw[[f"{prefix} Contact Area - {a}" for a in areas]].eq("Y").any(axis=1).astype(int)
        ads[f"{prefix} {side}"] = ads["Report ID"].map(hit)

ads["CP movement"] = ads["Report ID"].map(raw["CP Pre-Crash Movement"])

# anyone inside the ADS vehicle (archive and current files word "no passengers" differently)
belted = raw["SV Were All Passengers Belted?"].fillna(raw["Were All Passengers Belted?"])
occupied = pd.Series(np.select(
    [belted.str.contains("No Passenger", case=False, na=False),
     belted.str.contains("Yes|Belted|No, see", case=False, na=False)],
    [0, 1], default=np.nan), index=raw.index)
ads["Occupied"] = ads["Report ID"].map(occupied)

print("\nOccupied:")
print(ads["Occupied"].value_counts(dropna=False))

speed = ads["SV Precrash Speed (MPH)"]
ads["Stopped"] = (speed == 0).astype(int)
ads["Speed bin"] = pd.cut(speed, [-0.1, 0, 10, 25, 200], labels=["0", "1-10", "11-25", "26+"]).astype(str)

crash_with_groups = {
    "Non-Motorist: Cyclist": "person", "Non-Motorist: Pedestrian": "person", "Non-Motorist: Other": "person",
    "Motorcycle": "motorcycle",
    "Passenger Car": "car", "SUV": "car", "Pickup Truck": "car", "Van": "car", "First Responder Vehicle": "car",
    "Heavy Truck": "big vehicle", "Bus": "big vehicle",
    "Other Fixed Object": "object", "Pole / Tree": "object", "Animal": "object"
}
ads["Crash With group"] = ads["Crash With"].map(crash_with_groups).fillna("other")

ads["Head-on"] = (ads["SV front"] & ads["CP front"]).astype(int)
ads["Side impact"] = (ads["SV side"] | ads["CP side"]).astype(int)
ads["Rear-ended while stopped"] = (ads["Stopped"] & ads["SV rear"]).astype(int)

# split by year: train 2021-2024, validate 2025, test 2026
train = ads[ads["Incident Year"] <= 2024]
validate = ads[ads["Incident Year"] == 2025]
test = ads[ads["Incident Year"] == 2026]

print("\nCrashes per year:")
print(pd.crosstab(ads["Incident Year"], ads["Injury"]))

for name, df in [("Train", train), ("Val", validate), ("Test", test)]:
    print(f"\n{name}: {len(df)} crashes, {df['Injury'].sum()} injuries, "
          f"{df['Injury'].mean():.1%} injury rate")

overlap = (
    set(train["Report ID"]) & set(validate["Report ID"])
    | set(train["Report ID"]) & set(test["Report ID"])
    | set(validate["Report ID"]) & set(test["Report ID"])
)

print("\nCrashes in more than one split:", len(overlap))

train.to_csv(output_folder / "train.csv", index=False)
validate.to_csv(output_folder / "validate.csv", index=False)
test.to_csv(output_folder / "test.csv", index=False)

print("\nSaved train, val, and test splits to:", output_folder)

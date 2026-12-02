import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import chi2_contingency

# which crash features are linked to injury? (nov check-in feedback)
# uses 2021-2025 only so the 2026 test set stays untouched
# run prepare_ads_model.py first

root = Path(__file__).resolve().parent.parent
data_folder = root / "data" / "processed" / "model_input"
results_folder = root / "results" / "injury_rates"
results_folder.mkdir(parents=True, exist_ok=True)

ads = pd.concat([pd.read_csv(data_folder / "train.csv"), pd.read_csv(data_folder / "validate.csv")], ignore_index=True)

print("Crashes:", len(ads), "| injury rate:", f"{ads['Injury'].mean():.1%}")

features = [
    "Crash With group", "Occupied", "CP movement", "SV Pre-Crash Movement", "Roadway Type", "Speed bin",
    "Side impact", "Head-on", "Rear-ended while stopped", "Weather - Clear", "Weather - Rain", "Wet Surface",
    "Vehicle Age"
]

rows = []
for col in features:
    values = ads[col].fillna("Unknown").astype(str)
    table = pd.crosstab(values, ads["Injury"])

    # chi-square test: is injury rate different across the values of this feature?
    chi2, p, _, _ = chi2_contingency(table)

    # Cramer's V: strength of the link (0 = none, 1 = perfect)
    strength = np.sqrt(chi2 / (len(ads) * (min(table.shape) - 1)))

    # injury rate for values with at least 30 crashes
    rates = ads.groupby(values)["Injury"].agg(["mean", "size"])
    rates = rates[rates["size"] >= 30]

    rows.append({
        "feature": col,
        "link strength (Cramer's V)": round(strength, 3),
        "p-value": round(p, 4),
        "share with most common value": round(values.value_counts(normalize=True).iloc[0], 2),
        "lowest injury rate": f"{rates['mean'].min():.0%} ({rates['mean'].idxmin()})",
        "highest injury rate": f"{rates['mean'].max():.0%} ({rates['mean'].idxmax()})"
    })

links = pd.DataFrame(rows).sort_values("link strength (Cramer's V)", ascending=False)

print("\nLink between each feature and injury:")
print(links.to_string(index=False))

# combinations: occupancy matters most in car crashes
occupancy = ads["Occupied"].map({1: "occupied", 0: "empty"})
combo = ads.groupby([ads["Crash With group"], occupancy])["Injury"].agg(["mean", "size"]).round(3)

print("\nInjury rate by crash partner and whether anyone was in the ADS vehicle:")
print(combo)

links.to_csv(results_folder / "injury_correlations.csv", index=False)
combo.to_csv(results_folder / "injury_by_partner_and_occupancy.csv")

print("\nSaved results to:", results_folder)

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# features used by injury models
# left out incident year since every 2026 test would have a year the model was not trained on
categorical_features = [
    "Crash With group",
    "Roadway Type",
    "SV Pre-Crash Movement",
    "CP movement",
]

numerical_features = [
    "SV Precrash Speed (MPH)",
    "SV front",
    "SV rear",
    "SV side",
    "CP front",
    "CP rear",
    "CP side",
    "Occupied",
    "Stopped",
    "Head-on",
    "Side impact",
    "Rear-ended while stopped",
]

# encode features inside model pipeline so it only learns from training data
# !! with_crash_partner = False to leave out Crash With feature

def build_preprocessor(with_crash_partner=True):
    categorical = categorical_features
    if not with_crash_partner:
        categorical = [col for col in categorical_features if col != "Crash With group"]
 
    # Fill missing values with "Unknown" and group categories with fewer than 10 crashes
    categorical_steps = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10))
    ])
 
    # Fill missing numbers with the median and add a column marking which were missing
    numerical_steps = SimpleImputer(strategy="median", add_indicator=True)
 
    return ColumnTransformer([
        ("categorical", categorical_steps, categorical),
        ("numeric", numerical_steps, numerical_features)
    ])
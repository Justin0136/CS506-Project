from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# incident year left out: 2026 test crashes would have a year the model never trained on
categorical_features = [
    "Crash With group",
    "SV Pre-Crash Movement",
    "CP movement",
    "Speed bin"
]

numerical_features = [
    "Occupied",
    "Stopped",
    "SV front",
    "SV rear",
    "SV side",
    "CP front",
    "CP rear",
    "CP side",
    "Head-on",
    "Side impact",
    "Rear-ended while stopped"
]

# fit inside each model pipeline so it only learns from training data
# with_crash_partner=False leaves out Crash With group
def build_preprocessor(with_crash_partner=True, *, categorical=None, numerical=None):
    uses_default_features = categorical is None and numerical is None
    categorical = categorical_features if categorical is None else list(categorical)
    numerical = numerical_features if numerical is None else list(numerical)
    if not with_crash_partner:
        categorical = [col for col in categorical if col not in {"Crash With", "Crash With group"}]

    # The historical injury experiments used sparse one-hot encoding for custom feature lists.
    categorical_steps = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=10,
            sparse_output=not uses_default_features,
        )),
    ])

    numerical_steps = SimpleImputer(strategy="median", add_indicator=True)

    parts = []
    if categorical:
        parts.append(("categorical", categorical_steps, categorical))
    if numerical:
        parts.append(("numeric", numerical_steps, numerical))
    return ColumnTransformer(parts)

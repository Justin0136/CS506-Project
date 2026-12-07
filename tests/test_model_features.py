"""Unit tests for the shared feature preprocessing pipeline.
Run from the repository root with:
    python -m pytest tests/test_model_features.py -v
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

# Make scripts/model_features.py importable when pytest is run from the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.model_features import (
    build_preprocessor,
    categorical_features,
    numerical_features,
)


@pytest.fixture

def sample_features():
    """A tiny example with every feature expected by model_features.py."""
    data = {
        "Crash With group": ["car", "person", np.nan, "car"],
        "SV Pre-Crash Movement": ["Stopped", "Proceeding", "Turning", np.nan],
        "CP movement": ["Backing", "Proceeding", np.nan, "Stopped"],
        "Speed bin": ["0", "1-10", "11-25", "26+"],
        "Occupied": [1.0, 0.0, np.nan, 1.0],
        "Stopped": [1, 0, 0, 0],
        "SV front": [1, 0, 0, 0],
        "SV rear": [0, 1, 0, 0],
        "SV side": [0, 0, 1, 0],
        "CP front": [1, 0, 0, 0],
        "CP rear": [0, 1, 0, 0],
        "CP side": [0, 0, 1, 0],
        "Head-on": [1, 0, 0, 0],
        "Side impact": [0, 1, 1, 0],
        "Rear-ended while stopped": [0, 0, 0, 0],
    }
    return pd.DataFrame(data)


def selected_columns(preprocessor, transformer_name):
    """Return the input columns selected by a ColumnTransformer branch."""
    return list(next(
        columns
        for name, _transformer, columns in preprocessor.transformers
        if name == transformer_name
    ))


def test_preprocessor_imputes_missing_values_and_handles_new_categories(sample_features):
    """Missing values and categories not seen during fit should not crash transform."""
    preprocessor = build_preprocessor(with_crash_partner=True)
    preprocessor.fit(sample_features)

    new_rows = sample_features.iloc[:2].copy()
    new_rows.loc[new_rows.index[0], "Crash With group"] = "new partner category"
    new_rows.loc[new_rows.index[1], "CP movement"] = "new movement category"
    new_rows.loc[new_rows.index[0], "Occupied"] = np.nan

    transformed = preprocessor.transform(new_rows)

    assert transformed.shape[0] == len(new_rows)
    assert transformed.shape[1] == preprocessor.transform(sample_features).shape[1]
    assert np.isfinite(transformed).all()


def test_crash_partner_ablation_removes_only_crash_with_group(sample_features):
    """The ablation should remove Crash With group but retain other features."""
    with_crash_partner = build_preprocessor(with_crash_partner=True)
    without_crash_partner = build_preprocessor(with_crash_partner=False)

    full_categorical = selected_columns(with_crash_partner, "categorical")
    ablated_categorical = selected_columns(without_crash_partner, "categorical")
    full_numeric = selected_columns(with_crash_partner, "numeric")
    ablated_numeric = selected_columns(without_crash_partner, "numeric")

    assert "Crash With group" in full_categorical
    assert "Crash With group" not in ablated_categorical
    assert ablated_categorical == [
        column for column in categorical_features if column != "Crash With group"
    ]
    assert full_numeric == numerical_features
    assert ablated_numeric == numerical_features

    # Both configurations should fit and transform the same rows successfully.
    with_crash_partner.fit(sample_features)
    without_crash_partner.fit(sample_features)
    assert with_crash_partner.transform(sample_features).shape[0] == len(sample_features)
    assert without_crash_partner.transform(sample_features).shape[0] == len(sample_features)


def test_model_feature_lists_do_not_include_target_or_report_identifiers():
    """The shared model inputs must not accidentally include labels or IDs."""
    model_columns = set(categorical_features + numerical_features)
    forbidden_columns = {"Injury", "Report ID", "Same Incident ID", "Incident Year"}

    assert model_columns.isdisjoint(forbidden_columns)

    # Guard against accidentally removing a required feature from the shared schema.
    assert set(categorical_features) == {
        "Crash With group",
        "SV Pre-Crash Movement",
        "CP movement",
        "Speed bin",
    }
    assert set(numerical_features) == {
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
        "Rear-ended while stopped",
    }
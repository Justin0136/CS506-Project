"""Integration tests for the prepare_ads_model.py script, which is not imported as a module.
These tests use small synthetic data and do not require the NHTSA raw CSVs.
Run from the repository root with:
    python -m pytest tests/test_prepare_ads_model_integration.py -v
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "prepare_ads_model.py"
if not SCRIPT_PATH.exists():
    # Allows this test to be run in a flat checkout where the script is at root.
    SCRIPT_PATH = REPO_ROOT / "prepare_ads_model.py"

CONTACT_AREAS = [
    "Front", "Front Left", "Front Right",
    "Rear", "Rear Left", "Rear Right", "Left", "Right",
]


def make_raw_row(
    report_id: str,
    version: int,
    model_year: int,
    *,
    old_belt_field=None,
    current_belt_field=None,
    sv_hits=(),
    cp_hits=(),
    cp_movement="Proceeding Straight",
):
    """Create one raw report row with the columns used by prepare_ads_model.py."""
    row = {
        "Report ID": report_id,
        "Report Version": version,
        "Model Year": model_year,
        "SV Were All Passengers Belted?": old_belt_field,
        "Were All Passengers Belted?": current_belt_field,
        "CP Pre-Crash Movement": cp_movement,
    }
    for prefix, hits in (("SV", set(sv_hits)), ("CP", set(cp_hits))):
        for area in CONTACT_AREAS:
            row[f"{prefix} Contact Area - {area}"] = "Y" if area in hits else None
    return row


@pytest.fixture(scope="module")
def prepared_outputs(tmp_path_factory):
    """Run the unmodified preparation script on small temporary input files."""
    if not SCRIPT_PATH.exists():
        pytest.fail(
            "Could not find prepare_ads_model.py. Expected it at "
            f"{REPO_ROOT / 'scripts' / 'prepare_ads_model.py'}"
        )

    project_root = tmp_path_factory.mktemp("ads_preparation_project")
    scripts_dir = project_root / "scripts"
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    scripts_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    
    shutil.copy2(SCRIPT_PATH, scripts_dir / "prepare_ads_model.py")

    ads_model = pd.DataFrame(
        [
            {"Report ID": "R1", "Incident Date": "Dec-2024", "Injury": 0,
             "SV Precrash Speed (MPH)": 0, "Crash With": "SUV"},
            {"Report ID": "R2", "Incident Date": "Jan-2025", "Injury": 1,
             "SV Precrash Speed (MPH)": 10, "Crash With": "Non-Motorist: Pedestrian"},
            {"Report ID": "R3", "Incident Date": "Feb-2026", "Injury": 0,
             "SV Precrash Speed (MPH)": 0, "Crash With": "Heavy Truck"},
            {"Report ID": "R4", "Incident Date": "Mar-2026", "Injury": 1,
             "SV Precrash Speed (MPH)": 30, "Crash With": "Pole / Tree"},
        ]
    )
    ads_model.to_csv(processed_dir / "ads_model.csv", index=False)

    # R1 appears in both raw files. Version 2 must win over version 1.
    archive_rows = [
        make_raw_row(
            "R1", 1, 2019,
            old_belt_field="Yes",
            sv_hits=(), cp_hits=(),
        )
    ]
    current_rows = [
        make_raw_row(
            "R1", 2, 2022,
            old_belt_field="No Passengers",
            sv_hits=("Front",), cp_hits=("Front",),
        ),
        make_raw_row(
            "R2", 1, 2024,
            current_belt_field="Yes, all passengers belted",
            cp_hits=("Left",),
            cp_movement="Backing",
        ),
        make_raw_row(
            "R3", 1, 2025,
            # Both belt fields missing: Occupied should remain missing.
            sv_hits=("Rear",),
            cp_movement="Stopped",
        ),
        make_raw_row(
            "R4", 1, 2025,
            old_belt_field="No, see narrative",
            cp_movement="Turning",
        ),
    ]

    pd.DataFrame(archive_rows).to_csv(raw_dir / "ADS_archive.csv", index=False)
    pd.DataFrame(current_rows).to_csv(raw_dir / "ADS_current.csv", index=False)

    completed = subprocess.run(
        [sys.executable, str(scripts_dir / "prepare_ads_model.py")],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        "prepare_ads_model.py failed on the synthetic test data.\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )

    output_dir = processed_dir / "model_input"
    assert all((output_dir / name).exists() for name in ("train.csv", "validate.csv", "test.csv"))

    frames = {
        name: pd.read_csv(output_dir / f"{name}.csv")
        for name in ("train", "validate", "test")
    }
    combined = pd.concat(frames.values(), ignore_index=True).set_index("Report ID")
    return {"splits": frames, "all": combined, "stdout": completed.stdout}


def test_latest_raw_report_version_is_used_for_model_year(prepared_outputs):
    """The later raw version of R1 should supply Model Year 2022, not 2019."""
    r1 = prepared_outputs["all"].loc["R1"]
    assert r1["Model Year"] == 2022
    assert r1["Vehicle Age"] == 2  # incident year 2024 minus model year 2022


def test_occupied_distinguishes_present_absent_and_unknown(prepared_outputs):
    """Occupied is 0 for no passengers, 1 when passengers are present, NaN if unknown."""
    all_rows = prepared_outputs["all"]
    assert all_rows.loc["R1", "Occupied"] == 0
    assert all_rows.loc["R2", "Occupied"] == 1
    assert pd.isna(all_rows.loc["R3", "Occupied"])
    # 'No, see narrative' means occupants were present; it does not mean no passengers.
    assert all_rows.loc["R4", "Occupied"] == 1


def test_impact_direction_and_crash_type_features(prepared_outputs):
    all_rows = prepared_outputs["all"]

    # R1: front of both vehicles hit; SV was stopped, but not hit in the rear.
    assert all_rows.loc["R1", "SV front"] == 1
    assert all_rows.loc["R1", "CP front"] == 1
    assert all_rows.loc["R1", "Head-on"] == 1
    assert all_rows.loc["R1", "Side impact"] == 0
    assert all_rows.loc["R1", "Rear-ended while stopped"] == 0

    # R2: the crash partner was hit on its side.
    assert all_rows.loc["R2", "CP side"] == 1
    assert all_rows.loc["R2", "Side impact"] == 1

    # R3: stopped ADS vehicle hit in the rear.
    assert all_rows.loc["R3", "SV rear"] == 1
    assert all_rows.loc["R3", "Stopped"] == 1
    assert all_rows.loc["R3", "Rear-ended while stopped"] == 1


def test_speed_bins_and_crash_partner_groups(prepared_outputs):
    all_rows = prepared_outputs["all"]
    assert str(all_rows.loc["R1", "Speed bin"]) == "0"
    assert all_rows.loc["R2", "Speed bin"] == "1-10"
    assert all_rows.loc["R4", "Speed bin"] == "26+"

    assert all_rows.loc["R1", "Crash With group"] == "car"
    assert all_rows.loc["R2", "Crash With group"] == "person"
    assert all_rows.loc["R3", "Crash With group"] == "big vehicle"
    assert all_rows.loc["R4", "Crash With group"] == "object"


def test_temporal_splits_have_expected_years_and_disjoint_report_ids(prepared_outputs):
    train = prepared_outputs["splits"]["train"]
    validate = prepared_outputs["splits"]["validate"]
    test = prepared_outputs["splits"]["test"]

    assert set(train["Incident Year"]) == {2024}
    assert set(validate["Incident Year"]) == {2025}
    assert set(test["Incident Year"]) == {2026}

    train_ids = set(train["Report ID"])
    validate_ids = set(validate["Report ID"])
    test_ids = set(test["Report ID"])
    assert train_ids.isdisjoint(validate_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validate_ids.isdisjoint(test_ids)

    assert len(train) == 1
    assert len(validate) == 1
    assert len(test) == 2

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from physionet_sepsis.features import (
    DEMOGRAPHICS,
    MEASURED_COLS,
    add_forward_fill,
    add_hours_since,
    add_measured_flags,
    add_measurement_counts,
    build_features,
    feature_groups,
)

META_AND_LABEL = ["patient_id", "hospital", "hour", "SepsisLabel"]

# Three patients, 2-4 hours each, with NaNs. HR is designed so the expected
# flags / hours_since / forward-fill / counts can be checked by hand.
#   p1 (4h): HR measured at hours 1 and 3
#   p2 (2h): HR measured at hour 0 only
#   p3 (3h): HR measured at hour 2 only
NAN = np.nan
TOY = {
    "patient_id": ["p1", "p1", "p1", "p1", "p2", "p2", "p3", "p3", "p3"],
    "hospital":   ["A", "A", "A", "A", "A", "A", "B", "B", "B"],
    "hour":       [0, 1, 2, 3, 0, 1, 0, 1, 2],
    "HR":         [NAN, 80.0, NAN, 100.0, 60.0, NAN, NAN, NAN, 90.0],
    "SBP":        [120.0, NAN, NAN, 110.0, 100.0, NAN, NAN, 90.0, NAN],
    "Temp":       [NAN, 37.0, NAN, 39.0, 36.0, NAN, NAN, NAN, 38.5],
    "SepsisLabel": [0, 0, 0, 1, 0, 0, 0, 0, 0],
    "Age":        [65.0, 65.0, 65.0, 65.0, 40.0, 40.0, 77.0, 77.0, 77.0],
    "Gender":     [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    "Unit1":      [0.0] * 9,
    "Unit2":      [1.0] * 9,
    "HospAdmTime": [-5.0] * 9,
    "ICULOS":     [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 1.0, 2.0, 3.0],
}


def make_toy() -> pd.DataFrame:
    """Build the toy DataFrame with every column build_features expects.

    The columns we assert on carry hand-chosen values; the remaining measured
    columns are filled with NaN so the whole pipeline runs without missing keys.
    """
    df = pd.DataFrame(TOY)
    for col in MEASURED_COLS:
        if col not in df.columns:
            df[col] = np.nan
    numeric = [c for c in df.columns if c != "patient_id" and c != "hospital"]
    df[numeric] = df[numeric].astype("float32")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All engineered/raw feature columns, excluding meta columns and the label."""
    return [c for c in df.columns if c not in META_AND_LABEL]


def test_measured_flags_exact():
    result = add_measured_flags(make_toy(), ["HR"])
    expected = [0, 1, 0, 1, 1, 0, 0, 0, 1]
    assert result["HR_measured"].tolist() == expected
    assert result["HR_measured"].dtype == np.int8


def test_hours_since_exact():
    result = add_hours_since(make_toy(), ["HR"])
    expected = pd.Series(
        [NAN, 0.0, 1.0, 0.0, 0.0, 1.0, NAN, NAN, 0.0],
        name="HR_hours_since",
    )
    assert_series_equal(
        result["HR_hours_since"].reset_index(drop=True),
        expected,
        check_dtype=False,
    )


def test_forward_fill_exact_and_no_crossing():
    result = add_forward_fill(make_toy(), ["HR"])
    expected = pd.Series(
        [NAN, 80.0, 80.0, 100.0, 60.0, 60.0, NAN, NAN, 90.0],
        name="HR_ffill",
    )
    assert_series_equal(
        result["HR_ffill"].reset_index(drop=True),
        expected,
        check_dtype=False,
    )
    # p2's first hour must keep its own 60, never inherit p1's last value (100).
    p2_first = result[(result["patient_id"] == "p2") & (result["hour"] == 0)]
    assert p2_first["HR_ffill"].iloc[0] == 60.0


def test_measurement_counts_exact():
    result = add_measurement_counts(make_toy(), ["HR"])
    expected = [0, 1, 1, 2, 1, 1, 0, 0, 1]
    assert result["HR_n_measured"].tolist() == expected


def test_build_features_does_not_mutate_input():
    toy = make_toy()
    before = list(toy.columns)
    build_features(toy)
    assert list(toy.columns) == before


def test_causality_truncation():
    toy = make_toy()
    full = build_features(toy)

    # Drop p1's future (hours > 1); p2 and p3 are left whole.
    truncated = toy[~((toy["patient_id"] == "p1") & (toy["hour"] > 1))].reset_index(drop=True)
    trunc = build_features(truncated)

    cols = feature_columns(full)
    for pid, upto in [("p1", 1), ("p2", 1), ("p3", 2)]:
        a = full[(full["patient_id"] == pid) & (full["hour"] <= upto)][cols].reset_index(drop=True)
        b = trunc[(trunc["patient_id"] == pid) & (trunc["hour"] <= upto)][cols].reset_index(drop=True)
        assert_frame_equal(a, b)


def test_no_label_leakage():
    toy = make_toy()
    flipped = toy.copy()
    flipped["SepsisLabel"] = (1 - flipped["SepsisLabel"]).astype("float32")

    original = build_features(toy)
    changed = build_features(flipped)

    cols = feature_columns(original)
    assert_frame_equal(original[cols], changed[cols])


def test_feature_groups_overlap_only_demographics():
    groups = feature_groups(build_features(make_toy()))

    demographics = set(c for c in DEMOGRAPHICS if c in make_toy().columns)
    overlap = set(groups["values"]) & set(groups["test_orders"])
    assert overlap == demographics

    for group in groups.values():
        for forbidden in META_AND_LABEL:
            assert forbidden not in group

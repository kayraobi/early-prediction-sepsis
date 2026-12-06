import numpy as np
import pandas as pd

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    "Platelets",
]
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]

# Columns that are measured hour by hour; everything below is derived from them.
MEASURED_COLS = VITALS + LABS
# Vitals dense enough to build rolling windows and deltas on their carried-forward value.
ROLL_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "Resp"]


def add_measured_flags(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Add a 0/1 '<col>_measured' flag: was the value recorded this hour?

    This must run before forward-fill, because forward-fill replaces the NaNs
    that tell us a value was not measured.
    """
    out = df.copy()
    for col in columns:
        out[f"{col}_measured"] = out[col].notna().astype("int8")
    return out


def add_hours_since(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Add '<col>_hours_since': hours since this column was last measured.

    Within each patient we carry forward the hour of the last measurement and
    stay NaN. Only the current and earlier hours are used, so it is causal.
    subtract it from the current hour. The first hours before any measurement
    """
    out = df.copy()
    for col in columns:
        measured_hour = out["hour"].where(out[col].notna())
        last_measured = measured_hour.groupby(out["patient_id"]).ffill()
        out[f"{col}_hours_since"] = (out["hour"] - last_measured).astype("float32")
    return out


def add_measurement_counts(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Add '<col>_n_measured': how many times measured so far in this patient.

    A cumulative sum counts the current hour and all earlier hours only, so it
    never looks ahead.
    """
    out = df.copy()
    for col in columns:
        measured = out[col].notna()
        out[f"{col}_n_measured"] = measured.groupby(out["patient_id"]).cumsum()
    return out


def add_forward_fill(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Add '<col>_ffill': the last observed value carried forward in the patient.

    Forward-fill only, never backward-fill, so hours before the first
    measurement stay NaN and no future value leaks into the past.
    """
    out = df.copy()
    for col in columns:
        out[f"{col}_ffill"] = out.groupby("patient_id")[col].ffill()
    return out


def add_rolling(df: pd.DataFrame, columns: list[str], window: int = 6) -> pd.DataFrame:
    """Add trailing rolling mean/min/max/std of the forward-filled columns.

    The window looks back over the current hour and the previous ``window - 1``
    hours of the same patient (trailing only, never centered). min_periods=1
    lets the statistic be computed even early in the stay.
    """
    out = df.copy()
    for col in columns:
        grouped = out.groupby("patient_id")[f"{col}_ffill"]
        roll = grouped.rolling(window, min_periods=1)
        out[f"{col}_roll{window}_mean"] = roll.mean().reset_index(level=0, drop=True).astype("float32")
        out[f"{col}_roll{window}_min"] = roll.min().reset_index(level=0, drop=True).astype("float32")
        out[f"{col}_roll{window}_max"] = roll.max().reset_index(level=0, drop=True).astype("float32")
        out[f"{col}_roll{window}_std"] = roll.std().reset_index(level=0, drop=True).astype("float32")
    return out


def add_deltas(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Add '<col>_delta1' and '<col>_delta6': change vs 1 and 6 hours earlier.

    Differences are taken within each patient on the forward-filled value, so
    they only compare the current hour with earlier hours of the same patient.
    """
    out = df.copy()
    for col in columns:
        grouped = out.groupby("patient_id")[f"{col}_ffill"]
        out[f"{col}_delta1"] = grouped.diff(1).astype("float32")
        out[f"{col}_delta6"] = grouped.diff(6).astype("float32")
    return out


def add_clinical_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'sirs_score' (0-4) and 'shock_index' from forward-filled vitals/labs.

    SIRS gives one point for each of: HR > 90; Temp > 38 or < 36; Resp > 20 or
    PaCO2 < 32; WBC > 12 or < 4. A missing (NaN) value makes its comparison
    False, so it simply scores no point. Shock index is HR / SBP, with the
    division-by-zero infinities turned into NaN.
    """
    out = df.copy()
    hr = out["HR_ffill"]
    temp = out["Temp_ffill"]
    resp = out["Resp_ffill"]
    paco2 = out["PaCO2_ffill"]
    wbc = out["WBC_ffill"]

    criterion_hr = hr > 90
    criterion_temp = (temp > 38) | (temp < 36)
    criterion_resp = (resp > 20) | (paco2 < 32)
    criterion_wbc = (wbc > 12) | (wbc < 4)

    sirs = (
        criterion_hr.astype("int8")
        + criterion_temp.astype("int8")
        + criterion_resp.astype("int8")
        + criterion_wbc.astype("int8")
    )
    out["sirs_score"] = sirs.astype("int8")

    shock_index = out["HR_ffill"] / out["SBP_ffill"]
    out["shock_index"] = shock_index.replace([np.inf, -np.inf], np.nan).astype("float32")
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run every feature step in the order the later steps depend on.

    Flags, timing and counts are read from the raw NaNs first, then forward-fill
    fills the gaps, and finally rolling windows, deltas and clinical scores are
    built on the forward-filled values.
    """
    out = add_measured_flags(df, MEASURED_COLS)
    out = add_hours_since(out, MEASURED_COLS)
    out = add_measurement_counts(out, MEASURED_COLS)
    out = add_forward_fill(out, MEASURED_COLS)
    out = add_rolling(out, ROLL_VITALS)
    out = add_deltas(out, ROLL_VITALS)
    out = add_clinical_scores(out)
    return out


def _present(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Keep only the column names that actually exist in df, in order."""
    return [col for col in columns if col in df.columns]


def feature_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    """Name the three feature sets for the patient-vs-doctor experiment.

    'values' (A) are the physiological values and their summaries, 'test_orders'
    (B) are the missingness/timing signals, and 'all' (C) is both plus the SIRS
    score. Demographics appear in A and B on purpose; they are the only overlap.
    SepsisLabel and the meta columns are never included.
    """
    demographics = _present(df, DEMOGRAPHICS)

    value_cols = [f"{col}_ffill" for col in MEASURED_COLS]
    for col in ROLL_VITALS:
        value_cols += [
            f"{col}_roll6_mean",
            f"{col}_roll6_min",
            f"{col}_roll6_max",
            f"{col}_roll6_std",
        ]
    for col in ROLL_VITALS:
        value_cols += [f"{col}_delta1", f"{col}_delta6"]
    value_cols += ["shock_index"]
    values = _present(df, value_cols) + demographics

    order_cols = []
    for col in MEASURED_COLS:
        order_cols += [f"{col}_measured", f"{col}_hours_since", f"{col}_n_measured"]
    test_orders = _present(df, order_cols) + demographics

    all_features = list(dict.fromkeys(values + test_orders + _present(df, ["sirs_score"])))
    return {"values": values, "test_orders": test_orders, "all": all_features}

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier

SAMPLE_ROWS  = 20_000
RANDOM_STATE = 42


def _feature_kind(feature: str, groups: dict[str, list[str]]) -> str:
    """Say whether a feature is a measured value, a test-order signal or a demographic."""
    in_values = feature in groups["values"]
    in_orders = feature in groups["test_orders"]
    if in_values and in_orders:
        return "demographics"
    if in_orders:
        return "test_orders"
    return "values"  # includes sirs_score, which is computed from measured values


def shap_by_feature(
    model: HistGradientBoostingClassifier, features: pd.DataFrame, groups: dict[str, list[str]]
) -> pd.DataFrame:
    """Return mean |SHAP| per feature, largest first, with its kind and share of the total.

    SHAP splits each prediction into one contribution per feature. The mean absolute
    contribution says how much the model uses a feature, not whether it causes sepsis.
    A random sample of rows is enough for a stable average and keeps this fast.
    """
    sample = features.sample(min(SAMPLE_ROWS, len(features)), random_state=RANDOM_STATE)
    values = shap.TreeExplainer(model).shap_values(sample.to_numpy(dtype="float32"))
    importance = np.abs(values).mean(axis=0)
    table = pd.DataFrame({
        "feature": features.columns,
        "kind": [_feature_kind(feature, groups) for feature in features.columns],
        "mean_abs_shap": importance,
        "share": importance / importance.sum(),
    })
    return table.sort_values("mean_abs_shap", ascending=False, ignore_index=True)

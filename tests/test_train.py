import numpy as np
import pandas as pd

from physionet_sepsis.train import cross_val_scores, fit, patient_folds, predict


def make_rows() -> pd.DataFrame:
    """40 patients of 10 hours, one informative feature, one empty feature."""
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"patient_id": np.repeat([f"p{i}" for i in range(40)], 10)})
    rows["SepsisLabel"] = (rng.random(len(rows)) < 0.3).astype("float32")
    rows["signal"] = rows["SepsisLabel"] + rng.normal(0, 0.1, len(rows))
    rows["empty"] = np.nan
    return rows


def test_folds_never_share_a_patient_and_cover_every_row():
    rows = make_rows()
    seen: list[int] = []
    for train_index, valid_index in patient_folds(rows):
        train_patients = set(rows["patient_id"].iloc[train_index])
        assert train_patients.isdisjoint(rows["patient_id"].iloc[valid_index])
        seen += valid_index.tolist()
    assert sorted(seen) == list(range(len(rows)))


def test_every_row_is_scored_and_empty_columns_are_accepted():
    rows = make_rows()
    for model_name in ["logistic", "boosting"]:
        scores = cross_val_scores(rows, ["signal", "empty"], model_name)
        assert scores[rows["SepsisLabel"] == 1].mean() > scores[rows["SepsisLabel"] == 0].mean()


def test_preprocessing_is_fitted_on_training_rows_only():
    rows = make_rows()
    model = fit(rows, ["signal"], "logistic")
    predict(model, rows.assign(signal=1000.0), ["signal"])
    assert model[0].statistics_[0] == np.median(rows["signal"].to_numpy(dtype="float32"))

import numpy as np
import pytest

from physionet_sepsis.models import MODEL_NAMES, make_model


def make_data() -> tuple[np.ndarray, np.ndarray]:
    """300 rows: one informative column with gaps, one empty column."""
    rng = np.random.default_rng(0)
    labels = (rng.random(300) < 0.3).astype(int)
    signal = labels + rng.normal(0, 0.3, 300)
    signal[rng.random(300) < 0.2] = np.nan
    return np.column_stack([signal, np.full(300, np.nan)]), labels


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_is_a_pipeline_that_starts_with_the_imputer(name):
    model = make_model(name)
    assert type(model[0]).__name__ == "SimpleImputer"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_scores_gaps_and_empty_columns_and_ranks_sepsis_higher(name):
    matrix, labels = make_data()
    model = make_model(name).fit(matrix, labels)
    scores = model.predict_proba(matrix)[:, 1]
    assert not np.isnan(scores).any()
    assert scores[labels == 1].mean() > scores[labels == 0].mean()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_imputation_is_fitted_on_training_rows_only(name):
    matrix, labels = make_data()
    model = make_model(name).fit(matrix, labels)
    model.predict_proba(np.full((5, 2), 1000.0))
    assert model[0].statistics_[0] == np.nanmedian(matrix[:, 0])


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError):
        make_model("xgboost")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET       = "SepsisLabel"
N_SPLITS     = 5
RANDOM_STATE = 42


def make_model(name: str) -> Pipeline:
    """Return an untrained model by name.

    Imputation and scaling live inside the pipeline, so they are always fitted on
    the training rows only. class_weight="balanced" makes the ~1.8% positive hours
    count as much as the negative ones. The boosted trees accept NaN directly;
    "boosting_imputed" fills NaN with the median first, so that the model cannot
    see which values were never measured.
    """
    boosting = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, class_weight="balanced", random_state=RANDOM_STATE
    )
    if name == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=500, class_weight="balanced"),
        )
    if name == "forest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=200, min_samples_leaf=50, max_samples=0.3,
                class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE,
            ),
        )
    if name == "boosting":
        return make_pipeline(boosting)
    if name == "boosting_imputed":
        return make_pipeline(SimpleImputer(strategy="median"), boosting)
    raise ValueError(f"Unknown model: {name}")


def fit(rows: pd.DataFrame, columns: list[str], model_name: str) -> Pipeline:
    """Train one model on these rows and columns.

    A column with no value at all (hospital A never recorded EtCO2) is set to 0.
    It is then constant, so the model learns nothing from it, instead of crashing.
    """
    labels = (rows[TARGET] > 0).astype(int).to_numpy()
    matrix = rows[columns].to_numpy(dtype="float32", copy=True)
    matrix[:, np.isnan(matrix).all(axis=0)] = 0
    return make_model(model_name).fit(matrix, labels)


def predict(model: Pipeline, rows: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Return the sepsis risk score of every row."""
    return model.predict_proba(rows[columns].to_numpy(dtype="float32"))[:, 1]


def patient_folds(rows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (train, validation) row positions per fold. No patient is on both sides.

    The folds depend only on the rows, so every model is compared on the same ones.
    """
    return list(GroupKFold(N_SPLITS).split(rows, groups=rows["patient_id"]))


def cross_val_scores(rows: pd.DataFrame, columns: list[str], model_name: str) -> np.ndarray:
    """Score every row with a model that never saw that row's patient (out-of-fold)."""
    scores = np.full(len(rows), np.nan)
    for train_index, valid_index in patient_folds(rows):
        model = fit(rows.iloc[train_index], columns, model_name)
        scores[valid_index] = predict(model, rows.iloc[valid_index], columns)
    assert not np.isnan(scores).any(), "Some rows were never in a validation fold!"
    return scores

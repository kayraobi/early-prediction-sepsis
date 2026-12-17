from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
MODEL_NAMES  = ["logistic", "forest", "lightgbm"]


def _imputer() -> SimpleImputer:
    """Median imputer that keeps a column even when it has no value at all.

    Hospital A never recorded EtCO2. Without keep_empty_features the imputer
    would drop that column, and with it the shape the model was trained on.
    """
    return SimpleImputer(strategy="median", keep_empty_features=True)


def make_model(name: str) -> Pipeline:
    """Return an untrained model by name: "logistic", "forest" or "lightgbm".

    Every model is a Pipeline that starts with the imputer, so the medians are
    learned from the rows passed to fit and only applied to anything predicted
    later. class_weight="balanced" makes the ~1.8% positive hours count as much
    as the negative ones. LightGBM could read NaN directly, but it gets imputed
    values like the other two, so that no model can see which values were never
    measured.
    """
    if name == "logistic":
        return make_pipeline(
            _imputer(),
            StandardScaler(),
            LogisticRegression(max_iter=500, class_weight="balanced"),
        )
    if name == "forest":
        return make_pipeline(
            _imputer(),
            RandomForestClassifier(
                n_estimators=200, min_samples_leaf=50, max_samples=0.3,
                class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE,
            ),
        )
    if name == "lightgbm":
        return make_pipeline(
            _imputer(),
            LGBMClassifier(
                n_estimators=200, learning_rate=0.1, class_weight="balanced",
                random_state=RANDOM_STATE, verbose=-1,
            ),
        )
    raise ValueError(f"Unknown model: {name}")

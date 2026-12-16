"""The one and only evaluation on the TEST split. Run it once, after every choice is fixed."""

import os

import numpy as np
import pandas as pd

from physionet_sepsis.evaluate import bootstrap_intervals, evaluate
from physionet_sepsis.load import RESULTS_DIR, load_features, load_result, save_result, save_scores
from physionet_sepsis.train import fit, predict
from run_experiments import ABC_GROUPS, ABC_PAIRS, before_suspicion

FINAL_MODELS = ["logistic", "forest", "boosting"]


def evaluate_by_hospital(
    rows: pd.DataFrame, scores: dict[str, np.ndarray], thresholds: dict[str, float]
) -> pd.DataFrame:
    """Metrics of every model on all test patients and on each hospital separately."""
    hospital_masks = {
        "all": np.full(len(rows), True),
        "A": (rows["hospital"] == "A").to_numpy(),
        "B": (rows["hospital"] == "B").to_numpy(),
    }
    table = []
    for hospital, mask in hospital_masks.items():
        for name, score in scores.items():
            table.append({
                "hospital": hospital, "model": name,
                **evaluate(rows[mask], score[mask], thresholds[name]),
            })
    return pd.DataFrame(table)


def main() -> None:
    """Train on the whole training split, score the test split, save the results."""
    assert not os.path.exists(os.path.join(RESULTS_DIR, "test_final.csv")), (
        "The test split was already used. Looking again would turn it into a tuning set."
    )
    comparison = load_result("cv_model_comparison")
    thresholds = dict(zip(comparison["model"], comparison["threshold"]))

    train_rows, groups = load_features("train")
    test_rows, _ = load_features("test")
    assert set(train_rows["patient_id"]).isdisjoint(set(test_rows["patient_id"])), "Patient overlap!"

    scores = {"sirs": test_rows["sirs_score"].to_numpy(dtype="float64")}
    for model_name in FINAL_MODELS:
        for group in ABC_GROUPS:
            model = fit(train_rows, groups[group], model_name)
            scores[f"{model_name}__{group}"] = predict(model, test_rows, groups[group])

    save_scores(pd.DataFrame(scores), "test_scores")
    save_result(evaluate_by_hospital(test_rows, scores, thresholds), "test_final")
    save_result(before_suspicion(test_rows, scores, thresholds), "test_before_suspicion")
    save_result(bootstrap_intervals(test_rows, scores, ABC_PAIRS, n_bootstrap=1000), "test_bootstrap")


if __name__ == "__main__":
    main()

"""Every experiment on the TRAINING split. The test split is never read here."""

import numpy as np
import pandas as pd

from physionet_sepsis.evaluate import (
    alarm_metrics,
    bootstrap_intervals,
    evaluate,
    ranking_metrics,
    threshold_for_recall,
    tune_threshold,
)
from physionet_sepsis.explain import shap_by_feature
from physionet_sepsis.load import load_features, save_result, save_scores
from physionet_sepsis.train import cross_val_scores, fit, patient_folds, predict

SIRS_THRESHOLD = 2  # the standard clinical rule: two or more criteria
ABC_GROUPS     = ["values", "test_orders", "all"]
ABC_PAIRS      = [
    ("boosting__all", "boosting__values"),
    ("boosting__all", "boosting__test_orders"),
    ("boosting__values", "boosting__test_orders"),
]

# (model, feature group) pairs that are cross-validated on the training split.
CV_RUNS = [
    ("logistic", "demographics"), ("logistic", "values"), ("logistic", "test_orders"), ("logistic", "all"),
    ("forest", "values"), ("forest", "test_orders"), ("forest", "all"),
    ("boosting", "demographics"), ("boosting", "values"), ("boosting", "test_orders"), ("boosting", "all"),
    ("boosting_imputed", "values"),
]


def measurement_rates(rows: pd.DataFrame) -> pd.DataFrame:
    """Share of hours in which each vital or lab was measured, per hospital, in percent."""
    flags = [c for c in rows.columns if c.endswith("_measured") and not c.endswith("_n_measured")]
    table = rows.groupby("hospital")[flags].mean().mul(100).T
    table.columns = ["hospital_A", "hospital_B"]
    table.index = table.index.str.removesuffix("_measured")
    return table.rename_axis("variable").reset_index()


def score_all_models(rows: pd.DataFrame, groups: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Return out-of-fold risk scores for the SIRS rule and every model in CV_RUNS."""
    scores = {"sirs": rows["sirs_score"].to_numpy(dtype="float64")}
    for model_name, group in CV_RUNS:
        print(f"cross-validating {model_name} on {group} ({len(groups[group])} features)", flush=True)
        scores[f"{model_name}__{group}"] = cross_val_scores(rows, groups[group], model_name)
    return scores


def compare_models(rows: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row of metrics per model, plus its false alarms when it matches the SIRS recall."""
    labels = rows["SepsisLabel"].to_numpy()
    sirs_recall = alarm_metrics(rows, scores["sirs"] >= SIRS_THRESHOLD)["recall"]
    table = []
    for name, score in scores.items():
        threshold = SIRS_THRESHOLD if name == "sirs" else tune_threshold(rows, score)
        same_recall = score >= threshold_for_recall(labels, score, sirs_recall)
        table.append({
            "model": name,
            **evaluate(rows, score, threshold),
            "false_alarms_at_sirs_recall": alarm_metrics(rows, same_recall)["false_alarms_per_patient_day"],
        })
    return pd.DataFrame(table)


def before_suspicion(
    rows: pd.DataFrame, scores: dict[str, np.ndarray], thresholds: dict[str, float]
) -> pd.DataFrame:
    """Score each model separately before and after clinicians first seem to suspect sepsis.

    The data has no "suspicion" column, so we use a stand-in: the first lactate
    order, which sepsis guidelines ask for when sepsis is suspected. A stricter
    version also requires that no blood gas (pH) was taken yet.
    """
    no_lactate = (rows["Lactate_n_measured"] == 0).to_numpy()
    no_blood_gas = (rows["pH_n_measured"] == 0).to_numpy()
    periods = {
        "before first lactate": no_lactate,
        "before first lactate and blood gas": no_lactate & no_blood_gas,
        "after first lactate": ~no_lactate,
    }
    table = []
    for period, mask in periods.items():
        part = rows[mask]
        for name, score in scores.items():
            table.append({
                "period": period,
                "model": name,
                "hours": len(part),
                "positive_hours": int(part["SepsisLabel"].sum()),
                **ranking_metrics(part["SepsisLabel"].to_numpy(), score[mask]),
                **alarm_metrics(part, score[mask] >= thresholds[name]),
            })
    return pd.DataFrame(table)


def hospital_transfer(
    rows: pd.DataFrame, groups: dict[str, list[str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare a model trained in the same hospital with one trained in the other hospital.

    Both are scored on exactly the same patients. The alarm threshold always comes
    from the hospital the model was trained in, as it would in real life.
    Returns the metrics and the hourly scores.
    """
    table, score_frames = [], []
    for model_name in ["logistic", "boosting"]:
        for group in ABC_GROUPS:
            columns = groups[group]
            by_hospital = {h: rows[rows["hospital"] == h] for h in ["A", "B"]}
            own_scores = {h: cross_val_scores(part, columns, model_name) for h, part in by_hospital.items()}
            thresholds = {h: tune_threshold(by_hospital[h], own_scores[h]) for h in by_hospital}
            for source, target in [("A", "B"), ("B", "A")]:
                target_rows = by_hospital[target]
                moved = predict(fit(by_hospital[source], columns, model_name), target_rows, columns)
                for trained_on, score in [(target, own_scores[target]), (source, moved)]:
                    table.append({
                        "model": model_name, "group": group, "trained_on": trained_on, "tested_on": target,
                        **evaluate(target_rows, score, thresholds[trained_on]),
                    })
                score_frames.append(pd.DataFrame({
                    "row": target_rows.index, "model": model_name, "group": group, "tested_on": target,
                    "same_hospital": own_scores[target], "other_hospital": moved,
                }))
            print(f"transfer done: {model_name} on {group}", flush=True)
    return pd.DataFrame(table), pd.concat(score_frames, ignore_index=True)


def explain_best_model(rows: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """SHAP importance of boosting with all features, on patients it was not trained on."""
    train_index, valid_index = patient_folds(rows)[0]
    columns = groups["all"]
    model = fit(rows.iloc[train_index], columns, "boosting")
    return shap_by_feature(model[-1], rows.iloc[valid_index][columns], groups)


def main() -> None:
    """Run the experiments in order and write one CSV per experiment to results/."""
    rows, groups = load_features("train")
    groups["demographics"] = [c for c in groups["values"] if c in groups["test_orders"]]

    save_result(measurement_rates(rows), "measurement_rates")
    scores = score_all_models(rows, groups)
    save_scores(pd.DataFrame(scores), "oof_scores")
    comparison = compare_models(rows, scores)
    save_result(comparison, "cv_model_comparison")

    abc = {name: scores[name] for name in ["sirs"] + [f"boosting__{g}" for g in ["demographics"] + ABC_GROUPS]}
    thresholds = dict(zip(comparison["model"], comparison["threshold"]))
    save_result(before_suspicion(rows, abc, thresholds), "cv_before_suspicion")
    save_result(bootstrap_intervals(rows, abc, ABC_PAIRS), "cv_bootstrap")

    save_result(explain_best_model(rows, groups), "shap_importance")

    transfer, transfer_scores = hospital_transfer(rows, groups)
    save_scores(transfer_scores, "transfer_scores")
    save_result(transfer, "cv_hospital_transfer")


if __name__ == "__main__":
    main()

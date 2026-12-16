"""Two extra hospital experiments on the TRAINING split, added after the final test."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from physionet_sepsis.evaluate import bootstrap_intervals, evaluate, tune_threshold
from physionet_sepsis.features import MEASURED_COLS
from physionet_sepsis.load import load_features, load_scores, save_result
from physionet_sepsis.train import cross_val_scores, fit, predict

EARLY_HOURS     = 6
MIN_SEPTIC      = 30  # below this, an AUROC is too uncertain to report
N_BOOTSTRAP     = 200
HOSPITAL_HABITS = ["EtCO2", "BaseExcess", "FiO2", "pH", "Chloride", "HCO3"]


def _bootstrap_auroc(rows: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    """AUROC of many resamples of whole patients."""
    labels = rows["SepsisLabel"].to_numpy() > 0
    patient_index, patients = pd.factorize(rows["patient_id"])
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(N_BOOTSTRAP):
        drawn = rng.integers(0, len(patients), len(patients))
        weights = np.bincount(drawn, minlength=len(patients))[patient_index]
        samples.append(roc_auc_score(labels, scores, sample_weight=weights))
    return np.array(samples)


def _compare_early(rows: pd.DataFrame, scores: np.ndarray, test: str) -> dict[str, float | int | str]:
    """AUROC for patients who had this test in their first hours, and for those who did not.

    Only later hours are scored, so that the group of a patient is already known
    when the prediction is made.
    """
    first_hours = rows[rows["hour"] < EARLY_HOURS]
    tested = first_hours.groupby("patient_id")[f"{test}_measured"].max()
    later = (rows["hour"] >= EARLY_HOURS).to_numpy()
    early = (rows["patient_id"].map(tested) == 1).to_numpy()
    result: dict[str, float | int | str] = {"test": test}
    samples: dict[str, np.ndarray] = {}
    for name, mask in [("early", later & early), ("not_early", later & ~early)]:
        part = rows[mask]
        septic = part.loc[part["SepsisLabel"] > 0, "patient_id"].nunique()
        result[f"{name}_patients"] = part["patient_id"].nunique()
        result[f"{name}_septic"] = septic
        if septic >= MIN_SEPTIC:
            result[f"{name}_auroc"] = roc_auc_score(part["SepsisLabel"] > 0, scores[mask])
            samples[name] = _bootstrap_auroc(part, scores[mask])
    if len(samples) == 2:
        result["difference"] = result["early_auroc"] - result["not_early_auroc"]
        result["low"], result["high"] = np.percentile(samples["early"] - samples["not_early"], [2.5, 97.5])
    return result


def early_testing(rows: pd.DataFrame, transfer_scores: pd.DataFrame) -> pd.DataFrame:
    """Compare early-tested patients with the others, for the own and the other hospital's model."""
    model_c = transfer_scores[(transfer_scores["model"] == "boosting") & (transfer_scores["group"] == "all")]
    jobs = []
    for hospital in ["A", "B"]:
        scores = model_c[model_c["tested_on"] == hospital]
        patients = rows.loc[scores["row"]].reset_index(drop=True)
        for trained_in in ["same_hospital", "other_hospital"]:
            for test in MEASURED_COLS:
                jobs.append((hospital, trained_in, patients, scores[trained_in].to_numpy(), test))
    results = Parallel(n_jobs=-1)(delayed(_compare_early)(p, s, t) for _, _, p, s, t in jobs)
    labels = [{"hospital": job[0], "trained_in": job[1]} for job in jobs]
    return pd.DataFrame([{**label, **result} for label, result in zip(labels, results)])


def forest_without_habits(
    rows: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random Forest with all features and without the tests the hospitals order differently.

    Returns the metrics, and the intervals of the difference between the two versions.
    """
    reduced = [c for c in columns if c.split("_")[0] not in HOSPITAL_HABITS]
    by_hospital = {h: rows[rows["hospital"] == h].reset_index(drop=True) for h in ["A", "B"]}
    table, intervals = [], []
    scores: dict[tuple[str, str, str], np.ndarray] = {}
    for version, used in [("all", columns), ("without_habits", reduced)]:
        own = {h: cross_val_scores(part, used, "forest") for h, part in by_hospital.items()}
        thresholds = {h: tune_threshold(by_hospital[h], own[h]) for h in by_hospital}
        for source, target in [("A", "B"), ("B", "A")]:
            moved = predict(fit(by_hospital[source], used, "forest"), by_hospital[target], used)
            for trained_on, score in [(target, own[target]), (source, moved)]:
                scores[(version, trained_on, target)] = score
                table.append({
                    "version": version, "features": len(used), "trained_on": trained_on, "tested_on": target,
                    **evaluate(by_hospital[target], score, thresholds[trained_on]),
                })
    for trained_on in ["A", "B"]:
        for target in ["A", "B"]:
            pair = {v: scores[(v, trained_on, target)] for v in ["all", "without_habits"]}
            interval = bootstrap_intervals(by_hospital[target], pair, [("without_habits", "all")])
            intervals.append(interval.assign(trained_on=trained_on, tested_on=target))
    return pd.DataFrame(table), pd.concat(intervals, ignore_index=True)


def main() -> None:
    """Run both experiments and write their tables to results/."""
    rows, groups = load_features("train")
    save_result(early_testing(rows, load_scores("transfer_scores")), "cv_early_testing")
    metrics, intervals = forest_without_habits(rows, groups["all"])
    save_result(metrics, "cv_forest_without_habits")
    save_result(intervals, "cv_forest_without_habits_intervals")


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

TARGET        = "SepsisLabel"
HOURS_PER_DAY = 24
LABEL_LEAD    = 6   # SepsisLabel turns 1 this many hours before clinical onset
N_BOOTSTRAP   = 200


def _hours_from_onset(rows: pd.DataFrame) -> np.ndarray:
    """Hour relative to clinical onset (negative = before). NaN for never-septic patients."""
    positive_hour = rows["hour"].where(rows[TARGET] > 0)
    first_positive = positive_hour.groupby(rows["patient_id"]).transform("min")
    return (rows["hour"] - first_positive - LABEL_LEAD).to_numpy(dtype="float64")


def _hourly_utilities(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (utility if we alarm, utility if we stay silent) for every row.

    These are the official PhysioNet 2019 rules. Septic patients: an alarm earns
    up to 1 point, rising from 12 h to 6 h before onset and falling to 0 at 3 h
    after it; silence costs up to 2 points from 6 h before to 3 h after onset.
    A far-too-early alarm, or any alarm on a never-septic patient, costs 0.05.
    """
    t = _hours_from_onset(rows)
    septic = ~np.isnan(t)
    alarm = np.full(len(rows), -0.05)
    silent = np.zeros(len(rows))

    rising = septic & (t <= -6)
    falling = septic & (t > -6) & (t <= 3)
    over = septic & (t > 3)
    alarm[rising] = np.maximum(t[rising] / 6 + 2, -0.05)
    alarm[falling] = (3 - t[falling]) / 9
    alarm[over] = 0.0
    silent[falling] = -2 * (t[falling] + 6) / 9
    return alarm, silent


def utility_score(rows: pd.DataFrame, alarms: np.ndarray) -> float:
    """Official challenge utility: 1 is a perfect model, 0 is never raising an alarm.

    Rows must hold whole patients, because onset is found from the first positive hour.
    """
    alarm, silent = _hourly_utilities(rows)
    t = _hours_from_onset(rows)
    best_alarms = (t >= -12) & (t <= 3)
    observed = np.where(alarms, alarm, silent).sum()
    best = np.where(best_alarms, alarm, silent).sum()
    return float((observed - silent.sum()) / (best - silent.sum()))


def tune_threshold(rows: pd.DataFrame, scores: np.ndarray) -> float:
    """Return the alarm threshold with the highest utility. Use on training data only.

    Alarming on one more row changes the total utility by (alarm - silent), so we
    sort rows by score and take the best running sum over all possible cut points.
    """
    alarm, silent = _hourly_utilities(rows)
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    running_gain = np.cumsum((alarm - silent)[order])
    # Equal scores must all fall on the same side of the threshold.
    last_of_tie = np.append(sorted_scores[:-1] != sorted_scores[1:], True)
    best = np.argmax(np.where(last_of_tie, running_gain, -np.inf))
    return float(sorted_scores[best])


def threshold_for_recall(labels: np.ndarray, scores: np.ndarray, recall: float) -> float:
    """Return the highest threshold that still catches this share of the positive hours."""
    positive_scores = np.sort(scores[labels > 0])[::-1]
    needed = int(np.ceil(recall * len(positive_scores)))
    return float(positive_scores[max(needed, 1) - 1])


def ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics. AUPRC must be read against the share of positive hours."""
    return {
        "prevalence": float((labels > 0).mean()),
        "auroc": float(roc_auc_score(labels > 0, scores)),
        "auprc": float(average_precision_score(labels > 0, scores)),
    }


def alarm_metrics(rows: pd.DataFrame, alarms: np.ndarray) -> dict[str, float]:
    """Metrics of the hourly alarms a clinician would actually see.

    An alarm is false when the label of that hour is 0. patient_recall is the share
    of septic patients with at least one alarm during their positive hours.
    """
    positive = rows[TARGET].to_numpy() > 0
    true_alarms = int((alarms & positive).sum())
    false_alarms = int((alarms & ~positive).sum())
    septic_patients = rows.loc[positive, "patient_id"].nunique()
    caught_patients = rows.loc[positive & alarms, "patient_id"].nunique()
    return {
        "recall": true_alarms / positive.sum(),
        "precision": true_alarms / max(true_alarms + false_alarms, 1),
        "false_alarms_per_patient_day": false_alarms / (len(rows) / HOURS_PER_DAY),
        "patient_recall": caught_patients / septic_patients,
    }


def evaluate(rows: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """All metrics for one score column over whole patients, alarming at score >= threshold."""
    alarms = scores >= threshold
    return {
        **ranking_metrics(rows[TARGET].to_numpy(), scores),
        "utility": utility_score(rows, alarms),
        "threshold": threshold,
        **alarm_metrics(rows, alarms),
    }


def bootstrap_intervals(
    rows: pd.DataFrame,
    scores: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 42,
) -> pd.DataFrame:
    """95% intervals of AUROC and AUPRC per model, and of the difference for each pair.

    Whole patients are drawn with replacement, not rows, because hours of one patient
    are not independent. Every model sees the same resamples, so a difference between
    two models is computed resample by resample. A difference whose interval does not
    contain 0 is unlikely to be luck of which patients we happened to have.
    """
    labels = rows[TARGET].to_numpy() > 0
    patient_index, patients = pd.factorize(rows["patient_id"])
    rng = np.random.default_rng(seed)
    table = []
    for metric_name, metric in [("auroc", roc_auc_score), ("auprc", average_precision_score)]:
        samples: dict[str, list[float]] = {name: [] for name in scores}
        for _ in range(n_bootstrap):
            drawn = rng.integers(0, len(patients), len(patients))
            weights = np.bincount(drawn, minlength=len(patients))[patient_index]
            for name, score in scores.items():
                samples[name].append(metric(labels, score, sample_weight=weights))
        resampled = {name: np.array(values) for name, values in samples.items()}
        observed = {name: metric(labels, score) for name, score in scores.items()}
        for first, second in pairs:
            resampled[f"{first} - {second}"] = resampled[first] - resampled[second]
            observed[f"{first} - {second}"] = observed[first] - observed[second]
        for name, values in resampled.items():
            low, high = np.percentile(values, [2.5, 97.5])
            table.append({
                "metric": metric_name, "model": name,
                "estimate": observed[name], "low": low, "high": high,
            })
    return pd.DataFrame(table)

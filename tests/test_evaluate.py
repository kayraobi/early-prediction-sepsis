import numpy as np
import pandas as pd
import pytest

from physionet_sepsis.evaluate import (
    _hourly_utilities,
    alarm_metrics,
    bootstrap_intervals,
    threshold_for_recall,
    tune_threshold,
    utility_score,
)


def make_rows() -> pd.DataFrame:
    """One septic patient (label on from hour 10, so onset is hour 16) and one healthy one."""
    septic = pd.DataFrame({"patient_id": "s", "hour": range(20), "SepsisLabel": 0.0})
    septic.loc[septic["hour"] >= 10, "SepsisLabel"] = 1.0
    healthy = pd.DataFrame({"patient_id": "h", "hour": range(28), "SepsisLabel": 0.0})
    return pd.concat([septic, healthy], ignore_index=True)


def official_utility(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Plain loop over one patient, written straight from the challenge definition."""
    onset = np.argmax(labels) + 6 if labels.any() else np.inf
    total = 0.0
    for t in range(len(labels)):
        if t > onset + 3:
            continue
        if not labels.any():
            total += -0.05 if predictions[t] else 0.0
        elif predictions[t]:
            if t <= onset - 6:
                total += max((t - onset) / 6 + 2, -0.05)
            else:
                total += -(t - onset) / 9 + 1 / 3
        elif t > onset - 6:
            total += -2 / 9 * (t - onset) - 4 / 3
    return total


def test_hourly_utilities_by_hand():
    alarm, silent = _hourly_utilities(make_rows())
    assert alarm[0] == -0.05                     # 16 h before onset: far too early
    assert alarm[10] == pytest.approx(1.0)       # 6 h before onset: best moment
    assert alarm[16] == pytest.approx(1 / 3)     # at onset
    assert alarm[19] == pytest.approx(0.0)       # 3 h after onset: too late to help
    assert silent[10] == pytest.approx(0.0)
    assert silent[19] == pytest.approx(-2.0)     # worst miss
    assert (alarm[20:] == -0.05).all() and (silent[20:] == 0).all()


def test_utility_matches_plain_loop():
    rows = make_rows()
    alarms = np.random.default_rng(0).random(len(rows)) < 0.4
    alarm, silent = _hourly_utilities(rows)
    ours = np.where(alarms, alarm, silent).sum()
    expected = sum(
        official_utility(group["SepsisLabel"].to_numpy(), alarms[group.index])
        for _, group in rows.groupby("patient_id")
    )
    assert ours == pytest.approx(expected)


def test_utility_is_zero_when_silent_and_one_when_perfect():
    rows = make_rows()
    assert utility_score(rows, np.zeros(len(rows), dtype=bool)) == pytest.approx(0.0)
    perfect = ((rows["patient_id"] == "s") & (rows["hour"] >= 4)).to_numpy()
    assert utility_score(rows, perfect) == pytest.approx(1.0)


def test_tuned_threshold_is_the_best_one():
    rows = make_rows()
    scores = np.random.default_rng(1).integers(0, 8, len(rows)) / 8 + rows["SepsisLabel"].to_numpy() / 4
    tuned = utility_score(rows, scores >= tune_threshold(rows, scores))
    every = [utility_score(rows, scores >= cut) for cut in np.unique(scores)]
    assert tuned == pytest.approx(max(every))


def test_alarm_metrics_by_hand():
    rows = make_rows()
    alarms = np.zeros(len(rows), dtype=bool)
    alarms[[0, 10, 11, 25]] = True               # 2 true alarms, 2 false ones, 48 h = 2 patient-days
    result = alarm_metrics(rows, alarms)
    assert result["recall"] == pytest.approx(0.2)
    assert result["precision"] == pytest.approx(0.5)
    assert result["false_alarms_per_patient_day"] == pytest.approx(1.0)
    assert result["patient_recall"] == 1.0


def test_threshold_for_recall():
    labels = np.array([1, 1, 1, 1, 0])
    scores = np.array([0.9, 0.7, 0.5, 0.3, 0.8])
    assert threshold_for_recall(labels, scores, 0.5) == 0.7


def test_bootstrap_intervals_contain_the_estimate():
    rows = pd.concat(
        [make_rows().assign(patient_id=lambda d, i=i: d["patient_id"] + str(i)) for i in range(30)],
        ignore_index=True,
    )
    noise = np.random.default_rng(2).random(len(rows))
    scores = {"good": noise + rows["SepsisLabel"].to_numpy(), "random": noise}
    table = bootstrap_intervals(rows, scores, [("good", "random")], n_bootstrap=50)
    assert ((table["low"] <= table["estimate"]) & (table["estimate"] <= table["high"])).all()
    difference = table[table["model"] == "good - random"]
    assert (difference["low"] > 0).all()

"""Draw every figure from the saved result tables. Nothing is trained here."""

from physionet_sepsis.figures import (
    plot_abc,
    plot_before_suspicion,
    plot_false_alarms,
    plot_measurement_rates,
    plot_patient,
    plot_shap,
    plot_transfer,
)
from physionet_sepsis.load import load_features, load_result

EXAMPLE_PATIENT = "p003308"
COMPARED_TESTS  = ["EtCO2", "BaseExcess", "FiO2", "pH", "Chloride", "HCO3", "Lactate", "Glucose"]


def main() -> None:
    """Draw the figures into docs/figures/."""
    rows, _ = load_features("train")
    plot_patient(rows, EXAMPLE_PATIENT)
    plot_measurement_rates(load_result("measurement_rates"), COMPARED_TESTS)
    plot_abc(load_result("cv_bootstrap"))
    plot_false_alarms(load_result("cv_model_comparison"))
    plot_before_suspicion(load_result("cv_before_suspicion"))
    plot_shap(load_result("shap_importance"))
    plot_transfer(load_result("cv_hospital_transfer"))


if __name__ == "__main__":
    main()

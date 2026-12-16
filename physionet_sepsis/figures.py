import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

FIGURES_DIR = "docs/figures"
INK         = "#191919"
MUTED       = "#666666"
GRID        = "#e6e6e6"
GREY        = "#9a9a9a"
COLORS      = {"values": "#257de0", "test_orders": "#f47230", "all": "#00b894"}
NAMES       = {
    "sirs": "SIRS rule",
    "boosting__demographics": "Demographics only",
    "boosting__test_orders": "B: test orders",
    "boosting__values": "A: values",
    "boosting__all": "C: both",
}


def _style(ax: plt.Axes, grid_axis: str) -> None:
    """Apply the shared quiet look: hairline grid on one axis, no box."""
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.title.set_color(INK)


def _save(fig: plt.Figure, name: str) -> None:
    """Write one figure to FIGURES_DIR and close it."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, f"{name}.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _color(model: str) -> str:
    """Colour of a model by its feature group; grey for the reference models."""
    return COLORS.get(model.split("__")[-1], GREY)


def plot_patient(rows: pd.DataFrame, patient_id: str) -> None:
    """One septic patient hour by hour: vitals, lactate orders and the label window."""
    patient = rows[rows["patient_id"] == patient_id]
    first_positive = patient.loc[patient["SepsisLabel"] > 0, "hour"].min()
    lactate_hours = patient.loc[patient["Lactate"].notna(), "hour"]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 4.6), sharex=True, height_ratios=[3, 3, 1])
    for ax, column, label in zip(axes, ["HR", "Temp"], ["Heart rate (beats/min)", "Temperature (°C)"]):
        ax.plot(patient["hour"], patient[column], color=COLORS["values"], lw=2, marker="o", ms=4)
        ax.set_title(label, loc="left", fontsize=10)
        _style(ax, "y")
    axes[2].scatter(lactate_hours, [0] * len(lactate_hours), color=COLORS["test_orders"], s=45, marker="s")
    axes[2].set_title("Lactate test ordered", loc="left", fontsize=10)
    axes[2].set_yticks([])
    axes[2].set_xlabel("Hour in the record", color=MUTED, fontsize=9)
    _style(axes[2], "x")
    for ax in axes:
        ax.axvspan(first_positive, patient["hour"].max(), color="#f2a600", alpha=0.13, lw=0)
        if first_positive + 6 <= patient["hour"].max():
            ax.axvline(first_positive + 6, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    bottom, top = axes[0].get_ylim()
    top += 0.18 * (top - bottom)  # room for the two labels above the line
    axes[0].set_ylim(bottom, top)
    axes[0].annotate("label = 1", (first_positive + 0.2, top), fontsize=8.5, color=INK, va="top")
    axes[0].annotate("clinical onset", (first_positive + 6.2, top), fontsize=8.5, color=INK, va="top")
    fig.tight_layout()
    _save(fig, "patient_example")


def plot_abc(intervals: pd.DataFrame) -> None:
    """AUROC and AUPRC of SIRS, demographics and models A, B, C with 95% intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, metric, title in zip(axes, ["auroc", "auprc"], ["AUROC (0.5 = random)", "AUPRC (0.018 = random)"]):
        table = intervals[intervals["metric"] == metric].set_index("model")
        for position, (model, name) in enumerate(NAMES.items()):
            row = table.loc[model]
            ax.plot([row["low"], row["high"]], [position] * 2, color=_color(model), lw=2)
            ax.plot(row["estimate"], position, "o", color=_color(model), ms=8)
            ax.annotate(f"{row['estimate']:.3f}", (row["estimate"], position), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK)
        ax.set_yticks(range(len(NAMES)), NAMES.values())
        ax.set_ylim(-0.5, len(NAMES) - 0.3)
        ax.margins(x=0.1)
        ax.set_title(title, loc="left", fontsize=10)
        _style(ax, "x")
    axes[0].tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    _save(fig, "abc_comparison")


def plot_false_alarms(comparison: pd.DataFrame) -> None:
    """False alarms per patient-day when every model catches as many septic hours as SIRS."""
    table = comparison.set_index("model")["false_alarms_at_sirs_recall"]
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    for position, (model, name) in enumerate(reversed(NAMES.items())):
        ax.barh(position, table[model], color=_color(model), height=0.55)
        ax.annotate(f"{table[model]:.1f}", (table[model], position), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(NAMES)), reversed(NAMES.values()))
    ax.set_xlim(0, table["sirs"] * 1.08)
    _style(ax, "x")
    ax.tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    _save(fig, "false_alarms")


def plot_before_suspicion(periods: pd.DataFrame) -> None:
    """AUROC of A, B and C before and after the first lactate order."""
    order = ["before first lactate", "after first lactate"]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for position, period in enumerate(reversed(order)):
        for group in ["values", "test_orders", "all"]:
            model = f"boosting__{group}"
            row = periods[(periods["period"] == period) & (periods["model"] == model)].iloc[0]
            ax.plot(row["auroc"], position, "o", color=COLORS[group], ms=10)
            ax.annotate(f"{NAMES[model][0]} {row['auroc']:.3f}", (row["auroc"], position), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_yticks([1, 0], [p.capitalize() for p in order])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlim(0.75, 0.83)
    ax.set_xlabel("AUROC", color=MUTED, fontsize=9)
    _style(ax, "x")
    ax.tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    _save(fig, "before_suspicion")


def plot_transfer(transfer: pd.DataFrame) -> None:
    """Boosting AUROC when trained in the same hospital and in the other hospital."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    boosting = transfer[transfer["model"] == "boosting"]
    for ax, tested_on in zip(axes, ["B", "A"]):
        other = "A" if tested_on == "B" else "B"
        for group in ["values", "test_orders", "all"]:
            part = boosting[(boosting["group"] == group) & (boosting["tested_on"] == tested_on)]
            part = part.set_index("trained_on")["auroc"]
            ax.plot([0, 1], [part[tested_on], part[other]], color=COLORS[group], lw=2, marker="o", ms=8)
        ax.set_xticks([0, 1], [f"trained in {tested_on}\n(same hospital)", f"trained in {other}\n(other hospital)"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(f"Patients of hospital {tested_on}: AUROC", loc="left", fontsize=10)
        _style(ax, "y")
        ax.tick_params(axis="x", labelcolor=INK)
    handles = [Line2D([], [], color=COLORS[g], lw=2, marker="o", ms=7) for g in ["values", "test_orders", "all"]]
    fig.legend(handles, ["A: values", "B: test orders", "C: both"], loc="upper center", ncol=3,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "hospital_transfer")


def plot_shap(importance: pd.DataFrame, top: int = 15) -> None:
    """The features model C uses most, coloured by kind."""
    table = importance.head(top).iloc[::-1]
    kind_colors = {**COLORS, "demographics": GREY}
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.barh(table["feature"], table["mean_abs_shap"], height=0.62, color=[kind_colors[k] for k in table["kind"]])
    ax.set_xlabel("Mean |SHAP| (how much the feature moves the prediction)", color=MUTED, fontsize=9)
    _style(ax, "x")
    ax.tick_params(axis="y", labelcolor=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=kind_colors[k]) for k in ["values", "test_orders", "demographics"]]
    ax.legend(handles, ["Measured value", "Test order", "Demographic"], frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    _save(fig, "shap_top_features")


def plot_measurement_rates(rates: pd.DataFrame, variables: list[str]) -> None:
    """How often each hospital measures the chosen variables."""
    table = rates.set_index("variable").loc[variables[::-1]]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for position, (_, row) in enumerate(table.iterrows()):
        ax.plot([row["hospital_A"], row["hospital_B"]], [position] * 2, color=GRID, lw=3, zorder=1)
        ax.plot(row["hospital_A"], position, "o", color="#6a4ce2", ms=8)
        ax.plot(row["hospital_B"], position, "o", color="#f2a600", ms=8)
    ax.set_yticks(range(len(table)), table.index)
    ax.set_xlabel("Hours in which it was measured (%)", color=MUTED, fontsize=9)
    _style(ax, "x")
    ax.tick_params(axis="y", labelcolor=INK)
    handles = [Line2D([], [], color=c, marker="o", ms=8, lw=0) for c in ["#6a4ce2", "#f2a600"]]
    ax.legend(handles, ["Hospital A", "Hospital B"], frameon=False, fontsize=9, loc="center right")
    fig.tight_layout()
    _save(fig, "measurement_rates")

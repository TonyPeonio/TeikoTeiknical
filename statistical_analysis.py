"""Part 3: Compare responders vs. non-responders (melanoma, miraclib, PBMC).

Run with:  python statistical_analysis.py   (after python load_data.py)

Method, in order:
  1. Keep only melanoma patients treated with miraclib, PBMC samples.
  2. For each subject and population, work out how much the percentage
     changed from day 0 (before treatment) to the last day (day 14).
     The drug can't have done anything yet at day 0, so comparing the change
     is what actually measures the drug's effect. Each patient is their own
     control, so differences people already had before treatment cancel out.
     It also leaves ONE value per subject: samples from the same person are
     not independent, so counting them separately would make the p-values
     look smaller than they really are (pseudoreplication).
  3. For each population, a Mann-Whitney U test (two-sided) compares the
     changes in responders vs. non-responders. It compares ranks rather than
     means, so it does not assume the changes are normally distributed.
  4. Five populations means five tests, so the p-values are adjusted with
     Benjamini-Hochberg to control the false discovery rate. A population
     is called significant only if its ADJUSTED p-value is < 0.05.

Outputs:
  - a one-line printed summary
  - outputs/responders_boxplot.png
  - `responder_comparison` table in the database (for the dashboard)
"""

import os
import sqlite3

import matplotlib
matplotlib.use("Agg")  # draw to files only; no window needed (works on servers / Codespaces)
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import mannwhitneyu

from cell_frequencies import get_frequency_table

DB_PATH = "cell-count.db"
TIME_COLUMN = "time_from_treatment_start"
BOXPLOT_PATH = os.path.join("outputs", "responders_boxplot.png")
ALPHA = 0.05


def get_analysis_data(connection):
    """Part 2 frequency table + subject info, filtered to melanoma / miraclib / PBMC."""
    frequencies = get_frequency_table(connection)

    metadata = pd.read_sql_query(
        """
        SELECT samples.sample, samples.subject, samples.sample_type,
               samples.time_from_treatment_start,
               subjects.condition, subjects.treatment, subjects.response
        FROM samples
        JOIN subjects ON samples.subject = subjects.subject
        """,
        connection,
    )

    # Attach each sample's metadata to its population rows (like a SQL JOIN on sample).
    data = pd.merge(frequencies, metadata, on="sample")

    # Each condition makes a True/False column; & keeps rows where all are True.
    keep = (
        (data["condition"] == "melanoma") &
        (data["treatment"] == "miraclib") &
        (data["sample_type"] == "PBMC")
    )
    return data[keep].reset_index(drop=True)


def average_per_subject(data):
    """Collapse each subject's samples into one mean percentage per population."""
    # Every unique (subject, response, population) combination becomes one row,
    # holding the mean of that subject's percentages for that population.
    # (response is constant per subject; grouping by it just keeps the column.)
    return data.groupby(
        ["subject", "response", "population"], as_index=False
    )["percentage"].mean()


def change_from_baseline(data):
    """One row per (subject, population): percentage at day 0, at the last day, and the change.

    The last day is the latest timepoint in the data (day 14 here). Subjects
    missing either timepoint are left out, since there's no change to measure.
    """
    keys = ["subject", "response", "population"]
    last_day = data[TIME_COLUMN].max()

    # .mean() is there in case a subject ever has two samples on the same day.
    start = data[data[TIME_COLUMN] == 0].groupby(keys, as_index=False)["percentage"].mean()
    start = start.rename(columns={"percentage": "day_0"})
    end = data[data[TIME_COLUMN] == last_day].groupby(keys, as_index=False)["percentage"].mean()
    end = end.rename(columns={"percentage": "last_day"})

    # An inner merge only keeps subjects that have BOTH a day 0 and a last-day value.
    changes = pd.merge(start, end, on=keys)
    changes["change"] = changes["last_day"] - changes["day_0"]
    return changes


def benjamini_hochberg(p_values):
    """Return Benjamini-Hochberg adjusted p-values, in the same order as given.

    Steps:
      1. Sort the p-values from smallest to largest; rank 1 is the smallest.
      2. adjusted = p * m / rank   (m = number of tests).
      3. Walk from the largest rank down and never let an adjusted value
         exceed the one after it. This keeps the adjusted values in the same
         order as the raw ones, and starting the running minimum at 1.0
         caps everything at 1.
    """
    m = len(p_values)
    # Positions of the p-values, ordered from smallest p to largest p.
    order = sorted(range(m), key=lambda i: p_values[i])

    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m, 0, -1):          # rank = m, m-1, ..., 1
        i = order[rank - 1]               # position of the p-value with this rank
        value = p_values[i] * m / rank
        running_min = min(running_min, value)
        adjusted[i] = running_min
    return adjusted


def compare_changes(changes, alpha=ALPHA):
    """Compare the day 0 -> last day change in responders vs. non-responders.

    Returns one row per population with group sizes (in subjects), the median
    change in each group (in percentage points), the raw and BH-adjusted
    p-values, and whether the difference is significant.
    """
    rows = []
    for population in changes["population"].unique():
        pop = changes[changes["population"] == population]
        responders = pop[pop["response"] == "yes"]["change"]
        non_responders = pop[pop["response"] == "no"]["change"]
        p_value = mannwhitneyu(responders, non_responders, alternative="two-sided").pvalue

        rows.append({
            "population": population,
            "n_responders": len(responders),
            "n_non_responders": len(non_responders),
            "responder_median_change": responders.median(),
            "non_responder_median_change": non_responders.median(),
            "p_value": p_value,
        })

    results = pd.DataFrame(rows)
    results["p_adjusted"] = benjamini_hochberg(list(results["p_value"]))
    results["significant"] = results["p_adjusted"] < alpha
    return results


def compare_responders(connection, alpha=ALPHA):
    """Run the whole Part 3 comparison straight from the database."""
    changes = change_from_baseline(get_analysis_data(connection))
    return compare_changes(changes, alpha)


# (response value, legend label, color). Coral red + charcoal, matching the dashboard theme.
GROUPS = [("yes", "Responders", "#FF3534"), ("no", "Non-responders", "#3A3D4A")]


def build_boxplot_figure(data, population_order, title=None, value_column="change",
                         ylabel="Change from day 0 (percentage points)"):
    """One small boxplot panel per population: responders vs. non-responders.

    `data` needs the columns population and response, plus `value_column`. By
    default that's the change from day 0 (one value per subject), but it can
    also be the per-sample rows with value_column="percentage".
    Each population gets its own panel and y-axis, because the populations sit
    at very different levels (B cells ~10%, CD4 T cells ~30%) and a shared
    axis would squash the small differences we care about.
    """
    n = len(population_order)
    # sharey=False -> every panel picks its own y-range.
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 4.6), sharey=False)
    if n == 1:
        axes = [axes]  # plt.subplots returns a single Axes (not a list) when n == 1

    for ax, population in zip(axes, population_order):
        values, colors, labels = [], [], []
        for response, label, color in GROUPS:
            mask = (data["population"] == population) & (data["response"] == response)
            values.append(data[mask][value_column])
            colors.append(color)
            labels.append(label)

        # patch_artist=True draws boxes as filled shapes so they can be colored.
        boxes = ax.boxplot(values, patch_artist=True, widths=0.6,
                           medianprops={"color": "white", "linewidth": 2},
                           flierprops={"marker": "o", "markersize": 3,
                                       "markerfacecolor": "#9A9A9A", "markeredgecolor": "none"},
                           whiskerprops={"color": "#6B6B6B"}, capprops={"color": "#6B6B6B"})
        for box, color in zip(boxes["boxes"], colors):
            box.set_facecolor(color)
            box.set_edgecolor(color)

        if value_column == "change":
            ax.axhline(0, color="#B0B0B0", linewidth=1, linestyle="--")  # 0 = no change
        ax.set_title(population, fontsize=11, fontweight="bold", color="#111111")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Resp.", "Non-resp."], fontsize=9, color="#6B6B6B")
        # Clean look: light horizontal grid, no top/right box lines.
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#D0D0D0")
        ax.tick_params(colors="#6B6B6B", labelsize=9)

    axes[0].set_ylabel(ylabel, color="#6B6B6B")
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", color="#111111")
    fig.tight_layout()
    return fig


def make_boxplot(connection, path=BOXPLOT_PATH):
    """Save a boxplot of each subject's change from day 0, responders vs. non-responders."""
    data = get_analysis_data(connection)
    changes = change_from_baseline(data)
    population_order = list(data["population"].unique())

    # Create the output folder if it doesn't exist yet (e.g. outputs/).
    folder = os.path.dirname(str(path))
    if folder:
        os.makedirs(folder, exist_ok=True)

    fig = build_boxplot_figure(
        changes, population_order,
        title="Change in relative frequency from day 0 to day 14: responders vs. "
              "non-responders (melanoma, miraclib, PBMC)")
    fig.savefig(path)
    plt.close(fig)  # free the memory; important if this runs many times
    return changes


def save_comparison(connection):
    """Run the comparison and store it in the database for the dashboard. Returns the results."""
    results = compare_responders(connection)
    # "replace" so re-running never duplicates rows.
    results.to_sql("responder_comparison", connection, if_exists="replace", index=False)
    connection.commit()
    return results


if __name__ == "__main__":
    connection = sqlite3.connect(DB_PATH)
    try:
        results = save_comparison(connection)
        make_boxplot(connection)
    finally:
        connection.close()

    best = results.sort_values("p_value").iloc[0]
    print(f"Part 3: {int(results['significant'].sum())} of {len(results)} populations "
          f"significant after Benjamini-Hochberg (strongest: {best['population']}, "
          f"adjusted p = {best['p_adjusted']:.3f}). Boxplot saved to {BOXPLOT_PATH}")
